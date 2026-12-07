"""Train the published GraphAra-SL configuration on the packed graph corpus."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SparseMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adjacency, transpose, features):
        ctx.save_for_backward(transpose)
        return torch.sparse.mm(adjacency, features)

    @staticmethod
    def backward(ctx, gradient):
        transpose, = ctx.saved_tensors
        return None, None, torch.sparse.mm(transpose, gradient.contiguous())


class SAGE(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.lin_l = source.lin_l
        self.lin_r = source.lin_r

    def forward(self, features: Tensor, source: Tensor, target: Tensor, degree: Tensor):
        summed = torch.zeros_like(features).index_add_(0, target, features[source])
        return self.lin_l(summed / degree) + self.lin_r(features)

    @torch.jit.unused
    def forward_sparse(self, features, adjacency, transpose):
        return self.lin_l(SparseMean.apply(adjacency, transpose, features)) + self.lin_r(features)


class Stack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(SAGE(layer) for layer in layers)

    def forward(self, features: Tensor, source: Tensor, target: Tensor, degree: Tensor):
        for index, layer in enumerate(self.layers):
            features = layer(features, source, target, degree)
            if index + 1 < len(self.layers):
                features = features.relu()
        return features

    @torch.jit.unused
    def forward_sparse(self, features, adjacency, transpose):
        for index, layer in enumerate(self.layers):
            features = layer.forward_sparse(features, adjacency, transpose)
            if index + 1 < len(self.layers):
                features = features.relu()
        return features


class Model(nn.Module):
    def __init__(self, upstream):
        super().__init__()
        self.body = Stack(upstream.gnn.convs)
        self.policy = Stack(upstream.my_modules["policy_head"].convs)
        self.value = Stack(upstream.my_modules["value_head"].convs)
        value_layers = upstream.my_modules["value_linear"].layers
        self.value_linear = nn.Sequential(value_layers[0], nn.ReLU(), value_layers[1], nn.Tanh())

    @torch.jit.unused
    def eager_extrema(self, value, batch, num_games):
        from torch_scatter import scatter
        return (scatter(value, batch, dim=0, dim_size=num_games, reduce="max"),
                scatter(value, batch, dim=0, dim_size=num_games, reduce="min"))

    def readout(self, x: Tensor, logits: Tensor, value: Tensor, batch: Tensor, ptr: Tensor):
        num_games = ptr.numel() - 1
        widths = ptr[1:] - ptr[:-1]
        zero = value.new_zeros((num_games, value.size(1)))
        if torch.jit.is_scripting():
            lookup = batch.unsqueeze(1).expand_as(value)
            max_val = torch.full_like(zero, -float("inf")).scatter_reduce_(0, lookup, value, "amax")
            min_val = torch.full_like(zero, float("inf")).scatter_reduce_(0, lookup, value, "amin")
        else:
            max_val, min_val = self.eager_extrema(value, batch, num_games)
        total = zero.index_add_(0, batch, value)
        pooled = torch.cat((total, max_val, min_val, total / widths.unsqueeze(1)), dim=1)
        scores = self.value_linear(pooled).reshape(-1)

        legal = x[:, 0] == 0
        policy_batch = batch[legal]
        logits = logits.reshape(-1)[legal]
        maxima = logits.new_full((num_games,), -float("inf"))
        maxima.scatter_reduce_(0, policy_batch, logits.detach(), "amax")
        shifted = logits - maxima[policy_batch]
        denominator = logits.new_zeros((num_games,)).index_add_(0, policy_batch, shifted.exp())
        policy = shifted - denominator.log()[policy_batch]
        return policy, scores, policy_batch, ptr - 2 * torch.arange(ptr.numel(), device=ptr.device)

    def forward(self, x: Tensor, edges: Tensor, batch: Tensor, ptr: Tensor):
        source, target = edges[0], edges[1]
        degree = torch.bincount(target, minlength=x.size(0)).clamp_min(1).to(x.dtype).unsqueeze(1)
        body = self.body(x, source, target, degree)
        logits = self.policy(body, source, target, degree)
        value = self.value(body, source, target, degree)
        return self.readout(x, logits, value, batch, ptr)

    @torch.jit.unused
    def forward_sparse(self, x, adjacency, transpose, batch, ptr):
        body = self.body.forward_sparse(x, adjacency, transpose)
        logits = self.policy.forward_sparse(body, adjacency, transpose)
        value = self.value.forward_sparse(body, adjacency, transpose)
        return self.readout(x, logits, value, batch, ptr)


class Corpus:
    def __init__(self, prefix):
        self.index = np.memmap(str(prefix) + ".index", dtype="<i4", mode="r").reshape(-1, 5)
        self.edges = np.memmap(str(prefix) + ".edges", dtype="u1", mode="r").reshape(-1, 2)

    def batch(self, ids, device):
        sizes, moves, results, start, counts = self.index[ids].astype(np.int64).T
        ptr = np.r_[0, sizes.cumsum()]
        groups = np.repeat(np.arange(len(ids)), sizes)
        offsets = np.repeat(start + counts - counts.cumsum(), counts)
        edges = self.edges[np.arange(counts.sum()) + offsets].astype(np.int64)
        edges += np.repeat(ptr[:-1], counts)[:, None]
        x = np.zeros((ptr[-1], 3), dtype=np.float32)
        x[ptr[:-1], 0] = 1
        x[ptr[:-1] + 1, 0] = 1
        selected = ptr[:-1] - 2 * np.arange(len(ids)) + moves
        move = lambda array: torch.from_numpy(array).to(device)
        return (move(x), edges, move(groups), move(ptr), move(selected),
                move(results.astype(np.float32)))

    @staticmethod
    def adjacency(edges, size, device):
        if np.any(edges[1:, 0] < edges[:-1, 0]):
            edges = edges[np.argsort(edges[:, 0], kind="stable")]
        degree = np.bincount(edges[:, 0], minlength=size)
        rows = np.r_[0, degree.cumsum()]
        scale = 1 / np.maximum(1, degree).astype(np.float32)
        columns = np.ascontiguousarray(edges[:, 1])
        # The Hex graph is undirected. The transpose uses the same edge pattern
        # with the normalization applied at the opposite endpoint.
        def make(weights):
            return torch.sparse_csr_tensor(
                torch.from_numpy(rows), torch.from_numpy(columns), torch.from_numpy(weights),
                size=(size, size), device=device,
            )
        return make(scale[edges[:, 0]]), make(scale[columns])


def verify(upstream, model, scripted, corpus):
    x, edges, groups, ptr, *_ = corpus.batch(np.arange(4) * (len(corpus.index) // 5), "cpu")
    expected = upstream(x, torch.from_numpy(edges.T.copy()), groups, ptr)
    actual = scripted(x, torch.from_numpy(edges.T.copy()), groups, ptr)
    sparse = model.forward_sparse(x, *corpus.adjacency(edges, len(x), "cpu"), groups, ptr)
    for result in (actual, sparse):
        for a, b in zip(expected, result):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=2e-6)


def update(model, corpus, indices, microbatch, device, optimize):
    stats = torch.zeros(4, device=device)
    for ids in np.array_split(indices, (len(indices) + microbatch - 1) // microbatch):
        x, edges, groups, ptr, actions, results = corpus.batch(ids, device)
        pi, value, action_groups, _ = model.forward_sparse(
            x, *corpus.adjacency(edges, len(x), device), groups, ptr
        )
        policy_loss = -pi[actions].sum()
        value_loss = F.mse_loss(value, results, reduction="sum")
        if optimize:
            (policy_loss + value_loss).backward()
        with torch.no_grad():
            max_pi = pi.new_full((len(ids),), -float("inf"))
            max_pi.scatter_reduce_(0, action_groups, pi, "amax")
            positions = torch.arange(pi.numel(), device=device)
            candidates = torch.where(pi == max_pi[action_groups], positions, pi.numel())
            best = torch.full((len(ids),), pi.numel(), dtype=torch.long, device=device)
            best.scatter_reduce_(0, action_groups, candidates, "amin")
            stats += torch.stack((policy_loss, value_loss, (actions == best).sum(),
                                  (value.sign() == results).sum())).detach()
    return stats


def export(model, directory, name):
    temporary = directory / (name + ".tmp")
    scripted = torch.jit.script(copy.deepcopy(model).cpu().eval())
    scripted.save(str(temporary))
    temporary.replace(directory / (name + ".pt"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--microbatch", type=int, default=256)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random = np.random.default_rng(args.seed)
    from GN0.torch_script_models import get_current_model
    upstream = get_current_model()
    model = Model(upstream)
    train = Corpus(args.data / "train")
    valid = Corpus(args.data / "validation")
    verify(upstream, model, torch.jit.script(model), train)
    del upstream
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    first_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        random.bit_generator.state = checkpoint["shuffle"]
        first_epoch = checkpoint["epoch"] + 1
    fields = ["policy_loss", "value_loss", "move_accuracy", "winner_accuracy"]
    for epoch in range(first_epoch, args.epochs + 1):
        started = time.monotonic()
        order = random.permutation(len(train.index))
        stats = torch.zeros(4, device=args.device)
        model.train()
        for batch, start in enumerate(range(0, len(order), 1024), 1):
            optimizer.zero_grad(set_to_none=True)
            stats += update(model, train, order[start:start + 1024], args.microbatch, args.device, True)
            optimizer.step()
            if batch % 20 == 0:
                print(json.dumps({"epoch": epoch, "batches": batch, "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)
        model.eval()
        validation = torch.zeros(4, device=args.device)
        with torch.no_grad():
            for start in range(0, len(valid.index), 1024):
                ids = np.arange(start, min(start + 1024, len(valid.index)))
                validation += update(model, valid, ids, args.microbatch, args.device, False)
        event = {"epoch": epoch, "seconds": round(time.monotonic() - started, 1),
                 "train": dict(zip(fields, (stats / len(train.index)).tolist())),
                 "validation": dict(zip(fields, (validation / len(valid.index)).tolist()))}
        with (args.output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(event) + "\n")
        checkpoint = {"epoch": epoch, "model": model.state_dict(),
                      "optimizer": optimizer.state_dict(), "shuffle": random.bit_generator.state}
        torch.save(checkpoint, args.output / "checkpoint.tmp")
        (args.output / "checkpoint.tmp").replace(args.output / "checkpoint.pt")
        if epoch == 1 or epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            export(model, args.output, f"epoch-{epoch:04}")
        print(json.dumps(event), flush=True)


if __name__ == "__main__":
    main()
