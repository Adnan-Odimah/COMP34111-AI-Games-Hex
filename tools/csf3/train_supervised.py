"""Fit a policy/value model on a fixed PlayHex corpus."""

import argparse
from array import array
import json
import os
from pathlib import Path
from time import monotonic

import torch
from torch import nn

if __package__:
    from .playhex_corpus import BOT_SELECTION, CELLS, MOHEX_SELECTION, RESIGN_SELECTION, SELECTION, SIZE, replay
else:
    from playhex_corpus import BOT_SELECTION, CELLS, MOHEX_SELECTION, RESIGN_SELECTION, SELECTION, SIZE, replay


GRAPHARA = "graphara-v1"


def load_games(corpus):
    rows = {split: array("b") for split in ("train", "validation")}
    counts = dict.fromkeys(rows, 0)
    ids = set()
    with corpus.open(encoding="utf-8") as stream:
        metadata = json.loads(next(stream))
        if metadata.get("selection") not in (SELECTION, RESIGN_SELECTION, BOT_SELECTION, MOHEX_SELECTION):
            raise ValueError("Rebuild the corpus with playhex_corpus.py")
        for line in stream:
            game = json.loads(line)
            if game["id"] in ids:
                raise ValueError(f"Duplicate game ID {game['id']}")
            ids.add(game["id"])
            split = game["split"]
            counts[split] += 1
            for position, action, outcome in replay(game):
                rows[split].extend(position + [action, outcome])
    for split, count in counts.items():
        key = f"{split}_games"
        if count < 1 or count != metadata[key]:
            raise ValueError(f"Expected {metadata[key]} {split} games, found {count}")

    # Each row stores the board, colour, swap flag, chosen action and result.
    datasets = [torch.frombuffer(split, dtype=torch.int8).reshape(-1, CELLS + 4)
                for split in rows.values()]
    return datasets, metadata


class HexModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(CELLS + 2, 256), nn.ReLU(),
                                  nn.Linear(256, 256), nn.ReLU())
        self.policy = nn.Linear(256, CELLS + 1)
        self.value = nn.Sequential(nn.Linear(256, 1), nn.Tanh())

    def forward(self, positions):
        features = self.body(positions)
        legal = torch.cat((positions[:, :CELLS] == 0, positions[:, -1:] != 0), dim=1)
        return self.policy(features).masked_fill(~legal, -torch.inf), self.value(features).squeeze(1)


def make_model(architecture):
    if architecture == "mlp":
        return HexModel()
    if architecture != GRAPHARA:
        raise ValueError(f"Unknown model architecture: {architecture}")
    if __package__:
        from .graphara import GraphAra
    else:
        from graphara import GraphAra
    return GraphAra()


def run_epoch(model, dataset, device, optimizer=None, *, epoch=1, progress=None,
              save_progress=None, batch_size=512):
    training = optimizer is not None
    model.train(training)
    seen, sums = progress if progress is not None else (0, [0.0] * 4)
    totals = torch.tensor(sums, device=device)
    generator = torch.Generator().manual_seed(17 + epoch)
    order = torch.randperm(len(dataset), generator=generator) if training else torch.arange(len(dataset))
    with torch.set_grad_enabled(training):
        for offset in range(seen, len(dataset), batch_size):
            batch = dataset[order[offset:offset + batch_size]].to(device)
            moves, outcomes = batch[:, -2].long(), batch[:, -1].float()
            policy, value = model(batch[:, :-2].float())
            policy_loss = nn.functional.cross_entropy(policy, moves)
            value_loss = nn.functional.mse_loss(value, outcomes)
            if training:
                optimizer.zero_grad(set_to_none=True)
                (policy_loss + value_loss).backward()
                optimizer.step()
            totals += torch.stack((policy_loss.detach() * len(batch), value_loss.detach() * len(batch),
                                   (policy.argmax(1) == moves).sum(),
                                   ((value > 0) == (outcomes > 0)).sum()))
            seen += len(batch)
            if save_progress is not None:
                save_progress(seen, totals)
    policy_loss, value_loss, move_accuracy, value_accuracy = (totals / len(dataset)).tolist()
    return dict(policy_loss=policy_loss, value_loss=value_loss,
                move_accuracy=move_accuracy, value_accuracy=value_accuracy)


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=8, help="Total epochs. Use 0 to run continuously.")
    parser.add_argument("--checkpoint-seconds", type=int, default=300)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--architecture", choices=("mlp", GRAPHARA), default="mlp")
    args = parser.parse_args()
    if args.epochs < 0 or args.checkpoint_seconds < 1:
        parser.error("epochs must be nonnegative and checkpoint interval must be positive")
    torch.manual_seed(17)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.set_num_interop_threads(1)
    (train, validation), metadata = load_games(args.corpus)
    print(f"Loaded {metadata['train_games']} training games ({len(train)} positions) and "
          f"{metadata['validation_games']} validation games ({len(validation)} positions)", flush=True)
    graphara = args.architecture == GRAPHARA
    batch_size = 128 if graphara else 512
    model = make_model(args.architecture).to(args.device)
    optimizer = (torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=0.0001)
                 if graphara else torch.optim.AdamW(model.parameters(), lr=0.001))
    model_info = {"architecture": args.architecture} if graphara else {}
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    latest = args.checkpoint.with_name(f"{args.checkpoint.stem}-latest.pt")
    epoch, progress, best = 1, None, float("inf")
    if latest.exists():
        state = torch.load(latest, map_location=args.device, weights_only=True)
        if state.get("architecture", "mlp") != args.architecture:
            raise ValueError("The latest checkpoint uses a different architecture")
        if state["corpus"] != metadata:
            raise ValueError("The checkpoint belongs to a different corpus")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        progress = state["progress"]
        epoch = state["epoch"] + (progress is None)
        print(f"Resuming epoch {epoch} at position {progress[0] if progress else 0}", flush=True)
    if args.checkpoint.exists():
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if state.get("architecture", "mlp") != args.architecture:
            raise ValueError("The best checkpoint uses a different architecture")
        if state["corpus"] != metadata:
            raise ValueError("The best checkpoint belongs to a different corpus")
        best = state["validation"]["policy_loss"] + state["validation"]["value_loss"]

    last_save = float("-inf")

    def save_progress(seen, totals):
        nonlocal last_save
        if monotonic() - last_save >= args.checkpoint_seconds:
            save_checkpoint(latest, {"model": model.state_dict(), "board_size": SIZE,
                                     "epoch": epoch, "corpus": metadata,
                                     "optimizer": optimizer.state_dict(),
                                     "progress": (seen, totals.tolist()), **model_info})
            last_save = monotonic()

    while args.epochs == 0 or epoch <= args.epochs:
        started = monotonic()
        train_metrics = run_epoch(model, train, args.device, optimizer, epoch=epoch,
                                  progress=progress, save_progress=save_progress, batch_size=batch_size)
        metrics = run_epoch(model, validation, args.device, batch_size=batch_size)
        print(json.dumps({"epoch": epoch, "seconds": round(monotonic() - started, 2),
                          "train": train_metrics, "validation": metrics}), flush=True)
        total = metrics["policy_loss"] + metrics["value_loss"]
        checkpoint = {"model": model.state_dict(), "board_size": SIZE, "epoch": epoch,
                      "validation": metrics, "corpus": metadata, **model_info}
        if total < best:
            best = total
            save_checkpoint(args.checkpoint, checkpoint)
        save_checkpoint(latest, {**checkpoint, "optimizer": optimizer.state_dict(), "progress": None})
        last_save = monotonic()
        epoch += 1
        progress = None


if __name__ == "__main__":
    main()
