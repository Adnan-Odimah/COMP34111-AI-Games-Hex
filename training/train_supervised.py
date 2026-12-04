"""Train the graph network on the existing MoHex training and validation splits."""

import argparse
import gzip
from itertools import islice
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .supervised_model import HexGraphNetwork, pack_graphs


def read_batches(path: Path, batch_size: int, rng: random.Random | None):
    """Shuffle bounded chunks so the full gzip corpus need not fit in memory."""
    chunk_size = 16 * batch_size if rng else batch_size
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        while lines := list(islice(stream, chunk_size)):
            if rng:
                rng.shuffle(lines)
            for offset in range(0, len(lines), batch_size):
                yield [json.loads(line) for line in lines[offset : offset + batch_size]]


def run_epoch(model, path, batch_size, optimizer=None, rng=None):
    model.train(optimizer is not None)
    totals = dict(loss=0.0, policy_loss=0.0, value_mse=0.0,
                  top1=0.0, top5=0.0, value_accuracy=0.0, random_top1=0.0)
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for rows in read_batches(path, batch_size, rng):
            graphs = pack_graphs(rows)
            actions = torch.tensor([row["action"] for row in rows])
            outcomes = torch.tensor([row["value"] for row in rows], dtype=torch.float32)
            if not graphs.legal.gather(1, actions[:, None]).all():
                raise ValueError(f"{path} contains an illegal policy target")
            logits, values = model(graphs)
            policy_loss = F.cross_entropy(logits, actions)
            value_mse = F.mse_loss(values, outcomes)
            loss = policy_loss + 0.5 * value_mse
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            size = len(rows)
            count += size
            totals["loss"] += loss.item() * size
            totals["policy_loss"] += policy_loss.item() * size
            totals["value_mse"] += value_mse.item() * size
            totals["top1"] += (logits.argmax(dim=1) == actions).sum().item()
            totals["top5"] += (logits.topk(5, dim=1).indices == actions[:, None]).any(1).sum().item()
            totals["value_accuracy"] += ((values >= 0) == (outcomes > 0)).sum().item()
            totals["random_top1"] += graphs.legal.sum(dim=1).float().reciprocal().sum().item()

    if not count:
        raise ValueError(f"{path} contains no examples")
    return {key: total / count for key, total in totals.items()} | {"positions": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.width, args.threads) < 1:
        parser.error("epochs, batch size, width, and threads must be positive")

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    model = HexGraphNetwork(args.width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss = math.inf
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, args.dataset / "train.jsonl.gz", args.batch_size, optimizer, rng)
        validation = run_epoch(model, args.dataset / "validation.jsonl.gz", args.batch_size)
        print(json.dumps({"epoch": epoch, "train": train, "validation": validation}), flush=True)
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            torch.save({
                "width": args.width,
                "epoch": epoch,
                "model": model.state_dict(),
                "validation": validation,
            }, args.checkpoint)


if __name__ == "__main__":
    main()
