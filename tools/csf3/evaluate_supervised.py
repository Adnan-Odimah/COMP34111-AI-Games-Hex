"""Play a supervised checkpoint against a fixed Hex opponent."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import torch

from .run_matches import NAIVE, play_game


CHECKPOINT_AGENT = "tools.csf3.checkpoint_agent CheckpointAgent"
OPPONENTS = {"random": NAIVE, "tactical": "tools.csf3.tactical_agent TacticalAgent",
             "mcts": "agents.MCTSAgent.MCTSAgent MCTSAgent"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--opponent", choices=OPPONENTS, default="random")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=9000)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("pairs must be positive")

    checkpoint = args.checkpoint.resolve(strict=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    print(json.dumps({key: state.get(key) for key in ("epoch", "validation", "corpus")}, indent=2))
    directory = Path(mkdtemp(prefix="hex-checkpoint-eval-"))
    print(f"Match logs {directory}", flush=True)
    environment = dict(os.environ, HEX_CHECKPOINT=str(checkpoint))
    wins = Counter()
    with (directory / "results.jsonl").open("w", encoding="utf-8") as results:
        for seed in range(args.seed, args.seed + args.pairs):
            for first in (True, False):
                game = play_game(directory, seed, first, CHECKPOINT_AGENT,
                                 OPPONENTS[args.opponent], environment)
                print(json.dumps(game), file=results, flush=True)
                print(f"Seed {seed}, {game['first']} first, {game['winner']} won ({game['end']})",
                      flush=True)
                if game["end"] != "WIN":
                    raise SystemExit(f"Match ended unexpectedly. Check the console log in {directory}")
                if game["winner"] == "candidate":
                    wins[game["first"]] += 1

    print(f"Checkpoint vs {args.opponent}: {sum(wins.values())}/{2 * args.pairs} wins "
          f"({wins['candidate']}/{args.pairs} starting first, "
          f"{wins['opponent']}/{args.pairs} starting second)")


if __name__ == "__main__":
    main()
