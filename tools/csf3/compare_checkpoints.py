"""Compare two Hex checkpoints or search configurations on paired openings."""

import argparse
import json
from math import comb, isfinite
from pathlib import Path

import numpy as np

from .playhex_corpus import CELLS
from .train_self_play import play_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=619847)
    parser.add_argument("--candidate-two-distance", type=float, default=0.0,
                        help="Strength of two-distance bias on candidate root priors")
    parser.add_argument("--reference-two-distance", type=float, default=0.0,
                        help="Strength of two-distance bias on reference root priors")
    parser.add_argument("--move-ms", type=float, help="Wall-clock search budget per move")
    args = parser.parse_args()
    if not 1 <= args.pairs <= CELLS or min(args.workers, args.simulations) < 1:
        parser.error("choose 1–121 opening pairs and positive worker and simulation counts")
    if any(not isfinite(bias) or bias < 0
           for bias in (args.candidate_two_distance, args.reference_two_distance)):
        parser.error("two-distance bias must be finite and nonnegative")
    if args.move_ms is not None and (not isfinite(args.move_ms) or args.move_ms <= 0):
        parser.error("move budget must be finite and positive")

    openings = np.random.default_rng(args.seed).choice(CELLS, size=args.pairs, replace=False)
    seconds = None if args.move_ms is None else args.move_ms / 1000
    tasks = [(args.simulations, args.seed, first, False, int(opening),
              args.candidate_two_distance, seconds, args.reference_two_distance)
             for opening in openings for first in (0, 1)]
    results = play_batch(tasks, (args.reference, args.candidate), args.workers, "Checkpoint arena")
    scores = [sum(results[i:i + 2]) for i in range(0, len(results), 2)]
    swept, lost = scores.count(2), scores.count(0)
    decisions = swept + lost
    p_value = min(1.0, 2 * sum(comb(decisions, k) for k in range(min(swept, lost) + 1)) / 2 ** decisions)
    print(json.dumps({"reference": str(args.reference), "candidate": str(args.candidate),
                      "opening_seed": args.seed, "simulations": args.simulations,
                      "move_ms": args.move_ms, "candidate_two_distance": args.candidate_two_distance,
                      "reference_two_distance": args.reference_two_distance,
                      "games": len(results), "candidate_wins": sum(results),
                      "candidate_second_wins": sum(results[::2]),
                      "candidate_first_wins": sum(results[1::2]), "swept_pairs": swept,
                      "lost_pairs": lost, "split_pairs": scores.count(1), "p_value": p_value}), flush=True)


if __name__ == "__main__":
    main()
