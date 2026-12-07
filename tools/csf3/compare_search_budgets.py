"""Measure how a frozen Hex checkpoint responds to larger search budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from math import comb
import multiprocessing as mp
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from . import self_play
from .playhex_corpus import CELLS


def game(task):
    reference, candidate, opening, first = task
    budgets = (reference, candidate)
    position, _ = self_play.Position().play(opening)
    rng = np.random.default_rng(0)
    wall = [0.0, 0.0]
    cpu = [0.0, 0.0]
    moves = [0, 0]
    while True:
        player = ((position.turn - 1) % 2) ^ first
        started = perf_counter()
        cpu_started = process_time()
        visits = self_play._run_single(self_play._search(
            self_play._models[player], position, budgets[player], rng, False, 0.25))
        position, won = position.play(int(visits.argmax()))
        cpu[player] += process_time() - cpu_started
        wall[player] += perf_counter() - started
        moves[player] += 1
        if won:
            return player, cpu, wall, moves


def report(reference, candidate, results):
    winners, cpu, wall, moves = map(np.asarray, zip(*results))
    pairs = winners.reshape(-1, 2).sum(axis=1)
    swept, lost = int(np.count_nonzero(pairs == 2)), int(np.count_nonzero(pairs == 0))
    decisions = swept + lost
    p_value = min(1.0, 2 * sum(comb(decisions, k) for k in range(min(swept, lost) + 1)) / 2 ** decisions)
    return dict(reference_simulations=reference, candidate_simulations=candidate,
                candidate_wins=int(winners.sum()), games=len(results), swept_pairs=swept,
                lost_pairs=lost, p_value=p_value,
                mean_cpu_ms_per_move=(1000 * cpu.sum(axis=0) / moves.sum(axis=0)).round(2).tolist(),
                max_cpu_seconds_per_game=cpu.max(axis=0).round(3).tolist(),
                max_wall_seconds_per_game=wall.max(axis=0).round(3).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--pairs", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=415092)
    args = parser.parse_args()
    budgets = sorted(set(args.budgets))
    if len(budgets) < 2 or budgets[0] < 1 or not 1 <= args.pairs <= CELLS or args.workers < 1:
        parser.error("need at least two positive budgets, 1–121 opening pairs and a positive worker count")
    openings = np.random.default_rng(args.seed).choice(CELLS, size=args.pairs, replace=False)
    paths = (args.checkpoint, args.checkpoint)
    print(f"{args.pairs} paired openings, seed {args.seed}; two-distance 0.25 on both sides", flush=True)
    with ProcessPoolExecutor(min(args.workers, args.pairs * 2), mp_context=mp.get_context("spawn"),
                             initializer=self_play.worker_init, initargs=(paths,)) as pool:
        for reference, candidate in combinations(budgets, 2):
            tasks = [(reference, candidate, int(opening), first) for opening in openings for first in (0, 1)]
            results = []
            print(f"Comparing {candidate} vs {reference} simulations per move", flush=True)
            for result in pool.map(game, tasks):
                results.append(result)
                if len(results) % 24 == 0 or len(results) == len(tasks):
                    print(f"Budget match: {len(results)}/{len(tasks)} games", flush=True)
            print(json.dumps(report(reference, candidate, results)), flush=True)


if __name__ == "__main__":
    main()
