"""Improve a Hex checkpoint through search, self-play and paired evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import itertools
import json
from math import comb, isfinite
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from .playhex_corpus import CELLS, SIZE
from .self_play import generate, generate_group, worker_init
from .train_supervised import GRAPHARA, make_model, save_checkpoint


def play_batch(tasks, paths, workers, phase, batch_size=1, device="cpu", *, search_gpus=()):
    started = monotonic()
    results = []
    batched = batch_size > 1 or device != "cpu" or bool(search_gpus)
    jobs = [tasks[i:i + batch_size] for i in range(0, len(tasks), batch_size)] if batched else tasks
    devices = [f"cuda:{gpu}" for gpu in search_gpus] if search_gpus else [device]
    slots = min(workers, len(jobs))
    if slots < len(devices):
        raise ValueError("Each search device needs at least one worker and one batch")

    context = mp.get_context("spawn")
    with ExitStack() as stack:
        pools = [stack.enter_context(ProcessPoolExecutor(
            len(range(index, slots, len(devices))), mp_context=context,
            initializer=worker_init, initargs=(paths, assigned_device)))
            for index, assigned_device in enumerate(devices)]
        function = generate_group if batched else generate
        futures = [pools[index % len(pools)].submit(function, task)
                   for index, task in enumerate(jobs)]
        for future in futures:
            batch = future.result()
            previous = len(results)
            results.extend(batch if batched else [batch])
            if len(results) // 32 > previous // 32 or len(results) == len(tasks):
                print(f"{phase}: {len(results)}/{len(tasks)} games in {monotonic() - started:.1f}s",
                      flush=True)
    return results


def fit(champion, replay, seed, device):
    torch.manual_seed(seed)
    architecture = champion.get("architecture", "mlp")
    model = make_model(architecture).to(device)
    model.load_state_dict(champion["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    positions, policies, outcomes = (torch.cat(parts) for parts in zip(*replay))
    order = torch.randperm(len(positions))
    for indices in order.split(128 if architecture == GRAPHARA else 512):
        target = policies[indices].to(device)
        policy, value = model(positions[indices].to(device, dtype=torch.float32))
        # Ignore illegal logits when multiplying by zero-probability targets.
        log_probabilities = policy.log_softmax(dim=1).masked_fill(target == 0, 0)
        policy_loss = -(target * log_probabilities).sum(dim=1).mean()
        value_loss = nn.functional.mse_loss(value, outcomes[indices].to(device, dtype=torch.float32))
        loss = policy_loss + value_loss
        if not torch.isfinite(loss):
            raise ValueError("Self-play produced a non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return {name: tensor.cpu() for name, tensor in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--games", type=int, default=384)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--arena-pairs", type=int, default=32)
    parser.add_argument("--arena-simulations", type=int,
                        help="Simulations per arena move, defaulting to the self-play budget")
    parser.add_argument("--self-play-two-distance", type=float, default=0.0,
                        help="Two-distance bias for both players generating replay")
    parser.add_argument("--arena-two-distance", type=float, default=0.0,
                        help="Two-distance bias for both players in the promotion arena")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=0, help="Total rounds. Use 0 for a continuous run.")
    parser.add_argument("--run-seconds", type=float,
                        help="Approximate wall-clock budget for this invocation, stopping between complete rounds")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--search-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--search-gpus", type=int, nargs="+", default=[],
                        help="CUDA device indices for self-play generation; learner uses device 0")
    parser.add_argument("--search-batch", type=int, default=1, help="Concurrent games per search worker")
    args = parser.parse_args()
    if min(args.games, args.simulations, args.arena_pairs, args.workers, args.search_batch) < 1 or args.rounds < 0:
        parser.error("Game, search and worker counts must be positive. Rounds must be nonnegative.")
    if args.arena_pairs > CELLS:
        parser.error("Too many distinct opening pairs")
    if args.arena_simulations is not None and args.arena_simulations < 1:
        parser.error("Arena simulations must be positive")
    if args.run_seconds is not None and (not isfinite(args.run_seconds) or args.run_seconds <= 0):
        parser.error("Run seconds must be finite and positive")
    if any(not isfinite(bias) or bias < 0 for bias in (args.self_play_two_distance, args.arena_two_distance)):
        parser.error("Two-distance bias must be finite and nonnegative")
    if "cuda" in (args.device, args.search_device) and not torch.cuda.is_available():
        parser.error("CUDA PyTorch must see an allocated GPU")
    if args.search_gpus:
        if args.search_device != "cuda":
            parser.error("--search-gpus requires --search-device cuda")
        if len(set(args.search_gpus)) != len(args.search_gpus) or any(
            not 0 <= gpu < torch.cuda.device_count() for gpu in args.search_gpus
        ):
            parser.error("--search-gpus must list distinct visible CUDA device indices")
        if args.device == "cuda" and 0 in args.search_gpus:
            parser.error("CUDA device 0 is reserved for the learner when --search-gpus is set")
        batches = (args.games + args.search_batch - 1) // args.search_batch
        if min(args.workers, batches) < len(args.search_gpus):
            parser.error("Each search GPU needs at least one worker and one game batch")
        for gpu in args.search_gpus:
            print(f"Self-play GPU {gpu}: {torch.cuda.get_device_name(gpu)}", flush=True)
    elif args.search_device == "cuda":
        print(f"Search GPU: {torch.cuda.get_device_name(0)}", flush=True)
    if args.device == "cuda":
        torch.cuda.set_device(0)
        print(f"Learner GPU 0: {torch.cuda.get_device_name(0)}", flush=True)
    torch.set_num_threads(min(args.workers, 8))
    torch.set_num_interop_threads(1)

    source_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    settings = dict(games=args.games, simulations=args.simulations, arena_pairs=args.arena_pairs,
                    search_version="root-tactics-v1")
    if args.search_batch != 1 or args.search_device != "cpu":
        settings.update(search_batch=args.search_batch, search_device=args.search_device)
    if args.search_gpus:
        settings["search_gpus"] = args.search_gpus
    arena_simulations = args.arena_simulations or args.simulations
    if arena_simulations != args.simulations:
        settings["arena_simulations"] = arena_simulations
    if args.self_play_two_distance or args.arena_two_distance:
        settings.update(self_play_two_distance=args.self_play_two_distance,
                        arena_two_distance=args.arena_two_distance)
    args.run.mkdir(parents=True, exist_ok=True)
    best_path = args.run / "hex-selfplay-best.pt"
    if not best_path.exists():
        base = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if base["board_size"] != SIZE:
            raise ValueError("Expected an 11×11 checkpoint")
        save_checkpoint(best_path, {**base, "source_sha256": source_hash, "self_play_settings": settings,
                                    "completed_round": 0, "promoted_round": 0})
    champion = torch.load(best_path, map_location="cpu", weights_only=True)
    if champion["source_sha256"] != source_hash or champion["self_play_settings"] != settings:
        raise ValueError("Resume with the same starting checkpoint, game count and search settings")
    graphara = champion.get("architecture") == GRAPHARA

    run_started = monotonic()
    last_round_seconds = 0.0
    for round_number in itertools.count(champion["completed_round"] + 1):
        if args.rounds and round_number > args.rounds:
            break
        round_started = monotonic()
        elapsed = round_started - run_started
        if args.run_seconds is not None and last_round_seconds and elapsed + last_round_seconds / 2 >= args.run_seconds:
            print(f"Time budget reached after {elapsed:.1f}s and {round_number - 1} completed rounds", flush=True)
            break
        print(f"Round {round_number}/{args.rounds or 'continuous'}: "
              f"{args.games} self-play games at {args.simulations} simulations, "
              f"{args.arena_pairs * 2} arena games at {arena_simulations} simulations; "
              f"two-distance {args.self_play_two_distance:g} in self-play, {args.arena_two_distance:g} in arena; "
              f"search {args.search_device}, learner {args.device}", flush=True)
        seed = 100_000 * round_number
        round_dir = args.run / f"round-{round_number:06d}"
        round_dir.mkdir(exist_ok=True)
        games_path = round_dir / "games.pt"
        if not games_path.exists():
            tasks = [(args.simulations, seed + i, 0, True, None, args.self_play_two_distance,
                      None, args.self_play_two_distance) for i in range(args.games)]
            games = play_batch(tasks, (best_path,), args.workers, "Self-play",
                               args.search_batch, args.search_device, search_gpus=args.search_gpus)
            save_checkpoint(games_path, tuple(torch.from_numpy(np.concatenate(parts)) for parts in zip(*games)))
            del games

        candidate_path = round_dir / "candidate.pt"
        if not candidate_path.exists():
            started = monotonic()
            replay = [torch.load(args.run / f"round-{n:06d}" / "games.pt", weights_only=True)
                      for n in range(max(1, round_number - 5), round_number + 1)]
            weights = fit(champion, replay, seed, args.device)
            model_info = {"architecture": GRAPHARA} if graphara else {}
            save_checkpoint(candidate_path, {"model": weights, "board_size": SIZE,
                                             "round": round_number, **model_info})
            print(f"Learner ({args.device}): {sum(len(data[0]) for data in replay)} positions "
                  f"in {monotonic() - started:.1f}s including replay loading", flush=True)
            del replay

        rng = np.random.default_rng(seed + 90_000)
        openings = rng.choice(CELLS, size=args.arena_pairs, replace=False)
        tasks = [(arena_simulations, seed, first, False, int(opening), args.arena_two_distance,
                  None, args.arena_two_distance)
                 for opening in openings for first in (0, 1)]
        arena_batches = (len(tasks) + args.search_batch - 1) // args.search_batch
        arena_gpus = args.search_gpus[:arena_batches] if graphara else ()
        results = play_batch(tasks, (best_path, candidate_path), args.workers, "Arena",
                             args.search_batch, args.search_device, search_gpus=arena_gpus)
        wins = sum(results)
        games = len(results)
        # Use the opening pair as the unit in the one-sided sign test.
        scores = [sum(results[i:i + 2]) for i in range(0, games, 2)]
        swept, lost = scores.count(2), scores.count(0)
        decisions = swept + lost
        p_value = sum(comb(decisions, x) for x in range(swept, decisions + 1)) / 2 ** decisions
        report = dict(round=round_number, candidate_wins=wins, arena_games=games,
                      swept_pairs=swept, lost_pairs=lost, p_value=p_value,
                      promoted=wins > games / 2 if graphara else p_value < 0.05)
        if report["promoted"]:
            candidate = torch.load(candidate_path, map_location="cpu", weights_only=True)
            champion.update(model=candidate["model"], promoted_round=round_number)
            champion.pop("epoch", None)
            champion.pop("validation", None)
        champion["completed_round"] = round_number
        champion["last_arena"] = report
        save_checkpoint(best_path, champion)
        print(json.dumps(report), flush=True)
        last_round_seconds = monotonic() - round_started
        if round_number > 6:
            (args.run / f"round-{round_number - 6:06d}" / "games.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
