"""Run paired Hex matches for one Slurm job or array task."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import mkdtemp


NAIVE = "agents.DefaultAgents.NaiveAgent NaiveAgent"
REPO = Path(__file__).resolve().parents[2]


def play_game(directory, seed, first, candidate, opponent, environment):
    names = ["candidate", "opponent"]
    specs = [candidate, opponent]
    if not first:
        names.reverse()
        specs.reverse()

    stem = f"{seed}-{names[0]}-first"
    log = directory / f"{stem}.csv"
    console = directory / f"{stem}.log"
    command = [
        sys.executable, "Hex.py", "--seed", str(seed), "--log", str(log),
        "--player1", specs[0], "--player1Name", names[0],
        "--player2", specs[1], "--player2Name", names[1],
    ]
    with console.open("w") as stream:
        subprocess.run(command, cwd=REPO, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)

    lines = log.read_text().splitlines()
    marker, winner, end = lines[-1].split(",")
    if marker != "winner" or winner not in names:
        raise ValueError(f"Missing game result in {log}")
    move_times = {name: int(value) for name, value in (line.split(",") for line in lines[-3:-1])}
    return {"seed": seed, "first": names[0], "winner": winner, "end": end,
            "move_time_ns": move_times, "moves_log": log.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("configs", type=Path, nargs="?", help="JSON list of matchup configurations")
    parser.add_argument("--pairs", type=int, default=1, help="Total seed pairs per configuration")
    parser.add_argument("--pairs-per-task", type=int, default=1)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--require-wins", action="store_true")
    parser.add_argument("--discard-win-console", action="store_true")
    args = parser.parse_args()
    if min(args.pairs, args.pairs_per_task) < 1:
        parser.error("pair counts must be positive")

    smoke = args.configs is None
    configs = [{"name": "smoke", "candidate": NAIVE}] if smoke else json.loads(args.configs.read_text())
    shards = (args.pairs + args.pairs_per_task - 1) // args.pairs_per_task
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", "1"))
    if not 1 <= task <= len(configs) * shards:
        parser.error(f"task {task} is outside 1–{len(configs) * shards}")

    config_index, shard = divmod(task - 1, shards)
    config = configs[config_index]
    candidate = config["candidate"]
    opponent = config.get("opponent", NAIVE)
    overrides = {key: str(value) for key, value in config.get("env", {}).items()}
    environment = {**os.environ, **overrides}
    offset = shard * args.pairs_per_task
    stop = min(offset + args.pairs_per_task, args.pairs)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_ARRAY_JOB_ID", os.environ.get("SLURM_JOB_ID", "local"))
    directory = Path(mkdtemp(prefix=f"{job}-{task}-", dir=output))
    print(f"Results directory {directory}", flush=True)
    revision = os.environ.get("HEX_SOURCE_REVISION")
    if not revision and (REPO / ".git").exists():
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                                  capture_output=True).stdout.strip()
    metadata = {"name": config["name"], "candidate": candidate, "opponent": opponent,
                "env": overrides, "commit": revision or None, "host": socket.gethostname(),
                "job": job, "task": task, "config_index": config_index}
    (directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")

    normal = True
    with (directory / "results.jsonl").open("w", buffering=1) as results:
        for seed in range(args.start_seed + offset, args.start_seed + stop):
            for first in (True, False):
                game = play_game(directory, seed, first, candidate, opponent, environment)
                if args.require_wins and game["end"] != "WIN":
                    print(f"Retrying seed {seed}, {game['first']} first ({game['end']})", flush=True)
                    console = directory / Path(game["moves_log"]).with_suffix(".log")
                    console.rename(console.with_suffix(".first-attempt.log"))
                    game = play_game(directory, seed, first, candidate, opponent, environment)
                results.write(json.dumps(game) + "\n")
                print(f"Seed {seed}, {game['first']} first, {game['winner']} won ({game['end']})")
                if args.discard_win_console and game["end"] == "WIN":
                    (directory / Path(game["moves_log"]).with_suffix(".log")).unlink()
                normal &= game["end"] == "WIN"

    if (smoke or args.require_wins) and not normal:
        sys.exit("Expected every game to end with a normal WIN")
    (directory / "complete").touch()


if __name__ == "__main__":
    main()
