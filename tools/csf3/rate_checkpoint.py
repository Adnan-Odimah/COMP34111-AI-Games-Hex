"""Rate Hex checkpoints against a frozen local reference bot."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

import numpy as np


FILES = ("compare_checkpoints.py", "graphara.py", "playhex_corpus.py", "self_play.py",
         "train_self_play.py", "train_supervised.py", "two_distance.py")
REFERENCE_ELO = 1500
TWO_DISTANCE = 0.25


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def initialize(directory, checkpoint):
    checkpoint = checkpoint.resolve(strict=True)
    directory.mkdir(parents=True, exist_ok=False)
    copied_source = directory / "tools" / "csf3"
    copied_source.mkdir(parents=True)
    source = Path(__file__).parent
    for name in (*FILES, Path(__file__).name):
        shutil.copyfile(source / name, copied_source / name)
    shutil.copyfile(checkpoint, directory / "reference.pt")
    paths = ["reference.pt"] + [f"tools/csf3/{name}" for name in FILES]
    manifest = {"reference_elo": REFERENCE_ELO, "pairs": 96, "opening_seed": 968431,
                "simulations": 64, "reference_two_distance": TWO_DISTANCE,
                "sha256": {name: digest(directory / name) for name in paths}}
    (directory / "reference.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Frozen {REFERENCE_ELO} Elo reference in {directory}")


def to_elo(score, reference_elo):
    if 0 < score < 1:
        return round(reference_elo + 400 * math.log10(score / (1 - score)))
    return None


def estimate(arena, reference_elo):
    score = arena["candidate_wins"] / arena["games"]
    frequencies = np.asarray([arena["lost_pairs"], arena["split_pairs"], arena["swept_pairs"]])
    pairs = int(frequencies.sum())
    interval = None
    if np.count_nonzero(frequencies) > 1:
        # Resample whole opening pairs, with both starting-seat results kept together.
        resampled = np.random.default_rng(1500).multinomial(pairs, frequencies / pairs, size=20000)
        scores = (resampled[:, 1] + 2 * resampled[:, 2]) / (2 * pairs)
        interval = [to_elo(float(p), reference_elo) for p in np.quantile(scores, [0.025, 0.975])]
    return {"win_rate": score, "elo": to_elo(score, reference_elo), "elo_interval": interval}


def print_result(result):
    lo_hi = result["elo_interval"]
    interval = "—"
    if lo_hi is not None:
        low, high = lo_hi
        interval = f"{'-∞' if low is None else low} to {'+∞' if high is None else high}"
    elo = result["elo"]
    if elo is None:
        elo = "+∞" if result["win_rate"] == 1 else "-∞"
    print(f"{result['label']}: {result['candidate_wins']}/{result['games']} wins "
          f"({result['win_rate']:.1%}), local Elo {elo}, 95% paired interval {interval}")


def rate(directory, candidate, label, workers, bias):
    directory = directory.resolve(strict=True)
    candidate = candidate.resolve(strict=True)
    manifest = json.loads((directory / "reference.json").read_text())
    for name, expected in manifest["sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Frozen benchmark file changed: {name}")

    runs = directory / "matches"
    runs.mkdir(exist_ok=True)
    date = datetime.now(timezone.utc)
    run = Path(mkdtemp(prefix=date.strftime("%Y%m%dT%H%M%SZ-"), dir=runs))
    frozen_candidate = run / "candidate.pt"
    shutil.copyfile(candidate, frozen_candidate)
    candidate_hash = digest(frozen_candidate)
    command = [sys.executable, "-E", "-u", "-m", "tools.csf3.compare_checkpoints",
               str(directory / "reference.pt"), str(frozen_candidate),
               "--workers", str(workers), "--pairs", str(manifest["pairs"]),
               "--simulations", str(manifest["simulations"]), "--seed", str(manifest["opening_seed"]),
               "--reference-two-distance", str(manifest["reference_two_distance"]),
               "--candidate-two-distance", str(bias)]
    environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    arena = None
    with subprocess.Popen(command, cwd=directory, env=environment, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as process, (run / "arena.log").open("w") as log:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            if line.startswith("{"):
                arena = json.loads(line)
        if process.wait() != 0 or arena is None:
            raise RuntimeError(f"Arena failed. See {run / 'arena.log'}")

    result = {**arena, **estimate(arena, manifest["reference_elo"]),
              "label": label, "time": date.isoformat(), "candidate": str(candidate),
              "candidate_sha256": candidate_hash, "reference_elo": manifest["reference_elo"],
              "benchmark_sha256": digest(directory / "reference.json"),
              "reference_sha256": manifest["sha256"]["reference.pt"]}
    temporary = run / "result.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(run / "result.json")
    print_result(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("init", help="Copy and freeze an anchor in a new directory")
    init.add_argument("directory", type=Path)
    init.add_argument("checkpoint", type=Path)
    run = commands.add_parser("run", help="Play a checkpoint against the anchor and record its rating")
    run.add_argument("directory", type=Path)
    run.add_argument("checkpoint", type=Path)
    run.add_argument("--label")
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--candidate-two-distance", type=float, default=TWO_DISTANCE)
    history = commands.add_parser("history", help="Show completed matches in chronological order")
    history.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "init":
        initialize(args.directory, args.checkpoint)
    elif args.action == "run":
        if args.workers < 1 or not math.isfinite(args.candidate_two_distance) or args.candidate_two_distance < 0:
            parser.error("use a positive worker count and a finite, nonnegative bias")
        rate(args.directory, args.checkpoint, args.label or args.checkpoint.stem,
             args.workers, args.candidate_two_distance)
    else:
        for path in sorted((args.directory / "matches").glob("*/result.json")):
            print_result(json.loads(path.read_text()))


if __name__ == "__main__":
    main()
