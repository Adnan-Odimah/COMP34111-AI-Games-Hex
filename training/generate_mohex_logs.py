"""Generate completed Hex.py logs from MoHex vs MoHex games.

Both players use a seeded random opening for the first three turns. MoHex's
recommendation is recorded before each random move. After the opening,
MoHex chooses the moves on both sides.
"""

import argparse
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import monotonic

from agents.MoHexAgent import MOHEX_MAX_GAMES, MOHEX_MAX_TIME, MoHexAgent
from src.Board import Board
from src.Move import Move

from .graph_dataset import TRAIN_GAMES, VALIDATION_GAMES
from .graph_input import CELLS, SIZE, action_index
from .mohex_log import (
    OPENING_POLICY_PREFIX,
    RANDOM_OPENING_TURNS,
    opening_policy_actions,
    replay_log,
)


ROOT = Path(__file__).resolve().parents[1]
MAX_OPENINGS = CELLS * (CELLS - 1) ** 2
SEARCH_MEMORY_BYTES = 192_000_000


class CorpusMoHexAgent(MoHexAgent):
    """Bound the search tree allocation for parallel corpus generation."""

    def __init__(self, colour):
        """Keep the standard teacher settings and limit tree memory."""
        super().__init__(colour)
        self._command(f"param_mohex max_memory {SEARCH_MEMORY_BYTES}")


class OpeningMoHexAgent(CorpusMoHexAgent):
    """Record expert opening moves and play the scheduled random moves."""

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """Advance MoHex with a scheduled move or ask it for its own move."""
        if turn > RANDOM_OPENING_TURNS:
            return super().make_move(turn, board, opp_move)

        self._sync_opponent_move(opp_move)
        # reg_genmove recommends a move without advancing MoHex's board.
        preferred = self._request_move("reg_genmove", turn, board)
        with Path(os.environ["GRAPHARA_OPENING_LABELS"]).open("a", encoding="utf-8") as labels:
            print(action_index(preferred), file=labels)

        rank = int(os.environ["GRAPHARA_OPENING_RANKS"].split(",")[turn - 1])
        if turn == 2 and rank == CELLS - 1:
            self._command("play white swap-pieces")
            return Move(-1, -1)

        empty = [
            cell for cell in range(CELLS)
            if board.tiles[cell // SIZE][cell % SIZE].colour is None
        ]
        cell = empty[rank]
        move = Move(*divmod(cell, SIZE))
        self._play_cell(self.colour, move)
        return move


def _random_openings(seed: int) -> Iterator[tuple[int, int, int]]:
    """Yield repeatable, distinct sequences of three legal action ranks."""
    rng = random.Random(seed)
    seen = set()
    while len(seen) < MAX_OPENINGS:
        first = rng.randrange(CELLS)
        second = rng.randrange(CELLS)
        # Turn two is either a placement or a swap, leaving 119 or 120 cells.
        placed = 1 if second == CELLS - 1 else 2
        opening = (first, second, rng.randrange(CELLS - placed))
        if opening not in seen:
            seen.add(opening)
            yield opening


def _play_game(
    output: Path, binary: Path, seed: int, index: int, opening: tuple[int, int, int]
) -> bool:
    """Run one course game and publish its log only after validating it."""
    name = f"game-{index:05d}"
    pending = output / "working" / (name + ".log")
    diagnostics = output / "working" / (name + ".stderr")
    labels = output / "working" / (name + ".opening")
    destination = output / "logs" / (name + ".log")
    env = dict(
        os.environ,
        MOHEX_BINARY=str(binary),
        GRAPHARA_OPENING_RANKS=",".join(map(str, opening)),
        GRAPHARA_OPENING_LABELS=str(labels),
    )
    labels.write_text("", encoding="utf-8")
    with diagnostics.open("w", encoding="utf-8") as errors:
        result = subprocess.run(
            [
                sys.executable, str(ROOT / "Hex.py"),
                "--seed", str(seed + 2 * index),
                "-p1", "training.generate_mohex_logs OpeningMoHexAgent",
                "-p2", "training.generate_mohex_logs OpeningMoHexAgent",
                "-p1Name", "MoHex1", "-p2Name", "MoHex2",
                "-l", str(pending),
            ],
            cwd=ROOT, env=env, stdout=errors, stderr=subprocess.STDOUT,
        )
    try:
        if result.returncode != 0:
            raise ValueError(f"Hex.py exited with status {result.returncode}")
        header = OPENING_POLICY_PREFIX + ",".join(labels.read_text(encoding="utf-8").splitlines())
        log = header + "\n" + pending.read_text(encoding="utf-8")
        positions = replay_log(log)
        opening_policy_actions(log, positions)
    except (OSError, ValueError) as error:
        rejection = output / "working" / (name + ".rejected")
        rejection.write_text(str(error) + "\n", encoding="utf-8")
        print(f"{name} rejected: {error}", flush=True)
        return False

    # Keep the played moves intact so the converter can reconstruct the board.
    pending.write_text(log, encoding="utf-8")
    pending.replace(destination)
    labels.unlink()
    diagnostics.unlink()
    return True


def _generate(output: Path, binary: Path, games: int, workers: int, seed: int) -> None:
    """Fill the corpus to the requested count, resuming any completed games."""
    log_dir, working = output / "logs", output / "working"
    log_dir.mkdir(exist_ok=True)
    working.mkdir(exist_ok=True)
    with binary.open("rb") as executable:
        binary_digest = hashlib.file_digest(executable, "sha256").hexdigest()
    config = {
        "seed": seed,
        "mohex_sha256": binary_digest,
        "max_time": MOHEX_MAX_TIME,
        "max_games": MOHEX_MAX_GAMES,
        "max_search_memory_bytes": SEARCH_MEMORY_BYTES,
        "random_opening_turns": RANDOM_OPENING_TURNS,
    }
    config_path = output / "generation.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Output was started with a different engine or opening schedule")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    completed = {path.stem for path in log_dir.glob("game-*.log")}
    rejected = {path.stem for path in working.glob("game-*.rejected")}
    attempted = completed | rejected
    count = starting_count = len(completed)
    failures = 0
    schedule = (
        (index, opening) for index, opening in enumerate(_random_openings(seed))
        if f"game-{index:05d}" not in attempted
    )
    start = monotonic()
    print(f"{count}/{games} games ready. Using {workers} workers.", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        while count < games:
            while len(pending) < min(workers, games - count):
                job = next(schedule, None)
                if job is None:
                    break
                index, opening = job
                pending.add(pool.submit(_play_game, output, binary, seed, index, opening))
            if not pending:
                raise ValueError(f"Opening schedule exhausted after {count}/{games} completed games")
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for result in finished:
                if not result.result():
                    failures += 1
                    if failures >= max(12, count - starting_count):
                        raise RuntimeError("Too many game failures. Check the working logs.")
                    continue
                count += 1
                if count % 50 == 0 or count == games:
                    rate = 60 * (count - starting_count) / (monotonic() - start)
                    print(f"{count}/{games} games ready ({rate:.1f}/min).", flush=True)


def main() -> None:
    """Validate arguments and lock the corpus against simultaneous writers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the generated match logs")
    parser.add_argument("--mohex-binary", type=Path, required=True)
    parser.add_argument("--games", type=int, default=TRAIN_GAMES + VALIDATION_GAMES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=310001)
    args = parser.parse_args()
    if not (1 <= args.games <= MAX_OPENINGS) or args.workers < 1:
        parser.error(f"Expected 1–{MAX_OPENINGS} games and at least one worker")
    if not (1 <= args.seed <= 2**31 - 1 - 2 * MAX_OPENINGS):
        parser.error("Seed is outside the supported range")
    binary = args.mohex_binary.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"MoHex executable is unavailable: {binary}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        with (output / ".generation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _generate(output, binary, args.games, args.workers, args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
