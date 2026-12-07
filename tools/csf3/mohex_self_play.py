"""Generate course-rule MoHex games in small, resumable local batches."""

import argparse
import json
import random
import re
import subprocess
import time
from threading import Timer
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.Board import Board
from src.Colour import Colour

size = 11
settings = {
    "max_games": 1000,
    "max_time": 0.10,
    "max_memory": 64000000,
    "num_threads": 1,
    "use_parallel_solver": 0,
    "use_time_management": 0,
}
cells = [f"{x}{y}" for x in "abcdefghijk" for y in range(1, 12)]
openings = random.Random(81119).sample(cells, len(cells))
colour = {"black": Colour.RED, "white": Colour.BLUE}


def play(engine, output, index):
    opening = openings[index]
    seed = 81119 + index
    start = time.monotonic()
    with (output / f"game-{index + 1:02}.stderr").open("w") as log:
        with subprocess.Popen(
            [str(engine), f"--seed={seed}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
            text=True, bufsize=1,
        ) as process:
            def send(command):
                process.stdin.write(command + "\n")
                process.stdin.flush()
                header = process.stdout.readline()
                if not header or not header.startswith(("=", "?")):
                    raise RuntimeError(f"{command}: unexpected response {header!r}")
                response = [header[1:].strip()]
                for line in process.stdout:
                    if not line.strip():
                        break
                    response.append(line.rstrip())
                payload = "\n".join(response).strip()
                if header.startswith("?"):
                    raise RuntimeError(f"{command}: {payload}")
                return payload

            guard = Timer(150, process.kill)
            guard.start()
            try:
                send("boardsize 11")
                send("param_game allow_swap 1")
                for name, value in settings.items():
                    send(f"param_mohex {name} {value}")
                send(f"play black {opening}")
                board = Board(size)
                moves = []
                swapped = False
                for turn in range(size * size + 1):
                    name = ("black", "white")[(turn % 2) ^ swapped]
                    move = opening if turn == 0 else send(f"genmove {name}")
                    action = {"colour": name, "move": move, "seat": 1 + turn % 2}
                    moves.append(action)
                    if move == "swap-pieces":
                        if turn != 1:
                            raise RuntimeError(f"Unexpected swap on turn {turn + 1}")
                        swapped = True
                        continue
                    if not re.fullmatch(r"[a-k](?:[1-9]|1[01])", move):
                        raise RuntimeError(f"Unexpected move: {move!r}")
                    row, col = int(move[1:]) - 1, ord(move[0]) - ord("a")
                    if board.tiles[row][col].colour is not None:
                        raise RuntimeError(f"Occupied: {move}")
                    board.tiles[row][col].colour = colour[name]
                    done = board.has_ended(colour[name])
                    score = send("final_score")
                    if done:
                        expected = name[0].upper() + "+"
                        if score != expected:
                            raise RuntimeError(f"Course board and MoHex disagree: {expected} vs {score}")
                        break
                    if score != "cannot score":
                        raise RuntimeError(f"MoHex reported an early winner: {score}")
                else:
                    raise RuntimeError("Game did not terminate")
                send("quit")
            finally:
                guard.cancel()
                if process.poll() is None:
                    process.stdin.close()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()

    result = {
        "board_size": size, "engine": str(engine), "seed": seed,
        "opening": opening, "forced_opening": True, "allow_swap": True,
        "settings": settings, "moves": moves, "swapped": swapped,
        "winner_colour": name, "winner_seat": moves[-1]["seat"],
        "final_score": score, "seconds": round(time.monotonic() - start, 3),
    }
    path = output / f"game-{index + 1:02}.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--games", type=int, default=4, help="Total games to reach, including completed games")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if not 1 <= args.games <= len(openings):
        parser.error(f"--games must be between 1 and {len(openings)}")

    limiter = Path(__file__).with_name("run_local_limited.sh")
    if subprocess.run(["bash", str(limiter), "--require-limits"]).returncode:
        parser.exit(1, "Start MoHex via tools/csf3/run_local_limited.sh.\n")

    engine = args.engine.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    indices = [index for index in range(args.games)
               if not (output / f"game-{index + 1:02}.json").exists()]
    start = time.monotonic()
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(play, engine, output, index): index for index in indices}
        for job in as_completed(jobs):
            index = jobs[job]
            try:
                game = job.result()
            except (RuntimeError, OSError) as error:
                failures += 1
                print(f"{openings[index]}: failed: {error}", flush=True)
                continue
            print(f"{game['opening']}: {len(game['moves'])} turns, swap={game['swapped']}, "
                  f"winner={game['winner_colour']}, {game['seconds']}s", flush=True)
    print(f"Batch elapsed: {time.monotonic() - start:.2f}s", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
