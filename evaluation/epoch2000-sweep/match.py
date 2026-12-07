"""Run opening-paired 11x11 games with the published GraphAra search engine."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import random
import re
import selectors
import subprocess
import tempfile
import time


SIZE = 11
COLOURS = {"red": "white", "blue": "black"}
ALTERNATE = {"red": "blue", "blue": "red"}
SWAP_MOVES = {"swap", "swap-pieces", "swap-sides"}


def notation(cell):
    return chr(ord("a") + cell // SIZE) + str(cell % SIZE + 1)


def decode(move):
    if not re.fullmatch(r"[a-k](?:[1-9]|1[01])", move):
        raise ValueError(f"Unexpected move {move!r}")
    return (ord(move[0]) - ord("a")) * SIZE + int(move[1:]) - 1


def transpose(cell):
    row, column = divmod(cell, SIZE)
    return column * SIZE + row


class Protocol:
    def __init__(self, proc, log):
        self.proc = proc
        self.log = log
        self.selector = selectors.DefaultSelector()
        self.selector.register(proc.stdout, selectors.EVENT_READ)
        self.pending = b""

    def send(self, command):
        self.log.write(f"> {command}\n")
        self.proc.stdin.write((command + "\n").encode())
        self.proc.stdin.flush()

    def line(self, deadline):
        while b"\n" not in self.pending:
            if not self.selector.select(max(0, deadline - time.monotonic())):
                raise TimeoutError("Engine response timed out")
            block = os.read(self.proc.stdout.fileno(), 8192)
            if not block:
                raise RuntimeError(f"Engine closed stdout with status {self.proc.poll()}")
            self.pending += block
        line, self.pending = self.pending.split(b"\n", 1)
        decoded = line.decode(errors="replace").strip()
        self.log.write(f"< {decoded}\n")
        return decoded

    def ara(self, command):
        self.send(command)
        deadline = time.monotonic() + 300
        fields = {}
        while (line := self.line(deadline)) != "readyok":
            if line == "Dead_move":
                raise ValueError(f"Engine received a pruned move: {command}")
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key] = value.strip()
        return fields

    def gtp(self, command):
        self.send(command)
        deadline = time.monotonic() + 300
        line = self.line(deadline)
        while not line:
            line = self.line(deadline)
        if not line.startswith("="):
            raise ValueError(f"GTP rejected {command!r}: {line}")
        body = [line[1:].strip()]
        while line := self.line(deadline):
            body.append(line)
        return "\n".join(body).strip()


@contextmanager
def engine(command, directory, name, env):
    with (directory / f"{name}.protocol").open("w", buffering=1) as log, \
         (directory / f"{name}.stderr").open("w") as diagnostics:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=diagnostics, cwd=directory, env=env)
        protocol = Protocol(proc, log)
        try:
            yield protocol
        finally:
            protocol.selector.close()
            proc.terminate()
            try:
                proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()


def start_ara(ara, args):
    options = {"Context": args.context, "Threads": 1, "Model_Path": args.model, "Hex_Size": SIZE,
               "CNN_Mode": "false", "Swap_Allowed": "false",
               "Nodes": getattr(args, "graphara_nodes", 800), "Simulations": 0,
               "Fixed_Movetime": getattr(args, "graphara_time_ms", 0),
               "Centi_Dirichlet_Epsilon": 0, "Temperature_Moves": 0, "Reuse_Tree": "false"}
    for key, value in options.items():
        ara.send(f"setoption name {key} value {value}")
    ara.ara("isready")
    ara.ara("play")
    ara.ara("set_autoeval false")
    ara.ara("mcts")


def occupied(state):
    return {colour: set(map(int, state["board_moves_" + colour].split())) for colour in COLOURS}


def connects(stones, colour):
    axis = int(colour == "blue")
    remaining = set(stones[colour])
    frontier = [cell for cell in remaining if divmod(cell, SIZE)[axis] == 0]
    remaining.difference_update(frontier)
    while frontier:
        x, y = divmod(frontier.pop(), SIZE)
        if (x, y)[axis] == SIZE - 1:
            return True
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)):
            a, b = x + dx, y + dy
            neighbour = a * SIZE + b
            if 0 <= a < SIZE and 0 <= b < SIZE and neighbour in remaining:
                frontier.append(neighbour)
                remaining.remove(neighbour)
    return False


def save_position(path, stones, turn):
    black = "".join(f"[{notation(cell)}]" for cell in sorted(stones["blue"]))
    white = "".join(f"[{notation(cell)}]" for cell in sorted(stones["red"]))
    onturn = COLOURS[turn][0].upper()
    path.write_text(f"(;AP[RainbowHex]FF[4]GM[11]SZ[11]PL[{onturn}];AB{black};AW{white})\n")


@cache
def load_rgsc(checkpoint):
    import torch
    from mcts_agent import RGSCEvaluator

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return RGSCEvaluator(checkpoint, 1.0)


def rgsc_move(args, stones, colour, turn, can_swap):
    import numpy as np
    from mcts_agent import BLUE, RED, Position, choose

    board = np.zeros(SIZE * SIZE, dtype=np.int8)
    board[list(stones["red"])] = RED
    board[list(stones["blue"])] = BLUE
    # Turn two enables the opponent adapter's swap action.
    position = Position(board, RED if colour == "red" else BLUE, 3 if turn == 2 and not can_swap else turn)
    return choose(position, load_rgsc(args.opponent), args.rgsc_simulations, 8, 1.5)


def play(args, opening, ara_colour, model_hash, opponent_hash):
    name = f"{notation(opening)}-{ara_colour}"
    directory = args.output / name
    directory.mkdir(exist_ok=True)
    result_file = directory / "result.json"
    if result_file.exists():
        cached = json.loads(result_file.read_text())
        if (cached["model_sha256"], cached["opponent_sha256"], cached["opponent_name"]) != (
            model_hash, opponent_hash, args.opponent_name
        ) or cached.get("swap_enabled", False) != args.swap or (
            cached.get("graphara_nodes_cap") != args.graphara_nodes
            or cached.get("graphara_time_ms", 0) != args.graphara_time_ms
        ) or (
            args.opponent_name == "mohex" and cached.get("mohex_games_cap") != args.mohex_games
        ) or (
            args.opponent_name == "rgsc" and cached.get("rgsc_simulations") != args.rgsc_simulations
        ) or (
            args.opponent_name == "wolve" and cached.get("wolve_time", 1.0) != args.wolve_time
        ):
            raise ValueError(f"Result at {result_file} belongs to a different benchmark")
        return cached
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    seed = 341110 + opening
    external = [str(args.opponent), "--quiet", "--use-logfile=0", f"--seed={seed}"]
    result = {"model_sha256": model_hash, "opponent_sha256": opponent_hash,
              "opponent_name": args.opponent_name, "opening": opening,
              "opening_notation": notation(opening), "graphara_seat": ara_colour,
              "swap_enabled": args.swap,
              "seed": seed, "graphara_nodes_cap": args.graphara_nodes,
              "graphara_time_ms": args.graphara_time_ms,
              "mohex_games_cap": args.mohex_games if args.opponent_name == "mohex" else None,
              "moves": [{"colour": "red", "cell": opening, "actor": "forced"}]}
    start = time.monotonic()
    graphara_colour = ara_colour
    if args.opponent_name == "wolve":
        result["wolve_time"] = args.wolve_time
    if args.opponent_name == "rgsc":
        result["rgsc_simulations"] = args.rgsc_simulations
        opponent_session = nullcontext()
    else:
        opponent_session = engine(external, directory, args.opponent_name, env)
    with engine([str(args.graphara)], directory, "graphara", env) as ara, \
         opponent_session as opponent:
        start_ara(ara, args)
        state = ara.ara(str(opening))
        if opponent is not None:
            opponent.gtp("boardsize 11")
            opponent.gtp(f"param_game allow_swap {int(args.swap)}")
        if args.opponent_name == "mohex":
            for key, value in (("num_threads", 1), ("use_time_management", 0),
                               ("max_games", args.mohex_games), ("max_time", 10)):
                opponent.gtp(f"param_mohex {key} {value}")
        elif args.opponent_name == "wolve":
            opponent.gtp(f"param_wolve max_time {args.wolve_time}")
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            sgf = Path(scratch) / "position.sgf"
            while "Winner" not in state:
                colour = state["onturn"]
                stones = occupied(state)
                filled = stones["red"] | stones["blue"]
                assert not stones["red"] & stones["blue"]
                who = "graphara" if colour == graphara_colour else args.opponent_name
                record = {"actor": who, "colour": colour}
                turn = len(result["moves"]) + 1
                can_swap = args.swap and colour == "blue" and turn == 2
                swapped = False
                if who == "graphara":
                    evaluation = ara.ara("eval")
                    record["nodes"] = int(evaluation["Nodes"])
                    # The checkpoint supplies placement priors only. Swapping takes
                    # the opposite side of the evaluated position.
                    swapped = can_swap and float(evaluation["Value"]) < 0
                    if can_swap:
                        record["value_without_swap"] = float(evaluation["Value"])
                    if not swapped:
                        state = ara.ara("engine_move")
                        cell = int(state["Engine_board_move"])
                elif opponent is None:
                    cell = rgsc_move(args, stones, colour, turn, can_swap)
                    swapped = cell == SIZE * SIZE
                    if not swapped:
                        state = ara.ara(str(cell))
                else:
                    if can_swap:
                        # Benzene's swap check requires a real Black first move.
                        # Transpose to preserve each side's connection direction.
                        opponent.gtp(f"play black {notation(transpose(opening))}")
                        reply = opponent.gtp("genmove white").lower()
                    else:
                        save_position(sgf, stones, colour)
                        opponent.gtp(f"loadsgf {sgf}")
                        reply = opponent.gtp(f"genmove {COLOURS[colour]}").lower()
                    if reply == "resign":
                        state["Winner"] = "maker" if colour == "blue" else "breaker"
                        result["resigned"] = who
                        break
                    swapped = reply in SWAP_MOVES
                    if not swapped:
                        cell = decode(reply)
                        if can_swap:
                            cell = transpose(cell)
                        state = ara.ara(str(cell))
                if swapped:
                    if not can_swap:
                        raise ValueError(f"Illegal {who} swap at {name}")
                    # The course pie rule exchanges player ownership. The stones,
                    # connection directions and colour to move stay as they are.
                    graphara_colour = ALTERNATE[graphara_colour]
                    result["swapped_by"] = who
                    result["moves"].append({**record, "action": "swap"})
                    continue
                if not 0 <= cell < SIZE * SIZE or cell in filled:
                    raise ValueError(f"Illegal {who} move {cell} at {name}")
                if state["onturn"] != ALTERNATE[colour]:
                    raise ValueError(f"Engine did not switch turns after {cell} at {name}")
                result["moves"].append({**record, "cell": cell})
        final = "red" if state["Winner"] == "maker" else "blue"
        final_stones = occupied(state)
        if "resigned" not in result and (
            not connects(final_stones, final) or connects(final_stones, ALTERNATE[final])
        ):
            raise ValueError(f"Declared winner disagrees with final filled-in board at {name}")
        result["final_filled_board"] = {colour: sorted(cells) for colour, cells in final_stones.items()}
        result["winner_colour"] = final
        result["winner"] = "graphara" if final == graphara_colour else args.opponent_name
        result["seconds"] = round(time.monotonic() - start, 2)
    temporary = result_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(result_file)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graphara", "opponent", "model", "output"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--opponent-name", choices=("mohex", "wolve", "rgsc"), default="mohex")
    parser.add_argument("--graphara-nodes", type=int, default=800)
    parser.add_argument("--graphara-time-ms", type=int, default=0)
    parser.add_argument("--mohex-games", type=int, default=1000)
    parser.add_argument("--rgsc-simulations", type=int, default=128)
    parser.add_argument("--wolve-time", type=float, default=1.0, help="Wolve seconds per move")
    parser.add_argument("--context", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--pairs", type=int, choices=range(1, 67), metavar="1–66", default=66)
    parser.add_argument("--opening", type=decode)
    parser.add_argument("--swap", action="store_true", help="Allow the second player to take the first player's colour")
    args = parser.parse_args()
    if min(args.graphara_nodes, args.mohex_games) < 1:
        parser.error("search budgets must be positive")
    if args.graphara_time_ms < 0:
        parser.error("--graphara-time-ms must be nonnegative")
    if args.rgsc_simulations < 1:
        parser.error("--rgsc-simulations must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    openings = [i * SIZE + j for i in range(SIZE) for j in range(i, SIZE)]
    random.Random(34111).shuffle(openings)
    cells = [args.opening] if args.opening is not None else openings[:args.pairs]
    model_hash = hashlib.sha256(args.model.read_bytes()).hexdigest()
    opponent_hash = hashlib.sha256(args.opponent.read_bytes()).hexdigest()
    records = []
    executor = ProcessPoolExecutor if args.opponent_name == "rgsc" else ThreadPoolExecutor
    with executor(args.workers) as pool:
        jobs = [pool.submit(play, args, opening, colour, model_hash, opponent_hash)
                for opening in cells for colour in COLOURS]
        for job in as_completed(jobs):
            result = job.result()
            records.append(result)
            print(json.dumps({key: result[key] for key in ("opening_notation", "graphara_seat",
                                                           "winner", "seconds")}), flush=True)
    wins = sum(row["winner"] == "graphara" for row in records)
    summary = {"pairs": len(cells), "games": len(records), "graphara_wins": wins,
               "graphara_win_rate": wins / len(records), "opponent": args.opponent_name,
               "graphara_nodes_cap": args.graphara_nodes,
               "graphara_time_ms": args.graphara_time_ms,
               "swap_enabled": args.swap,
               "swaps": {actor: sum(row.get("swapped_by") == actor for row in records)
                         for actor in ("graphara", args.opponent_name)},
               "model_sha256": model_hash, "opponent_sha256": opponent_hash}
    if args.opponent_name == "mohex":
        summary["mohex_games_cap"] = args.mohex_games
    if args.opponent_name == "wolve":
        summary["wolve_time"] = args.wolve_time
    if args.opponent_name == "rgsc":
        summary["rgsc_simulations"] = args.rgsc_simulations
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
