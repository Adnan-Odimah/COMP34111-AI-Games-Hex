"""Play one 11×11 game between pretrained GraphAra and RGSC engines."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from src.Board import Board
from src.Colour import Colour


SIZE = 11
GTP_COLUMNS = "ABCDEFGHJKL"


@contextmanager
def start_engine(command, directory):
    with subprocess.Popen(command, cwd=directory, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, bufsize=1) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()


def send(engine, command):
    engine.stdin.write(command + "\n")
    engine.stdin.flush()


def hexara_command(engine, command):
    send(engine, command)
    lines = []
    for line in engine.stdout:
        line = line.strip()
        if line == "readyok":
            return lines
        lines.append(line)
        if len(lines) > 2000:
            break
    raise RuntimeError(f"HexAra did not acknowledge {command!r}: {lines[-5:]}")


def rgsc_command(engine, command):
    send(engine, command)
    for line in engine.stdout:
        if line.startswith(("=", "?")):
            header = line.strip()
            for line in engine.stdout:
                if not line.strip():
                    break
            if header.startswith("?"):
                raise RuntimeError(f"RGSC rejected {command!r}: {header[1:].strip()}")
            return header[1:].strip()
    raise RuntimeError(f"RGSC exited while answering {command!r}")


def graphara_position(path, moves):
    # HexAra's SGF uses W for its Red (top-to-bottom) stones and B for Blue.
    stones = {Colour.BLUE: [], Colour.RED: []}
    for colour, row, col in moves:
        stones[colour].append(f"[{chr(ord('a') + row)}{col + 1}]")
    path.write_text(f"(;GM[11]SZ[{SIZE}]PL[W];AB{''.join(stones[Colour.BLUE])}"
                    f";AW{''.join(stones[Colour.RED])})\n")


def graphara_move(engine, position, moves):
    graphara_position(position, moves)
    hexara_command(engine, f"sgf {position}")
    hexara_command(engine, "eval")
    for line in hexara_command(engine, "engine_move"):
        if line.startswith("Engine_board_move: "):
            index = int(line.split()[-1])
            if 0 <= index < SIZE * SIZE:
                return divmod(index, SIZE)
    raise RuntimeError("HexAra did not provide a board move")


def rgsc_coordinate(row, col):
    # RGSC Black connects left-to-right, and its internal diagonal runs the other way.
    return f"{GTP_COLUMNS[row]}{SIZE - col}"


def play(hexara, graphara_weights, rgsc, config, rgsc_weights, simulations):
    settings = (f"nn_file_name={rgsc_weights}:env_board_size={SIZE}:env_hex_use_swap_rule=false:"
                f"actor_num_simulation={simulations}:actor_use_dirichlet_noise=false:program_quiet=true")
    with TemporaryDirectory(prefix="hex-match-", dir="/tmp") as temp:
        position = Path(temp) / "position.sgf"
        with start_engine([str(hexara)], temp) as graphara, start_engine(
            [str(rgsc), "-mode", "console", "-conf_file", str(config), "-conf_str", settings], temp
        ) as iclr:
            for name, value in (("Model_Path", graphara_weights), ("Hex_Size", SIZE),
                                ("Swap_Allowed", "false"), ("Context", "cpu"),
                                ("Threads", 1), ("Nodes", simulations)):
                send(graphara, f"setoption name {name} value {value}")
            for command in ("isready", "play", "set_autoeval false", "mcts"):
                hexara_command(graphara, command)
            rgsc_command(iclr, f"boardsize {SIZE}")
            rgsc_command(iclr, "clear_board")

            board = Board(SIZE)
            moves = []
            for turn in range(SIZE * SIZE):
                if turn % 2 == 0:
                    name, colour = "GraphAra", Colour.RED
                    row, col = graphara_move(graphara, position, moves)
                else:
                    name, colour = "RGSC", Colour.BLUE
                    answer = rgsc_command(iclr, "genmove white").upper()
                    if answer == "RESIGN":
                        print(f"Winner: GraphAra (RGSC resigned after {turn} moves)")
                        return
                    if not re.fullmatch(r"[A-HJ-L](?:[1-9]|1[01])", answer):
                        raise RuntimeError(f"RGSC returned an invalid move: {answer!r}")
                    row, col = GTP_COLUMNS.index(answer[0]), SIZE - int(answer[1:])
                tile = board.tiles[row][col]
                if tile.colour is not None:
                    raise RuntimeError(f"{name} played an occupied cell at row {row + 1}, column {col + 1}")
                tile.colour = colour
                moves.append((colour, row, col))
                print(f"{turn + 1:3}  {name:8}  {rgsc_coordinate(row, col)}", flush=True)
                if board.has_ended(colour):
                    print(f"Winner: {name} ({turn + 1} moves)")
                    return
                if colour == Colour.RED:
                    rgsc_command(iclr, f"play black {rgsc_coordinate(row, col)}")
            raise RuntimeError("Full Hex board without a winner")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hexara", "graphara_weights", "rgsc", "rgsc_config", "rgsc_weights"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--simulations", type=int, default=32)
    args = parser.parse_args()
    if args.simulations < 1:
        parser.error("--simulations must be positive")
    paths = [args.hexara, args.graphara_weights, args.rgsc, args.rgsc_config, args.rgsc_weights]
    for path in paths:
        if not path.is_file():
            parser.error(f"File unavailable: {path}")
    limiter = Path(__file__).with_name("run_local_limited.sh")
    if subprocess.run(["bash", str(limiter), "--require-limits"]).returncode:
        parser.exit(1, "Start the match via tools/csf3/run_local_limited.sh.\n")
    play(*(path.resolve() for path in paths), args.simulations)


if __name__ == "__main__":
    main()
