"""Run MoHex 2.0 as an offline benchmark opponent for 11x11 games."""

import os
import re
from subprocess import PIPE, Popen

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


MOHEX_COLOUR = {Colour.RED: "black", Colour.BLUE: "white"}
MOHEX_CELL = re.compile(r"([a-k])([1-9]|1[01])")
MOHEX_MAX_GAMES = 1000
MOHEX_MAX_TIME = 0.2


class MoHexAgent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)
        executable = os.environ.get("MOHEX_BINARY", "mohex")
        args = [executable, "--quiet", "--use-logfile=0"]
        if seed := os.environ.get("HEX_SEED"):
            args.append(f"--seed={seed}")
        self.process = Popen(args, stdin=PIPE, stdout=PIPE, text=True)
        self._command("boardsize 11")
        self._command("param_game allow_swap 1")
        self._command("param_mohex num_threads 1")
        self._command(f"param_mohex max_games {MOHEX_MAX_GAMES}")
        self._command(f"param_mohex max_time {MOHEX_MAX_TIME}")
        self._command("param_mohex use_parallel_solver 0")
        self._command("param_mohex use_time_management 0")

    def _play_cell(self, colour: Colour, move: Move) -> None:
        """Tell MoHex about a placement that it did not generate itself."""
        cell = f"{chr(ord('a') + move.y)}{move.x + 1}"
        self._command(f"play {MOHEX_COLOUR[colour]} {cell}")

    def _sync_opponent_move(self, opp_move: Move | None) -> None:
        """Apply the opponent's last course move to MoHex's position."""
        if opp_move is None:
            return
        if opp_move.is_swap():
            # The opponent swapped while White. Hex has already made us Blue.
            self._command("play white swap-pieces")
        else:
            self._play_cell(self.opp_colour(), opp_move)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """Synchronise the position and return MoHex's chosen move."""
        if board.size != 11:
            raise ValueError("This MoHex wrapper expects an 11x11 board")
        self._sync_opponent_move(opp_move)
        return self._request_move("genmove", turn, board)

    def _request_move(self, command: str, turn: int, board: Board) -> Move:
        """Decode a legal MoHex move from genmove or reg_genmove."""
        reply = self._command(f"{command} {MOHEX_COLOUR[self.colour]}")
        if reply == "swap-pieces" and turn == 2 and self.colour == Colour.BLUE:
            return Move(-1, -1)
        match = MOHEX_CELL.fullmatch(reply)
        if not match:
            raise RuntimeError(f"MoHex returned an unexpected move: {reply!r}")
        column, row = match.groups()
        move = Move(int(row) - 1, ord(column) - ord("a"))
        if board.tiles[move.x][move.y].colour is not None:
            raise RuntimeError(f"MoHex returned an occupied cell on turn {turn}: {reply}")
        return move

    def _command(self, command: str) -> str:
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        heading = self.process.stdout.readline()
        if not heading.startswith(("=", "?")):
            raise RuntimeError(f"Invalid MoHex reply to {command!r}: {heading!r}")

        # A complete GTP response ends with a blank line.
        lines = [heading[1:].strip()]
        while line := self.process.stdout.readline():
            if line == "\n":
                reply = "\n".join(lines).strip()
                if heading.startswith("?"):
                    raise RuntimeError(f"MoHex rejected {command!r}: {reply}")
                return reply
            lines.append(line.strip())
        raise RuntimeError(f"MoHex stopped before completing its reply to {command!r}")
