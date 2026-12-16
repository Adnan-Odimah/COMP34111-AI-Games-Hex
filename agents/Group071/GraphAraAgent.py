import os
import subprocess

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

HERE = os.path.dirname(os.path.abspath(__file__))


class GraphAraAgent(AgentBase):
    """Python shell around a C++ engine (GraphSAGE network + MCTS) that reads/writes the course's text protocol."""

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.agent_process = subprocess.Popen(
            [os.path.join(HERE, "engine"), os.path.join(HERE, "weights.bin")],
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        board_string = board.to_protocol_string()
        if opp_move is None:
            command = f"START;;{board_string};{turn};"
        elif opp_move.x == -1 and opp_move.y == -1:
            command = f"SWAP;;{board_string};{turn};"
        else:
            command = f"CHANGE;{opp_move.x},{opp_move.y};{board_string};{turn};"
        self.agent_process.stdin.write(command + "\n")
        self.agent_process.stdin.flush()
        response = self.agent_process.stdout.readline().rstrip()
        if not response:
            raise RuntimeError(f"engine sent no move (exit code {self.agent_process.poll()})")
        x, y = map(int, response.split(","))
        return Move(x, y)
