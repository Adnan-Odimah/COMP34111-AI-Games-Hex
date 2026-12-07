"""Bridge completed Hex game replays and GraphAra training.

Each replay position captures the board before a move. This module flattens
that board in row order and encodes the recorded move and outcome as training
targets. Cell indices use ``row * SIZE + column`` throughout the model.
"""

from src.Move import Move

from .replay import ReplayPosition


SIZE = 11
CELLS = SIZE * SIZE
CELL_VALUES = {"0": 0, "R": 1, "B": -1}


def encode_move(move: Move) -> int:
    """Return the row-major cell index for a legal move, or 121 for a swap."""
    return CELLS if move.is_swap() else move.x * SIZE + move.y


def encode_position(position: ReplayPosition) -> tuple[list[int], int, int]:
    """Return ``(features, action, outcome)`` for one replay position.

    The first 121 features encode empty, Red, and Blue cells as 0, 1, and -1.
    The last two encode the colour to move and whether a swap is available.
    The action is the chosen cell index, or 121 for a swap. The outcome is
    +1 if the player to move eventually won and -1 if they lost.

    Raises ValueError if the board has dimensions other than 11 by 11.
    """
    rows = position.board.split(",")
    if len(rows) != SIZE or any(len(row) != SIZE for row in rows):
        raise ValueError("GraphAra expects an 11x11 board")

    # Store cells in row order, then append the side to move and swap availability.
    features = [CELL_VALUES[cell] for row in rows for cell in row]
    features.append(CELL_VALUES[position.colour.to_protocol_char()])
    features.append(int(position.turn == 2))

    return features, encode_move(position.move), position.value
