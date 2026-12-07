"""Replay recorded Hex moves to prepare offline training examples."""

from collections.abc import Iterable
from dataclasses import dataclass

from src.Board import Board
from src.Colour import Colour
from src.Move import Move


@dataclass(frozen=True)
class ReplayPosition:
    """A board snapshot and its labels from before a recorded move."""

    turn: int
    board: str
    player: int
    colour: Colour
    move: Move
    value: int


def replay_game(moves: Iterable[Move], winning_player: int) -> list[ReplayPosition]:
    """Replay moves from an empty board with player 1 opening as Red.

    The winner is the player number from the game result. A move prefix is
    enough to replay positions for a hand check. Each board snapshot uses the
    course protocol format, with comma-separated rows of R, B, and 0.
    """
    if winning_player not in (1, 2):
        raise ValueError("The winning player must be 1 or 2")

    board = Board()
    colours = {1: Colour.RED, 2: Colour.BLUE}
    positions = []

    for turn, move in enumerate(moves, start=1):
        player = 1 if turn % 2 else 2
        colour = colours[player]
        # Save the position before either placing a stone or changing colours.
        positions.append(
            ReplayPosition(
                turn=turn,
                board=board.to_protocol_string(),
                player=player,
                colour=colour,
                move=move,
                value=1 if player == winning_player else -1,
            )
        )

        if move.is_swap():
            if turn != 2:
                raise ValueError(f"Turn {turn}: swap is only legal on turn 2")
            # Player identity and the opening stone stay fixed during a swap.
            colours[1], colours[2] = colours[2], colours[1]
        else:
            x, y = move.x, move.y
            if not (0 <= x < board.size and 0 <= y < board.size):
                raise ValueError(f"Turn {turn}: move ({x}, {y}) is outside the board")
            if board.tiles[x][y].colour is not None:
                raise ValueError(f"Turn {turn}: cell ({x}, {y}) is already occupied")
            board.set_tile_colour(x, y, colour)

    return positions
