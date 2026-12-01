"""Convert a completed Hex.py match log into offline training positions."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re

from src.Board import Board
from src.Colour import Colour
from src.Move import Move

from .graph_input import CELLS, SWAP_ACTION, encode_position
from .replay import ReplayPosition, replay_game


FORCED_OPENING_TURNS = (1, 3)
FORCED_OPENING_MARKER = "# graphara_forced_opening_turns=1,3"
RANDOM_OPENING_TURNS = 3
OPENING_POLICY_PREFIX = "# graphara_opening_policy="


# Hex.py writes the comma inside a move such as RED(x=5, y=2) unquoted.
_TURN_LINE = re.compile(
    r"(?P<turn>\d+),(?P<player>.+),(?P<colour>RED|BLUE)"
    r"(?:SWAP\(\)|\(x=(?P<row>\d+), y=(?P<column>\d+)\)),\d+"
)


@dataclass(frozen=True)
class _LoggedTurn:
    player: str
    colour: Colour
    move: Move


def _parse_turn(line: str, expected_turn: int) -> _LoggedTurn:
    """Read one move line and check its place in the game."""
    match = _TURN_LINE.fullmatch(line)
    if not match or int(match["turn"]) != expected_turn:
        raise ValueError(f"Invalid move record for turn {expected_turn}: {line!r}")

    if match["row"] is None:
        move = Move(-1, -1)
    else:
        move = Move(int(match["row"]), int(match["column"]))
    return _LoggedTurn(match["player"], Colour[match["colour"]], move)


def replay_log(text: str) -> list[ReplayPosition]:
    """Read an 11x11 course log and replay it from the two starting seats."""
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if len(lines) < 5 or not lines[-1].startswith("winner,"):
        raise ValueError("Expected moves, two time totals, and a winner record")
    winner, _, outcome = lines[-1].removeprefix("winner,").rpartition(",")
    if outcome != "WIN":
        raise ValueError(f"Expected a completed game ending in WIN, got {outcome!r}")

    # The last three lines are both time totals and the winner record.
    turns = [_parse_turn(line, turn) for turn, line in enumerate(lines[:-3], start=1)]
    players = (turns[0].player, turns[1].player)
    if players[0] == players[1]:
        raise ValueError("The log must name two distinct players")
    time_totals = [line.rpartition(",") for line in lines[-3:-1]]
    if {name for name, _, _ in time_totals} != set(players) or any(
        not elapsed.isdecimal() for _, _, elapsed in time_totals
    ):
        raise ValueError("Invalid player time totals")
    if winner not in players or winner != turns[-1].player:
        raise ValueError("The winner must be a starting player and make the final move")

    # The first two turns identify the starting seats, even when turn 2 is a swap.
    positions = replay_game((turn.move for turn in turns), players.index(winner) + 1)
    for logged, position in zip(turns, positions, strict=True):
        # The log records the swapper's new colour, while replay stores their old colour.
        logged_colour = Colour.RED if logged.move.is_swap() else position.colour
        if logged.player != players[position.player - 1] or logged.colour != logged_colour:
            raise ValueError(f"Player or colour disagrees with replay on turn {position.turn}")

    # The winner's last placement must complete their path across the board.
    final = positions[-1]
    if final.move.is_swap():
        raise ValueError("A swap cannot end the game")
    board = Board.from_string("\n".join(" ".join(row) for row in final.board.split(",")))
    if board.has_ended(final.colour):
        raise ValueError("The winning path was complete before the final move")
    board.set_tile_colour(final.move.x, final.move.y, final.colour)
    if not board.has_ended(final.colour):
        raise ValueError("The final move did not complete a winning path")

    return positions


def opening_policy_actions(text: str, positions: list[ReplayPosition]) -> dict[int, int]:
    """Read and validate MoHex's policy targets for the three random opening turns."""
    header = text.partition("\n")[0]
    if not header.startswith(OPENING_POLICY_PREFIX):
        return {}
    actions = header.removeprefix(OPENING_POLICY_PREFIX).split(",")
    if len(actions) != RANDOM_OPENING_TURNS or len(positions) < RANDOM_OPENING_TURNS:
        raise ValueError("Expected exactly three opening policy targets")

    policy = {}
    for position, raw_action in zip(positions[:RANDOM_OPENING_TURNS], actions, strict=True):
        action = int(raw_action)
        features, _, _ = encode_position(position)
        legal = (0 <= action < CELLS and features[action] == 0) or (
            action == SWAP_ACTION and features[-1] == 1
        )
        if not legal:
            raise ValueError(f"Illegal opening policy target for turn {position.turn}: {action}")
        policy[position.turn] = action
    return policy


def main() -> None:
    """Read one match log and print one JSON object per training position."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Match log created by Hex.py -l")
    args = parser.parse_args()
    try:
        positions = replay_log(args.log.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.log}: {error}\n")

    for position in positions:
        print(json.dumps({
            "turn": position.turn,
            "board": position.board,
            "player": position.player,
            "colour": position.colour.to_protocol_char(),
            "move": [position.move.x, position.move.y],
            "value": position.value,
        }))


if __name__ == "__main__":
    main()
