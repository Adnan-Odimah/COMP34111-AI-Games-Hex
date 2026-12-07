"""Build a supervised corpus from complete MoHex self-play games.

Accept native MoHex JSON logs, Hex.py match logs, or a GraphAra dataset with
an existing split. Output compact game records for the supervised trainer.
"""

import argparse
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path

from .playhex_corpus import CELLS, COORD, MOHEX_SELECTION, SIZE, has_path, split_games, write_corpus


def _game_record(actions: list[int], winning_seat: int, forced_opening: bool) -> dict:
    """Record the winner and give identical action sequences the same ID."""
    return {"id": hashlib.sha256(bytes(actions)).hexdigest(), "actions": actions,
            "winner": 1 if winning_seat == 1 else -1, "forced_opening": forced_opening}


def convert(game):
    """Validate a native MoHex game against the board and final score."""
    if game["board_size"] != SIZE or game["allow_swap"] is not True:
        raise ValueError("Expected 11×11 games with swap enabled")
    board = [0] * CELLS
    actions = []
    swapped = False
    winner = None
    for turn, record in enumerate(game["moves"], start=1):
        if winner is not None:
            raise ValueError("Moves after a winning connection")
        seat = 1 if turn % 2 else 2
        colour = (1 if seat == 1 else -1) * (-1 if swapped else 1)
        expected_colour = "black" if colour == 1 else "white"
        if record["seat"] != seat or record["colour"] != expected_colour:
            raise ValueError(f"Invalid seat or colour on turn {turn}")
        if record.get("origin") not in (None, "mohex", "forced_opening"):
            raise ValueError(f"Non-MoHex move on turn {turn}")
        move = record["move"]
        if move == "swap-pieces" and turn == 2:
            actions.append(CELLS)
            swapped = True
            continue
        match = COORD.fullmatch(move)
        if not match:
            raise ValueError(f"Invalid move {move!r} on turn {turn}")
        action = (int(match[2]) - 1) * SIZE + ord(match[1]) - ord("a")
        if board[action]:
            raise ValueError(f"Repeated move {move!r}")
        actions.append(action)
        board[action] = colour
        if has_path(board, colour):
            winner = seat
    if (winner is None or winner != game["winner_seat"] or
            swapped != game["swapped"] or game["winner_colour"] != expected_colour or
            game["final_score"] != expected_colour[0].upper() + "+"):
        raise ValueError("Recorded result disagrees with Hex replay")
    return _game_record(actions, winner, game["forced_opening"])


def convert_hex_log(text: str) -> dict:
    """Replay a Hex.py match log and encode the moves for the trainer."""
    from training.graph_input import encode_move
    from training.mohex_log import replay_log

    positions = replay_log(text)
    actions = [encode_move(position.move) for position in positions]
    # The course replay checks that the final move belongs to the winner.
    return _game_record(actions, positions[-1].player, forced_opening=False)


def convert_graph_game(game_id, rows):
    """Recover a game's played actions, outcome and three opening policy targets."""
    actions = []
    opening_policy = []
    values = []
    board = [0] * CELLS
    swapped = False
    winning_seat = None
    for turn, row in enumerate(rows, start=1):
        if winning_seat is not None:
            raise ValueError(f"{game_id}: moves after a winning connection")
        seat = 1 if turn % 2 else 2
        if row["turn"] != turn or row["player"] != seat:
            raise ValueError(f"{game_id}: missing or misordered turn {turn}")
        action, target = row["played_action"], row["action"]
        for move in (action, target):
            if type(move) is not int or not (
                (0 <= move < CELLS and board[move] == 0) or (move == CELLS and turn == 2)
            ):
                raise ValueError(f"{game_id}: illegal move or target on turn {turn}")
        if turn <= 3:
            opening_policy.append(target)
        elif action != target:
            raise ValueError(f"{game_id}: played action and target disagree after the opening")
        if action == CELLS:
            swapped = True
        else:
            board[action] = (1 if seat == 1 else -1) * (-1 if swapped else 1)
            if has_path(board, board[action]):
                winning_seat = seat
        actions.append(action)
        values.append(row["value"])

    if len(opening_policy) != 3 or winning_seat is None:
        raise ValueError(f"{game_id}: incomplete game")
    if any(value != (1 if (turn % 2 == 1) == (winning_seat == 1) else -1)
           for turn, value in enumerate(values, start=1)):
        raise ValueError(f"{game_id}: inconsistent seat values")
    record = _game_record(actions, winning_seat, forced_opening=False)
    if record["id"] != game_id:
        raise ValueError(f"{game_id}: ID does not match the played actions")
    return {**record, "opening_policy": opening_policy}


def convert_graph_dataset(directory):
    """Read both graph shards, validating counts and preserving split membership."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    splits = {}
    seen = set()
    for split in ("train", "validation"):
        info = manifest["splits"][split]
        records = splits[split] = []
        positions = 0
        with gzip.open(directory / info["file"], "rt", encoding="utf-8") as stream:
            rows = (json.loads(line) for line in stream)
            for game_id, game in groupby(rows, key=lambda row: row["game_id"]):
                if game_id in seen:
                    raise ValueError(f"{game_id}: repeated game in the dataset")
                record = convert_graph_game(game_id, game)
                seen.add(game_id)
                records.append(record)
                positions += len(record["actions"])
        if len(records) != info["games"] or positions != info["positions"]:
            raise ValueError(f"{split}: game or position count differs from the manifest")
    return splits["train"], splits["validation"]


def main():
    """Collect unique games and write the trainer's JSONL corpus."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("directories", type=Path, nargs="*", help="Directories containing native MoHex JSON logs")
    parser.add_argument("--hex-log", type=Path, action="append", default=[],
                        help="A MoHex self-play log from Hex.py. Repeat for each game.")
    parser.add_argument("--graph-dataset", type=Path,
                        help="Completed GraphAra dataset directory with recorded opening targets")
    args = parser.parse_args()
    if args.graph_dataset:
        if args.directories or args.hex_log:
            parser.error("--graph-dataset already contains both splits")
        try:
            train, validation = convert_graph_dataset(args.graph_dataset)
        except (KeyError, OSError, ValueError) as error:
            parser.error(f"{args.graph_dataset}: {error}")
        if not train or not validation:
            parser.error("Both GraphAra splits must contain games")
        checksum = hashlib.sha256(json.dumps([train, validation], sort_keys=True).encode()).hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_corpus(args.output, train, validation,
                     {"selection": MOHEX_SELECTION, "source_sha256": checksum})
        return
    if not args.directories and not args.hex_log:
        parser.error("Provide a MoHex log directory or at least one --hex-log")

    paths = list(args.hex_log)
    hex_logs = set(paths)
    for directory in args.directories:
        native_paths = sorted(directory.glob("game-*.json"))
        if not native_paths:
            parser.error(f"No game logs in {directory}")
        paths.extend(native_paths)

    games = {}
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
            record = convert_hex_log(text) if path in hex_logs else convert(json.loads(text))
        except (KeyError, OSError, ValueError) as error:
            parser.error(f"{path}: {error}")
        previous = games.setdefault(record["id"], record)
        if previous != record:
            parser.error(f"{path}: duplicate move sequence has conflicting metadata")

    train, validation = split_games(list(games.values()))
    if not train or not validation:
        parser.error("Need at least two eligible unique games")
    checksum = hashlib.sha256(json.dumps(games, sort_keys=True).encode()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_corpus(args.output, train, validation,
                 {"selection": MOHEX_SELECTION, "source_sha256": checksum})


if __name__ == "__main__":
    main()
