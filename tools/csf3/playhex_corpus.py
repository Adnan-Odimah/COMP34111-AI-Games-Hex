"""Select a fixed supervised corpus from a PlayHex JSON.gz export."""

import argparse
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
import re


SIZE = 11
CELLS = SIZE * SIZE
SELECTION = "playhex-human-11x11-path-wins-v3"
RESIGN_SELECTION = "playhex-human-11x11-path-or-resign-v1"
BOT_SELECTION = "playhex-human-and-bot-11x11-v1"
MOHEX_SELECTION = "mohex-11x11-teacher-v1"
COLOURS = {"red": 1, "blue": -1}
COORD = re.compile(r"([a-k])([1-9]|1[01])")
NEIGHBOURS = ((0, -1), (0, 1), (-1, 0), (-1, 1), (1, 0), (1, -1))


def has_path(board, colour):
    starts = ((0, i) if colour == 1 else (i, 0) for i in range(SIZE))
    pending = [(row, col) for row, col in starts if board[row * SIZE + col] == colour]
    visited = set(pending)
    while pending:
        row, col = pending.pop()
        if (row if colour == 1 else col) == SIZE - 1:
            return True
        for dr, dc in NEIGHBOURS:
            r, c = row + dr, col + dc
            if (0 <= r < SIZE and 0 <= c < SIZE and (r, c) not in visited
                    and board[r * SIZE + c] == colour):
                visited.add((r, c))
                pending.append((r, c))
    return False


def normalize(game):
    """Map PlayHex's swap-pieces notation to the course engine's swap-sides rule."""
    board = [0] * CELLS
    actions = []
    swapped = False
    for turn, move in enumerate(game["moves"].split(), start=1):
        if move == "swap-pieces" and turn == 2:
            actions.append(CELLS)
            swapped = True
            continue
        match = COORD.fullmatch(move)
        if not match:
            return None
        row, col = int(match[2]) - 1, ord(match[1]) - ord("a")
        if swapped:
            row, col = col, row
        action = row * SIZE + col
        if board[action]:
            return None
        board[action] = (1 if turn % 2 else -1) * (-1 if swapped else 1)
        actions.append(action)
    if not actions or len(actions) > CELLS + 1:
        return None
    winner = COLOURS[game["winner"]]
    if game.get("outcome") == "resign":
        if has_path(board, 1) or has_path(board, -1):
            return None
    else:
        colour = winner * (-1 if swapped else 1)
        if winner != (1 if len(actions) % 2 else -1) or not has_path(board, colour):
            return None
    return {"id": game["id"], "actions": actions, "winner": winner}


def replay(game):
    """Replay played actions, using expert policy labels when available."""
    board = [0] * CELLS
    swapped = False
    opening_policy = game.get("opening_policy", ())
    for turn, action in enumerate(game["actions"], start=1):
        seat = 1 if turn % 2 else -1
        colour = -seat if swapped else seat
        if turn != 1 or not game.get("forced_opening"):
            target = opening_policy[turn - 1] if turn <= len(opening_policy) else action
            yield board + [colour, int(turn == 2)], target, 1 if seat == game["winner"] else -1
        if action == CELLS:
            swapped = True
        else:
            board[action] = colour


def weaker_rating(game):
    ratings = (game.get("playerRedRating"), game.get("playerBlueRating"))
    if game.get("rated") and all(type(rating) in (int, float) and isfinite(rating) for rating in ratings):
        return min(ratings)
    return None


def write_corpus(output, train, validation, metadata):
    games = train + validation
    metadata = {**metadata, "train_games": len(train), "validation_games": len(validation),
                "swapped_games": sum(CELLS in game["actions"] for game in games)}
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        print(json.dumps(metadata), file=stream)
        for split, records in (("train", train), ("validation", validation)):
            for game in records:
                print(json.dumps({**game, "split": split}, separators=(",", ":")), file=stream)
    temporary.replace(output)
    print(json.dumps(metadata), flush=True)


def split_games(games):
    games.sort(key=lambda game: hashlib.sha256(f"split:{game['id']}".encode()).digest())
    split = len(games) - max(1, len(games) // 5) if games else 0
    return games[:split], games[split:]


def prepare(source, output, rating_experiment=False, include_resignations=False,
            include_bots=False):
    def has_bot(game):
        return "bot" in (game["playerRedType"], game["playerBlueType"])

    with gzip.open(source, "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    outcomes = ("path", "resign") if include_resignations else ("path",)
    candidates = [game for game in archive
                  if game.get("boardsize") == SIZE and game.get("allowSwap") is True
                  and game.get("handicap") == 0
                  and game.get("playerRedType") in ("player", "bot")
                  and game.get("playerBlueType") in ("player", "bot")
                  and (include_bots or not has_bot(game))
                  and game.get("outcome") in outcomes and game.get("winner") in COLOURS]
    archive_count = len(archive)
    del archive
    candidates.sort(key=lambda game: (has_bot(game), game["outcome"] != "path", not game.get("rated"),
                                      hashlib.sha256(game["id"].encode()).digest()))
    selected = {outcome: [] for outcome in outcomes}
    bots = {outcome: [] for outcome in outcomes}
    seen_ids, seen_moves, ratings = set(), set(), {}
    for game in candidates:
        record = normalize(game)
        if record is None or record["id"] in seen_ids:
            continue
        moves = tuple(record["actions"])
        if moves in seen_moves:
            continue
        seen_ids.add(record["id"])
        seen_moves.add(moves)
        if include_resignations or include_bots:
            record["outcome"] = game["outcome"]
        bot_game = has_bot(game)
        if include_bots:
            record["has_bot"] = bot_game
        (bots if bot_game else selected)[game["outcome"]].append(record)
        if rating_experiment:
            rating = weaker_rating(game)
            if rating is not None:
                ratings[record["id"]] = rating
    game_count = sum(map(len, selected.values())) + sum(map(len, bots.values()))
    if game_count < 2:
        raise ValueError(f"Need at least two eligible unique games, found {game_count}")

    checksum = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    metadata = {"source": source.name, "archive_sha256": checksum.hexdigest(),
                "archive_games": archive_count, "selection": SELECTION}
    train, validation = split_games(selected["path"])
    if include_resignations:
        resign_train, resign_validation = split_games(selected["resign"])
        metadata.update(selection=RESIGN_SELECTION, resign_train_games=len(resign_train),
                        resign_validation_games=len(resign_validation))
        train.extend(resign_train)
        validation.extend(resign_validation)
    if include_bots:
        metadata.update(selection=BOT_SELECTION, bot_train_games=0, bot_validation_games=0)
        for outcome, games in bots.items():
            bot_train, bot_validation = split_games(games)
            metadata["bot_train_games"] += len(bot_train)
            metadata["bot_validation_games"] += len(bot_validation)
            if outcome == "resign":
                metadata["resign_train_games"] += len(bot_train)
                metadata["resign_validation_games"] += len(bot_validation)
            train.extend(bot_train)
            validation.extend(bot_validation)
    if not train or not validation:
        raise ValueError("The selection needs at least one game in each split")
    if not rating_experiment:
        write_corpus(output, train, validation, metadata)
        return

    rated = sorted((game for game in train if game["id"] in ratings),
                   key=lambda game: (-ratings[game["id"]], game["id"]))
    if len(rated) < 4:
        raise ValueError("The rating experiment needs at least four training games with both ratings")
    count = len(rated) // 4
    strongest, rest = rated[:count], rated[count:]
    rest.sort(key=lambda game: hashlib.sha256(f"rating-control:{game['id']}".encode()).digest())
    output.mkdir(parents=True, exist_ok=True)
    for name, games in (("strongest", strongest), ("control", rest[:count])):
        values = [ratings[game["id"]] for game in games]
        write_corpus(output / f"{name}.jsonl", games, validation,
                     {**metadata, "rating_group": name, "rated_training_pool": len(rated),
                      "weaker_player_rating_min": min(values), "weaker_player_rating_max": max(values)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rating-experiment", action="store_true",
                        help="Write strong-player and matched control corpora to the output directory")
    parser.add_argument("--include-resignations", action="store_true",
                        help="Add games decided by resignation to the supervised corpus")
    parser.add_argument("--include-bots", action="store_true",
                        help="Add games featuring recorded bots to the supervised corpus")
    args = parser.parse_args()
    if args.include_bots and args.rating_experiment:
        parser.error("the human rating experiment does not support bot games")
    prepare(args.archive, args.output, args.rating_experiment, args.include_resignations,
            args.include_bots)
