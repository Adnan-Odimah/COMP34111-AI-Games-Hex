"""Convert completed Hex.py match logs into graph examples for GraphAra.

Run with ``python -m training.graph_dataset LOG_DIRECTORY OUTPUT_DIRECTORY``.
The output is two gzip-compressed JSONL files and a manifest. Each line is
one graph before a move, with a policy target, the played action and the
acting player's eventual win (+1) or loss (-1). Only complete, unique games
are used.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .graph_input import action_index, build_graph, encode_position
from .mohex_log import (
    FORCED_OPENING_MARKER,
    FORCED_OPENING_TURNS,
    opening_policy_actions,
    replay_log,
)
from .replay import ReplayPosition


TRAIN_GAMES = 8000
VALIDATION_GAMES = 2000
SEED = 42


def encode_example(
    position: ReplayPosition, game_id: str, policy_action: int | None = None
) -> dict:
    """Build one JSON-ready graph and its two supervised learning targets."""
    features, played_action, value = encode_position(position)
    action = played_action if policy_action is None else policy_action
    graph = build_graph(features)
    if not (0 <= action < len(graph.legal_mask) and graph.legal_mask[action]):
        raise ValueError(f"Game {game_id} has an illegal target at turn {position.turn}")

    return {
        "game_id": game_id,
        "turn": position.turn,
        "player": position.player,
        "node_features": graph.node_features,
        "edges": graph.edges,
        "node_actions": graph.node_actions,
        "legal_mask": graph.legal_mask,
        "action": action,
        "played_action": played_action,
        "value": value,
    }


def _write_splits(
    paths: list[Path], output: Path, train_games: int, validation_games: int
) -> dict:
    """Assign complete games to splits and stream their graphs to disk."""
    splits = {
        "train": {"file": "train.jsonl.gz", "games": 0, "positions": 0},
        "validation": {"file": "validation.jsonl.gz", "games": 0, "positions": 0},
    }
    seen = set()
    required = train_games + validation_games
    duplicate_logs = 0
    invalid_logs = 0
    invalid_examples = []

    with (
        gzip.open(output / splits["train"]["file"], "wt", encoding="utf-8", compresslevel=1) as train,
        gzip.open(
            output / splits["validation"]["file"], "wt", encoding="utf-8", compresslevel=1
        ) as validation,
    ):
        for path in paths:
            try:
                log = path.read_text(encoding="utf-8")
                positions = replay_log(log)
                opening_policy = opening_policy_actions(log, positions)
            except (OSError, ValueError) as error:
                invalid_logs += 1
                if len(invalid_examples) < 3:
                    invalid_examples.append(f"{path}: {error}")
                continue

            # Ignore elapsed times and player names when identifying duplicate games.
            moves = bytes(action_index(position.move) for position in positions)
            game_id = hashlib.sha256(moves).hexdigest()
            if game_id in seen:
                duplicate_logs += 1
                continue
            seen.add(game_id)

            # Assign the game once so all of its positions stay in the same split.
            if splits["train"]["games"] < train_games:
                split, stream = splits["train"], train
            else:
                split, stream = splits["validation"], validation

            # Legacy logs skip forced turns without recorded teacher targets.
            marked = log.startswith(FORCED_OPENING_MARKER + "\n")
            forced_turns = FORCED_OPENING_TURNS if marked else ()
            for position in positions:
                if position.turn in forced_turns:
                    continue
                example = encode_example(position, game_id, opening_policy.get(position.turn))
                stream.write(json.dumps(example, separators=(",", ":")) + "\n")
                split["positions"] += 1
            split["games"] += 1
            if len(seen) == required:
                break

    if len(seen) != required:
        message = (
            f"Need {required} unique completed games, found {len(seen)} "
            f"({duplicate_logs} duplicates, {invalid_logs} invalid logs)"
        )
        if invalid_examples:
            message += "\n" + "\n".join(invalid_examples)
        raise ValueError(message)

    return {
        "splits": splits,
        "duplicate_logs": duplicate_logs,
        "invalid_logs": invalid_logs,
        "invalid_log_examples": invalid_examples,
    }


def convert_logs(
    log_directory: Path,
    output: Path,
    train_games: int = TRAIN_GAMES,
    validation_games: int = VALIDATION_GAMES,
    seed: int = SEED,
) -> dict:
    """Read course .log files and publish a complete, seeded dataset."""
    if min(train_games, validation_games) < 0 or train_games + validation_games == 0:
        raise ValueError("Split sizes must be non-negative and total at least one game")
    if not log_directory.is_dir():
        raise ValueError(f"Log directory does not exist: {log_directory}")
    if output.exists():
        raise ValueError(f"Output path already exists: {output}")

    paths = sorted(path for path in log_directory.rglob("*.log") if path.is_file())
    required = train_games + validation_games
    if len(paths) < required:
        raise ValueError(f"Need {required} unique completed games, found only {len(paths)} .log files")
    random.Random(seed).shuffle(paths)

    # Publish both splits together after all requested examples are written.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        manifest = {
            "schema_version": 1,
            "seed": seed,
            **_write_splits(paths, staging, train_games, validation_games),
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return manifest


def main() -> None:
    """Parse dataset options and print the completed split counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_directory", type=Path, help="Directory containing Hex.py .log files")
    parser.add_argument("output", type=Path, help="New directory for the graph dataset")
    parser.add_argument("--train-games", type=int, default=TRAIN_GAMES)
    parser.add_argument("--validation-games", type=int, default=VALIDATION_GAMES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        manifest = convert_logs(
            args.log_directory, args.output, args.train_games, args.validation_games, args.seed
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
