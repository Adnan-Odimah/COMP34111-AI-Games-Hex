"""Extract game trajectories and targets from the team's saved split files."""
import argparse
import gzip
import json
from pathlib import Path

import orjson


def extract(source, destination, expected):
    games = positions = swaps = 0
    previous = None
    with gzip.open(source, "rb") as stream, destination.open("w") as moves:
        for row in map(orjson.loads, stream):
            game = row["game_id"]
            if game != previous:
                assert row["turn"] == 1
                print("game", file=moves)
                previous = game
                turn = 0
                games += 1
            turn += 1
            assert turn == row["turn"]
            colour = row["node_features"][0][2]
            print(colour, row["played_action"], row["action"], row["value"], file=moves)
            positions += 1
            swaps += row["played_action"] == 121
    assert games == expected["games"] and positions == expected["positions"]
    return {"games": games, "positions": positions, "swapped_games": swaps}


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
manifest = json.loads((args.dataset/"manifest.json").read_text())
for label in ("train", "validation"):
    split = manifest["splits"][label]
    print(label, extract(args.dataset/split["file"], args.output/f"{label}.moves", split), flush=True)
