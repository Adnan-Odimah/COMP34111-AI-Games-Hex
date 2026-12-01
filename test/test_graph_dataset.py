"""Check graph connectivity and whole-game splits for offline training."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.graph_dataset import convert_logs
from training.graph_input import CELLS, SIZE, SWAP_ACTION, build_graph
from training.mohex_log import FORCED_OPENING_MARKER, OPENING_POLICY_PREFIX


def _swap_win_log(red_col: int, elapsed: int = 10) -> str:
    """Create a legal course log where player 2 swaps and connects as Red."""
    lines = [f"1,P1,RED(x=0, y={red_col}),{elapsed}", f"2,P2,REDSWAP(),{elapsed}"]
    for row in range(1, SIZE):
        lines.append(f"{len(lines) + 1},P1,BLUE(x={row - 1}, y=8),{elapsed}")
        lines.append(f"{len(lines) + 1},P2,RED(x={row}, y={red_col}),{elapsed}")
    return "\n".join([*lines, f"P2,{elapsed}", f"P1,{elapsed}", "winner,P2,WIN"])


class TestGraphDataset(unittest.TestCase):
    """Exercise the position encoder and dataset conversion end to end."""

    def test_red_joins_and_blue_cuts(self):
        """Only the Red stone creates an edge between its distant neighbours."""
        cells = [0] * CELLS
        cell = SIZE + 1
        left, right = 1, 2 * SIZE + 1
        for colour in (1, -1):
            with self.subTest(colour=colour):
                cells[cell] = colour
                graph = build_graph([*cells, -1, 0])
                edge = (graph.node_actions.index(left), graph.node_actions.index(right))
                self.assertEqual(edge in graph.edges, colour == 1)
                self.assertNotIn(cell, graph.node_actions)
                self.assertFalse(graph.legal_mask[cell])
                self.assertEqual(graph.node_features[-2:], [[1, 0, -1, 0], [0, 1, -1, 0]])

    def test_forced_placements_are_replayed_without_policy_labels(self):
        """Keep the teacher's swap and see the forced stones in later graphs."""
        with TemporaryDirectory() as root:
            logs = Path(root) / "logs"
            logs.mkdir()
            log = FORCED_OPENING_MARKER + "\n" + _swap_win_log(0)
            (logs / "game.log").write_text(log, encoding="utf-8")
            output = Path(root) / "examples"
            convert_logs(logs, output, train_games=1, validation_games=0)
            with gzip.open(output / "train.jsonl.gz", "rt", encoding="utf-8") as examples:
                rows = [json.loads(line) for line in examples]
            self.assertEqual([row["turn"] for row in rows], [2, *range(4, 2 * SIZE + 1)])
            self.assertEqual(rows[0]["action"], SWAP_ACTION)
            self.assertFalse(rows[1]["legal_mask"][8])

    def test_random_opening_keeps_expert_policy_for_each_turn(self):
        """Replay actual moves and label the three opening states with teacher moves."""
        with TemporaryDirectory() as root:
            logs = Path(root) / "logs"
            logs.mkdir()
            log = OPENING_POLICY_PREFIX + "1,4,9\n" + _swap_win_log(0)
            (logs / "game.log").write_text(log, encoding="utf-8")
            output = Path(root) / "examples"
            convert_logs(logs, output, train_games=1, validation_games=0)
            with gzip.open(output / "train.jsonl.gz", "rt", encoding="utf-8") as examples:
                rows = [json.loads(line) for line in examples]
            self.assertEqual([row["action"] for row in rows[:3]], [1, 4, 9])
            self.assertEqual([row["played_action"] for row in rows[:3]], [0, SWAP_ACTION, 8])
            self.assertEqual(rows[3]["action"], rows[3]["played_action"])
            self.assertFalse(rows[3]["legal_mask"][8])

    def test_split_keeps_each_unique_game_together(self):
        """Reject an undersized corpus and preserve swap targets and outcomes."""
        with TemporaryDirectory() as root:
            root = Path(root)
            logs = root / "logs"
            logs.mkdir()
            (logs / "one.log").write_text(_swap_win_log(0), encoding="utf-8")
            (logs / "duplicate.log").write_text(_swap_win_log(0, 20), encoding="utf-8")
            (logs / "two.log").write_text(_swap_win_log(1), encoding="utf-8")
            output = root / "examples"
            with self.assertRaisesRegex(ValueError, "found 2 .*1 duplicates"):
                convert_logs(logs, output, train_games=2, validation_games=1)
            self.assertFalse(output.exists())
            manifest = convert_logs(logs, output, train_games=1, validation_games=1)

            game_ids = []
            for split in ("train", "validation"):
                metadata = manifest["splits"][split]
                self.assertEqual(metadata["games"], 1)
                with gzip.open(output / metadata["file"], "rt", encoding="utf-8") as examples:
                    rows = [json.loads(line) for line in examples]
                self.assertEqual(len(rows), 2 * SIZE)
                self.assertEqual(len(rows), metadata["positions"])
                split_ids = {row["game_id"] for row in rows}
                self.assertEqual(len(split_ids), 1)
                game_ids.extend(split_ids)
                self.assertEqual([row["value"] for row in rows[:4]], [-1, 1, -1, 1])
                self.assertEqual(rows[1]["action"], SWAP_ACTION)
                for row in rows:
                    self.assertTrue(row["legal_mask"][row["action"]])
                    self.assertEqual(row["legal_mask"][SWAP_ACTION], row["turn"] == 2)
                self.assertEqual(rows[1]["node_actions"], rows[2]["node_actions"])
            self.assertEqual(len(set(game_ids)), 2)
