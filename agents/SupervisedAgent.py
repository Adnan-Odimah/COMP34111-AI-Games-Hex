"""Run a trained graph policy in the course engine for local benchmarking."""

import os
from pathlib import Path

import torch

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
from training.graph_input import CELL_VALUES, SIZE, SWAP_ACTION, build_graph
from training.supervised_model import HexGraphNetwork, pack_graphs


class SupervisedAgent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)
        torch.set_num_threads(1)
        default = Path(__file__).resolve().parents[1] / "build" / "supervised.pt"
        checkpoint = torch.load(os.environ.get("HEX_SUPERVISED_CHECKPOINT", default),
                                map_location="cpu", weights_only=True)
        self.model = HexGraphNetwork(checkpoint["width"])
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    @torch.inference_mode()
    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        if board.size != SIZE:
            raise ValueError(f"SupervisedAgent expects a {SIZE}×{SIZE} board")
        cells = board.to_protocol_string().replace(",", "")
        features = [CELL_VALUES[cell] for cell in cells]
        features.extend((CELL_VALUES[self.colour.to_protocol_char()], int(turn == 2)))
        graph = build_graph(features)
        logits, _ = self.model(pack_graphs([vars(graph)]))
        action = logits.argmax().item()
        if action == SWAP_ACTION:
            return Move(-1, -1)
        return Move(*divmod(action, SIZE))
