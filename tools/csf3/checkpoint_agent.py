"""Play a supervised checkpoint in experimental matches."""

import os

import torch

from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Move import Move

from .train_supervised import CELLS, SIZE, make_model


STONE = {None: 0, Colour.RED: 1, Colour.BLUE: -1}


class CheckpointAgent(AgentBase):
    def __init__(self, colour):
        super().__init__(colour)
        torch.set_num_threads(1)
        state = torch.load(os.environ["HEX_CHECKPOINT"], map_location="cpu", weights_only=True)
        if state["board_size"] != SIZE:
            raise ValueError(f"Expected an {SIZE}×{SIZE} checkpoint")
        self.model = make_model(state.get("architecture", "mlp"))
        self.model.load_state_dict(state["model"])
        self.model.eval()

    @torch.inference_mode()
    def make_move(self, turn, board, opp_move):
        position = [STONE[tile.colour] for row in board.tiles for tile in row]
        position.extend((STONE[self.colour], int(turn == 2)))
        policy, _ = self.model(torch.tensor([position], dtype=torch.float32))
        action = policy.argmax(dim=1).item()
        return Move() if action == CELLS else Move(*divmod(action, SIZE))
