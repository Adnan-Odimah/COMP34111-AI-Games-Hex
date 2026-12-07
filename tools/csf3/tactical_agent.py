"""Random baseline with immediate wins and blocks."""

from agents.DefaultAgents.NaiveAgent import NaiveAgent
from src.Move import Move

from .checkpoint_agent import STONE
from .playhex_corpus import SIZE, has_path


class TacticalAgent(NaiveAgent):
    def make_move(self, turn, board, opp_move):
        cells = [STONE[tile.colour] for row in board.tiles for tile in row]
        colour = STONE[self.colour]
        for side in (colour, -colour):
            for action, cell in enumerate(cells):
                if cell == 0:
                    cells[action] = side
                    wins = has_path(cells, side)
                    cells[action] = 0
                    if wins:
                        return Move(*divmod(action, SIZE))
        return super().make_move(turn, board, opp_move)
