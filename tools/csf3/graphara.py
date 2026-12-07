"""GraphSAGE policy and value network for 11×11 Hex switching graphs.

The graph starts with one slot per board cell and two terminal nodes for Red's
top and bottom borders. Red stones join the connections through their cells,
and Blue stones block them. The network uses the resulting graph to score
actions and estimate the outcome from the side to move.

Board cells use row-major indices. The policy output has a final slot for
swap, and the graph has its own indices for the two terminal nodes.
"""

import numpy as np
import torch
from torch import nn

if __package__:
    from .playhex_corpus import CELLS, NEIGHBOURS, SIZE
else:
    from playhex_corpus import CELLS, NEIGHBOURS, SIZE


NODES = CELLS + 2
# Precompute the empty-board neighbour and border edges once for all positions.
INITIAL_EDGES = np.zeros((NODES, NODES), dtype=bool)
for row in range(SIZE):
    for col in range(SIZE):
        cell = row * SIZE + col
        for dr, dc in NEIGHBOURS:
            if 0 <= row + dr < SIZE and 0 <= col + dc < SIZE:
                INITIAL_EDGES[cell, (row + dr) * SIZE + col + dc] = True
        if row in (0, SIZE - 1):
            terminal = CELLS + int(row != 0)
            INITIAL_EDGES[cell, terminal] = INITIAL_EDGES[terminal, cell] = True


def switching_graph(board):
    """Build the graph for one flat 121-cell board.

    Cells contain 0 for empty, 1 for Red, and -1 for Blue. Return a boolean
    adjacency matrix and a boolean mask of active nodes. Empty cells and both
    terminals are active. Occupied cells keep their indices and have no edges
    after their effect on the graph has been applied.
    """
    # Keep node indices fixed so a policy score still maps to its original cell.
    active = np.ones(NODES, dtype=bool)
    active[:CELLS] = board == 0
    edges = INITIAL_EDGES.copy()
    # A Blue stone blocks connections through that cell.
    cut = np.flatnonzero(board == -1)
    edges[:, cut] = edges[cut, :] = False
    for stone in np.flatnonzero(board == 1):
        # A Red stone joins its neighbours, so connect them before removing it.
        neighbours = np.flatnonzero(edges[stone])
        edges[np.ix_(neighbours, neighbours)] = True
        edges[:, stone] = edges[stone, :] = False
        edges[neighbours, neighbours] = False
    return edges, active


class SageConv(nn.Module):
    """Combine a node's features with the mean features of its neighbours."""

    def __init__(self, inputs, outputs):
        """Create separate projections of the given input and output widths."""
        super().__init__()
        self.root = nn.Linear(inputs, outputs)
        self.neighbours = nn.Linear(inputs, outputs, bias=False)

    def forward(self, nodes, adjacency):
        """Apply both projections to a batch using row-normalised adjacency.

        ``nodes`` has shape ``(batch, nodes, inputs)``. Multiplying the
        adjacency matrix by the node features computes the neighbour mean
        for each node. The result has shape ``(batch, nodes, outputs)``.
        """
        return self.root(nodes) + self.neighbours(adjacency.bmm(nodes))


class GraphAra(nn.Module):
    """Predict a move policy and a value from the current Hex position."""

    def __init__(self):
        """Build the shared encoder, colour-specific heads, and swap head.

        Fifteen GraphSAGE layers build node embeddings. Each colour has its
        own placement and value heads. A single swap head scores the pooled
        graph when the swap action is available.
        """
        super().__init__()
        width = 110
        self.body = nn.ModuleList([SageConv(2, width)] +
                                  [SageConv(width, width) for _ in range(14)])
        self.policy = nn.ModuleList(nn.ModuleList((SageConv(width, width), SageConv(width, 1)))
                                    for _ in range(2))
        self.value = nn.ModuleList(nn.Sequential(nn.Linear(4 * width, width), nn.ReLU(),
                                                nn.Linear(width, 1), nn.Tanh())
                                   for _ in range(2))
        self.swap = nn.Linear(4 * width, 1)

    def forward(self, positions):
        """Score a batch of positions with shape ``(batch, 123)``.

        Each row contains 121 cells, the colour to move, and a flag for swap
        availability. Return placement and swap logits of shape
        ``(batch, 122)`` and one value in [-1, 1] per position. Illegal
        actions have logit ``-inf``. Each value is for the side to move.
        """
        boards = positions[:, :CELLS].detach().cpu().numpy()
        adjacency = np.empty((len(boards), NODES, NODES), dtype=bool)
        active = np.empty((len(boards), NODES, 1), dtype=bool)
        for i, board in enumerate(boards):
            adjacency[i], active[i, :, 0] = switching_graph(board)
        adjacency = torch.from_numpy(adjacency).to(positions.device, dtype=positions.dtype)
        # Row normalisation gives each node the mean of its neighbours' features.
        adjacency = adjacency / adjacency.sum(dim=2, keepdim=True).clamp_min(1)
        active = torch.from_numpy(active).to(positions.device)

        # Distinguish the two terminals while sharing weights across board cells.
        nodes = positions.new_zeros(len(positions), NODES, 2)
        nodes[:, CELLS, 0] = nodes[:, CELLS + 1, 1] = 1
        for layer in self.body:
            nodes = layer(nodes, adjacency).relu()
        # Pool active nodes into one graph representation for value and swap.
        total = nodes.masked_fill(~active, 0).sum(dim=1)
        pooled = torch.cat((total / active.sum(dim=1),
                            nodes.masked_fill(~active, -torch.inf).amax(dim=1),
                            nodes.masked_fill(~active, torch.inf).amin(dim=1),
                            total), dim=1)
        short_to_move = positions[:, CELLS:CELLS + 1] == 1
        red, blue = (last(first(nodes, adjacency).relu(), adjacency).squeeze(2)
                     for first, last in self.policy)
        logits = torch.where(short_to_move, red, blue)[:, :CELLS]
        logits = logits.masked_fill(~active[:, :CELLS, 0], -torch.inf)
        swap = self.swap(pooled).masked_fill(positions[:, -1:] == 0, -torch.inf)
        value = torch.where(short_to_move, self.value[0](pooled), self.value[1](pooled))
        return torch.cat((logits, swap), dim=1), value.squeeze(1)
