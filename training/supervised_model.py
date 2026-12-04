"""Policy and value network for the MoHex graph dataset."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .graph_input import BOTTOM, CELLS, SIZE, TOP


@dataclass
class GraphBatch:
    features: Tensor
    adjacency: Tensor
    active: Tensor
    legal: Tensor


def pack_graphs(rows: list[dict]) -> GraphBatch:
    """Place compact graph nodes at stable board indices for batched inference."""
    count = len(rows)
    nodes = CELLS + 2
    features = torch.zeros(count, nodes, 6)
    adjacency = torch.zeros(count, nodes, nodes)
    active = torch.zeros(count, nodes, dtype=torch.bool)
    legal = torch.tensor([row["legal_mask"] for row in rows], dtype=torch.bool)

    for index, row in enumerate(rows):
        node_features = torch.tensor(row["node_features"], dtype=torch.float32)
        actions = row["node_actions"]
        slots = torch.tensor([
            action if action is not None else (TOP if top else BOTTOM)
            for action, (top, _, _, _) in zip(actions, row["node_features"], strict=True)
        ])
        active[index, slots] = True
        features[index, slots, :4] = node_features

        cells = slots[slots < CELLS]
        # Keep absolute position for openings and local patterns near board edges.
        features[index, cells, 4] = cells.div(SIZE, rounding_mode="floor") / (SIZE - 1)
        features[index, cells, 5] = cells.remainder(SIZE) / (SIZE - 1)

        if row["edges"]:
            source, target = slots[torch.tensor(row["edges"])].T
            adjacency[index, source, target] = 1
            adjacency[index, target, source] = 1

    adjacency /= adjacency.sum(dim=-1, keepdim=True).clamp_min_(1)
    return GraphBatch(features, adjacency, active, legal)


class HexGraphNetwork(nn.Module):
    """Three mean-aggregation layers, a masked move policy, and a value head."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.project = nn.Linear(6, width)
        self.layers = nn.ModuleList(nn.Linear(width * 2, width) for _ in range(3))
        self.cell_score = nn.Linear(width, 1)
        self.swap_score = nn.Linear(width * 3, 1)
        self.value = nn.Sequential(nn.Linear(width * 3, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, batch: GraphBatch) -> tuple[Tensor, Tensor]:
        hidden = self.project(batch.features).relu()
        for layer in self.layers:
            neighbours = batch.adjacency @ hidden
            hidden = hidden + layer(torch.cat((hidden, neighbours), dim=-1)).relu()

        pooled = (hidden * batch.active.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / batch.active.sum(dim=1, keepdim=True)
        context = torch.cat((pooled, hidden[:, TOP], hidden[:, BOTTOM]), dim=-1)
        cells = self.cell_score(hidden[:, :CELLS]).squeeze(-1)
        logits = torch.cat((cells, self.swap_score(context)), dim=-1)
        logits = logits.masked_fill(~batch.legal, -torch.inf)
        return logits, self.value(context).squeeze(-1).tanh()
