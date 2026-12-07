"""Play one CPU game using the original GraphSAGE and RGSC Hex weights."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import torch
from torch import nn

from .playhex_corpus import CELLS, SIZE, has_path


class SageLayer(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.lin_l = nn.Linear(inputs, outputs)
        self.lin_r = nn.Linear(inputs, outputs, bias=False)

    def forward(self, x, mean_adjacency):
        return self.lin_l(mean_adjacency @ x) + self.lin_r(x)


class GraphNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.mean_scale = nn.Parameter(torch.ones(width))

    def forward(self, x):
        centred = x - x.mean(0) * self.mean_scale
        return self.weight * centred / (centred.square().mean(0) + 1e-5).sqrt() + self.bias


class GraphSageHex(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [3, *([32] * 12), 1]
        self.convs = nn.ModuleList(SageLayer(a, b) for a, b in zip(widths, widths[1:]))
        self.norms = nn.ModuleList(GraphNorm(32) for _ in range(12))

    def forward(self, features, mean_adjacency):
        x = features
        for conv, norm in zip(self.convs[:-1], self.norms):
            x = norm(conv(x, mean_adjacency)).relu()
        return self.convs[-1](x, mean_adjacency).squeeze(-1)


def graphsage_inputs(board):
    neighbours = [set() for _ in range(CELLS + 2)]

    def connect(left, right):
        neighbours[left].add(right)
        neighbours[right].add(left)

    for cell in range(CELLS):
        row, col = divmod(cell, SIZE)
        node = cell + 2
        if row == 0:
            connect(0, node)
        if row == SIZE - 1:
            connect(1, node)
        # Match the author's graph edges, including their edge-row pruning.
        if col and SIZE <= cell <= CELLS - SIZE:
            connect(node, node - 1)
        if row:
            connect(node, node - SIZE)
            if col < SIZE - 1:
                connect(node, node - SIZE + 1)

    for cell, colour in enumerate(board):
        if not colour:
            continue
        node = cell + 2
        adjacent = neighbours[node].copy()
        if colour == 1:
            for left, right in combinations(sorted(adjacent), 2):
                if not neighbours[left].intersection(neighbours[right], (0, 1)):
                    connect(left, right)
            for terminal in (0, 1):
                if terminal in adjacent:
                    for left, right in combinations(neighbours[terminal], 2):
                        neighbours[left].discard(right)
                        neighbours[right].discard(left)
        for other in adjacent:
            neighbours[other].discard(node)
        neighbours[node].clear()

    legal = [cell for cell, colour in enumerate(board) if colour == 0]
    active = [0, 1, *(cell + 2 for cell in legal)]
    indices = {node: index for index, node in enumerate(active)}
    adjacency = torch.zeros((len(active), len(active)))
    for node in active:
        for other in neighbours[node]:
            adjacency[indices[node], indices[other]] = 1
    degree = adjacency.sum(1, keepdim=True)
    features = torch.zeros((len(active), 3))
    features[:, :1] = degree
    features[0, 1] = features[1, 2] = 1
    return legal, features, adjacency / degree.clamp_min(1)


def graphsage_move(model, board):
    legal, features, mean_adjacency = graphsage_inputs(board)
    scores = model(features, mean_adjacency)[2:]
    if not torch.isfinite(scores).all():
        raise ValueError("GraphSAGE produced a non-finite score")
    return legal[int(scores.argmax())]


def rgsc_move(model, board):
    # RGSC Black is horizontal. Transpose and flip to preserve Hex adjacency.
    stones = torch.tensor(board).reshape(SIZE, SIZE).flip(1).T
    white = stones == -1
    black = stones == 1
    features = torch.stack((white, black, torch.zeros_like(white), torch.ones_like(white)))
    output = model(features.unsqueeze(0).float())
    policy = output["policy_logit"].reshape(SIZE, SIZE).T.flip(1).flatten()
    if not torch.isfinite(policy).all():
        raise ValueError("RGSC produced a non-finite policy")
    return int(policy.masked_fill(torch.tensor(board) != 0, -torch.inf).argmax())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphsage_weights", type=Path)
    parser.add_argument("rgsc_weights", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    graph = GraphSageHex().eval()
    state = torch.load(args.graphsage_weights, map_location="cpu", weights_only=True)
    graph.load_state_dict(state["model_state_dict"])
    rgsc = torch.jit.load(str(args.rgsc_weights), map_location="cpu").eval()
    board = [0] * CELLS
    moves = []
    for turn in range(CELLS):
        maker_turn = turn % 2 == 0
        colour = 1 if maker_turn else -1
        name = "GraphSAGE" if maker_turn else "RGSC"
        action = graphsage_move(graph, board) if maker_turn else rgsc_move(rgsc, board)
        if board[action]:
            raise ValueError(f"{name} played occupied cell {action}")
        board[action] = colour
        row, col = divmod(action, SIZE)
        move = f"{chr(ord('a') + col)}{row + 1}"
        moves.append(move)
        print(f"{turn + 1:3}  {name:9}  {move}", flush=True)
        if has_path(board, colour):
            result = {"board_size": SIZE, "swap": False, "search": False, "red": "GraphSAGE",
                      "blue": "RGSC", "graphsage_checkpoint": args.graphsage_weights.name,
                      "rgsc_checkpoint": args.rgsc_weights.name, "winner": name, "moves": moves}
            with args.result.open("x") as output:
                json.dump(result, output, indent=2)
                output.write("\n")
            print(f"Winner: {name} ({len(moves)} moves)", flush=True)
            return
    raise RuntimeError("Full Hex board without a winner")


if __name__ == "__main__":
    main()
