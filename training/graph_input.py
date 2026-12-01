"""Encode replay positions and build their Shannon switching graphs.

Red joins neighbours and Blue removes nodes. The graph retains empty cells
and the two Red goal edges. Policy actions keep their original board indices.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from src.Move import Move
from src.Tile import Tile

from .replay import ReplayPosition


SIZE = 11
CELLS = SIZE * SIZE
CELL_VALUES = {"0": 0, "R": 1, "B": -1}
SWAP_ACTION = CELLS
TOP = CELLS
BOTTOM = CELLS + 1


@dataclass(frozen=True)
class GraphInput:
    """Store compact graph indices alongside fixed board action indices.

    Each node has features [is_top, is_bottom, side_to_move, can_swap].
    Side to move is +1 for Red and -1 for Blue. Edges are undirected and
    listed once. The two goal nodes map to None in node_actions.
    """

    node_features: list[list[int]]
    edges: list[tuple[int, int]]
    node_actions: list[int | None]
    legal_mask: list[bool]


def _board_neighbours() -> list[set[int]]:
    """Build the empty board graph using the course engine's six neighbours."""
    adjacency = [set() for _ in range(CELLS + 2)]
    offsets = tuple(zip(Tile.I_DISPLACEMENTS, Tile.J_DISPLACEMENTS, strict=True))
    for cell in range(CELLS):
        row, col = divmod(cell, SIZE)
        for dr, dc in offsets:
            r, c = row + dr, col + dc
            if 0 <= r < SIZE and 0 <= c < SIZE:
                adjacency[cell].add(r * SIZE + c)

    for col in range(SIZE):
        for goal, cell in ((TOP, col), (BOTTOM, (SIZE - 1) * SIZE + col)):
            adjacency[goal].add(cell)
            adjacency[cell].add(goal)

    return adjacency


_EMPTY_BOARD_NEIGHBOURS = _board_neighbours()


def _remove_node(adjacency: list[set[int]], cell: int) -> set[int]:
    """Delete a node's incident edges and return its former neighbours."""
    neighbours = adjacency[cell]
    for neighbour in neighbours:
        adjacency[neighbour].remove(cell)
    adjacency[cell] = set()
    return neighbours


def action_index(move: Move) -> int:
    """Map a course move to a row-major cell index or the swap slot."""
    return SWAP_ACTION if move.is_swap() else move.x * SIZE + move.y


def encode_position(position: ReplayPosition) -> tuple[list[int], int, int]:
    """Return ``(features, action, outcome)`` for one replay position.

    The first 121 features encode empty, Red, and Blue cells as 0, 1, and -1.
    The last two encode the colour to move and whether a swap is available.
    The action is the chosen cell index, or 121 for a swap. The outcome is
    +1 if the player to move eventually won and -1 if they lost.

    Raises ValueError if the board has dimensions other than 11 by 11.
    """
    rows = position.board.split(",")
    if len(rows) != SIZE or any(len(row) != SIZE for row in rows):
        raise ValueError("GraphAra expects an 11x11 board")

    # Store cells in row order, then append the side to move and swap availability.
    features = [CELL_VALUES[cell] for row in rows for cell in row]
    features.append(CELL_VALUES[position.colour.to_protocol_char()])
    features.append(int(position.turn == 2))

    return features, action_index(position.move), position.value


def build_graph(features: Sequence[int]) -> GraphInput:
    """Convert the 123 features from encode_position into one graph.

    Zero-based edge endpoints index node_features. node_actions maps each
    empty-cell node back to its policy slot. Slot 121 of legal_mask is swap.
    """
    if len(features) != CELLS + 2:
        raise ValueError("Expected 121 cell values, a side to move, and a swap flag")

    cells = features[:CELLS]
    side_to_move, can_swap = features[-2:]
    if any(cell not in (-1, 0, 1) for cell in cells):
        raise ValueError("Cell values must be -1, 0, or 1")
    if side_to_move not in (-1, 1) or can_swap not in (0, 1):
        raise ValueError("Invalid side to move or swap flag")

    adjacency = [neighbours.copy() for neighbours in _EMPTY_BOARD_NEIGHBOURS]

    # Blue cuts nodes. Removing them first keeps them out of Red's joins.
    for cell, colour in enumerate(cells):
        if colour == CELL_VALUES["B"]:
            _remove_node(adjacency, cell)

    # Short a Red stone by joining every pair of its remaining neighbours.
    # Repeating this across a Red chain preserves its long-range connections.
    for cell, colour in enumerate(cells):
        if colour == CELL_VALUES["R"]:
            for left, right in combinations(_remove_node(adjacency, cell), 2):
                adjacency[left].add(right)
                adjacency[right].add(left)

    empty_cells = [cell for cell, colour in enumerate(cells) if colour == 0]
    nodes = [*empty_cells, TOP, BOTTOM]
    indices = {cell: index for index, cell in enumerate(nodes)}
    edges = [
        (source, indices[target])
        for source, cell in enumerate(nodes)
        for target in sorted(adjacency[cell])
        if target > cell
    ]
    node_features = [
        [int(cell == TOP), int(cell == BOTTOM), side_to_move, can_swap]
        for cell in nodes
    ]
    return GraphInput(
        node_features=node_features,
        edges=edges,
        node_actions=[*empty_cells, None, None],
        legal_mask=[colour == 0 for colour in cells] + [bool(can_swap)],
    )
