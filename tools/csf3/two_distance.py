"""Queenbee-style move scores for a root-only Hex search experiment."""

from collections import deque
from itertools import combinations

from .playhex_corpus import CELLS, NEIGHBOURS, SIZE


def neighbours(cell):
    row, col = divmod(cell, SIZE)
    return tuple((row + dr) * SIZE + col + dc for dr, dc in NEIGHBOURS
                 if 0 <= row + dr < SIZE and 0 <= col + dc < SIZE)


ADJACENT = tuple(neighbours(cell) for cell in range(CELLS))
BORDERS = {
    1: (range(SIZE), range(CELLS - SIZE, CELLS)),
    -1: (range(0, CELLS, SIZE), range(SIZE - 1, CELLS, SIZE)),
}
UNREACHABLE = CELLS + 2


def reduced_graph(board, colour):
    # Contract friendly chains while keeping both terminal vertices.
    graph = [set() for _ in range(CELLS + 2)]
    for cell, stone in enumerate(board):
        if stone == 0:
            graph[cell].update(other for other in ADJACENT[cell] if board[other] == 0)

    neighbours_with_borders = [list(adjacent) for adjacent in ADJACENT] + [[], []]
    for border, cells in enumerate(BORDERS[colour], CELLS):
        neighbours_with_borders[border].extend(cells)
        for cell in cells:
            neighbours_with_borders[cell].append(border)

    seen = set()
    for border, cells in enumerate(BORDERS[colour], CELLS):
        for cell in cells:
            if board[cell] == 0:
                graph[border].add(cell)
                graph[cell].add(border)

    for start, stone in enumerate(board):
        if stone != colour or start in seen:
            continue
        boundary = set()
        pending = [start]
        seen.add(start)
        while pending:
            vertex = pending.pop()
            for other in neighbours_with_borders[vertex]:
                if other >= CELLS or board[other] == 0:
                    boundary.add(other)
                elif board[other] == colour and other not in seen:
                    seen.add(other)
                    pending.append(other)
        for first, second in combinations(boundary, 2):
            graph[first].add(second)
            graph[second].add(first)
    return graph


def distances(graph, goal):
    distance = [UNREACHABLE] * len(graph)
    distance[goal] = 0
    for cell in graph[goal]:
        distance[cell] = 1
    pending = deque(sorted(graph[goal]))
    reached_once = set()
    while pending:
        nearest = pending.popleft()
        for cell in graph[nearest]:
            if distance[cell] != UNREACHABLE:
                continue
            if cell in reached_once:
                distance[cell] = distance[nearest] + 1
                pending.append(cell)
            else:
                reached_once.add(cell)
    return distance


def move_costs(board):
    """Lower costs identify cells relevant to either player's connection."""
    fields = []
    for colour in (1, -1):
        graph = reduced_graph(board, colour)
        fields.extend(distances(graph, goal) for goal in (CELLS, CELLS + 1))
    return [sum(field[cell] for field in fields) for cell in range(CELLS)]
