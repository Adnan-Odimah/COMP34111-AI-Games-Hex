"""Search and game generation for the experimental Hex self-play loop."""

import math
from time import perf_counter

import numpy as np
import torch

from .playhex_corpus import CELLS, SIZE, has_path
from .train_supervised import make_model
from .two_distance import move_costs


class Position:
    def __init__(self, board=None, colour=1, turn=1):
        self.board = [0] * CELLS if board is None else board
        self.colour = colour
        self.turn = turn

    def features(self):
        return self.board + [self.colour, int(self.turn == 2)]

    def play(self, action):
        if action == CELLS:
            if self.turn != 2:
                raise ValueError("Illegal swap")
            # The seats exchange colours. The next seat still plays Blue.
            return Position(self.board, self.colour, self.turn + 1), False
        if self.board[action]:
            raise ValueError("Occupied cell")
        board = self.board.copy()
        board[action] = self.colour
        return Position(board, -self.colour, self.turn + 1), has_path(board, self.colour)


class Node:
    def __init__(self, position, terminal=False):
        self.position = position
        self.terminal = terminal
        self.children = {}
        self.visits = 0
        self.value_sum = 0.0

    def expand(self, model):
        probabilities, value = yield model, self.position.features()
        actions = [action for action, cell in enumerate(self.position.board) if cell == 0]
        if self.position.turn == 2:
            actions.append(CELLS)
        self.children = {action: [float(probabilities[action]), None] for action in actions}
        return value

    def select(self):
        scale = 1.5 * math.sqrt(max(1, self.visits))

        def score(edge):
            prior, child = edge
            if child is None:
                return scale * prior
            return -child.value_sum / child.visits + scale * prior / (1 + child.visits)

        action, edge = max(self.children.items(), key=lambda item: score(item[1]))
        if edge[1] is None:
            edge[1] = Node(*self.position.play(action))
        return edge[1]


def winning_moves(board, colour):
    # A connecting path spans all eleven rows or columns.
    if board.count(colour) < SIZE - 1:
        return []
    trial = board.copy()
    wins = []
    for action, cell in enumerate(board):
        if cell == 0:
            trial[action] = colour
            if has_path(trial, colour):
                wins.append(action)
            trial[action] = 0
    return wins


def _search(model, position, simulations, rng, explore, bias=0.0, move_seconds=None):
    deadline = perf_counter() + move_seconds if move_seconds is not None else None
    forced = winning_moves(position.board, position.colour)
    if not forced:
        threats = winning_moves(position.board, -position.colour)
        if len(threats) == 1:
            forced = threats
    if forced:
        policy = np.zeros(CELLS + 1, dtype=np.float32)
        policy[forced] = 1.0 / len(forced)
        return policy
    root = Node(position)
    yield from root.expand(model)
    if bias:
        costs = move_costs(position.board)
        legal = [action for action in root.children if action != CELLS]
        best = min(costs[action] for action in legal)
        original_mass = sum(root.children[action][0] for action in legal)
        for action in legal:
            root.children[action][0] *= math.exp(-bias * min(4, costs[action] - best))
        weighted_mass = sum(root.children[action][0] for action in legal)
        if weighted_mass:
            for action in legal:
                root.children[action][0] *= original_mass / weighted_mass
    if explore:
        for edge, noise in zip(root.children.values(), rng.dirichlet([0.15] * len(root.children))):
            edge[0] = 0.75 * edge[0] + 0.25 * noise
    for step in range(simulations):
        if step and deadline is not None and perf_counter() >= deadline:
            break
        path = [root]
        while path[-1].children:
            path.append(path[-1].select())
        leaf = path[-1]
        value = -1.0 if leaf.terminal else (yield from leaf.expand(model))
        for node in reversed(path):
            node.visits += 1
            node.value_sum += value
            value = -value
    visits = np.zeros(CELLS + 1, dtype=np.float32)
    for action, (_, child) in root.children.items():
        if child is not None:
            visits[action] = child.visits
    return visits / root.visits


def _play(models, simulations, seed, first=0, explore=True, opening=None,
          candidate_bias=0.0, move_seconds=None, reference_bias=0.0):
    rng = np.random.default_rng(seed)
    position = Position()
    if opening is not None:
        position, _ = position.play(opening)
    positions, policies = [], []
    while True:
        seat = (position.turn - 1) % 2
        player = seat ^ first
        bias = candidate_bias if player else reference_bias
        policy = yield from _search(models[player], position, simulations, rng, explore,
                                    bias, move_seconds)
        action = int(rng.choice(CELLS + 1, p=policy.astype(np.float64) / policy.sum(dtype=np.float64))
                     if explore and position.turn <= 12 else policy.argmax())
        if explore:
            positions.append(position.features())
            policies.append(policy)
        position, won = position.play(action)
        if won:
            break
    if not explore:
        return seat ^ first
    turns = np.arange(len(positions)) + (opening is not None)
    outcomes = np.where(turns % 2 == seat, 1, -1).astype(np.int8)
    return np.asarray(positions, dtype=np.int8), np.stack(policies), outcomes


_models = ()
_device = "cpu"


@torch.inference_mode()
def _run_single(game):
    reply = None
    while True:
        try:
            model, features = game.send(reply)
        except StopIteration as finished:
            return finished.value
        logits, value = model(torch.tensor([features], dtype=torch.float32))
        reply = logits[0].softmax(0).numpy(), value.item()


def search(model, position, simulations, rng, explore):
    return _run_single(_search(model, position, simulations, rng, explore))


def play(models, simulations, seed, first=0, explore=True, opening=None,
         candidate_bias=0.0, move_seconds=None, reference_bias=0.0):
    return _run_single(_play(models, simulations, seed, first, explore, opening,
                             candidate_bias, move_seconds, reference_bias))


@torch.inference_mode()
def generate_group(tasks):
    # Each game waits for its own leaf value. Independent games share a forward pass.
    games = [_play(_models, *task) for task in tasks]
    results = [None] * len(games)
    replies = dict.fromkeys(range(len(games)))
    while replies:
        requests = {}
        for index, reply in replies.items():
            try:
                model, features = games[index].send(reply)
                requests.setdefault(model, []).append((index, features))
            except StopIteration as finished:
                results[index] = finished.value
        replies = {}
        for model, batch in requests.items():
            indices, features = zip(*batch)
            states = torch.tensor(features, dtype=torch.float32, device=_device)
            logits, values = model(states)
            predictions = torch.cat((logits.softmax(1), values[:, None]), dim=1).cpu().numpy()
            for index, row in zip(indices, predictions):
                replies[index] = row[:-1], float(row[-1])
    return results


def worker_init(paths, device="cpu"):
    global _models, _device
    _device = device
    torch.set_num_threads(1)
    if device.startswith("cuda:"):
        torch.cuda.set_device(torch.device(device))
        print(f"Self-play worker ready on {device}", flush=True)
    models = []
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["board_size"] != SIZE:
            raise ValueError("Checkpoint is not for 11×11 Hex")
        model = make_model(state.get("architecture", "mlp"))
        model.load_state_dict(state["model"])
        models.append(model.to(device).eval())
    _models = tuple(models) if len(models) == 2 else (models[0], models[0])


def generate(task):
    return play(_models, *task)
