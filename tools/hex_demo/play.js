"use strict";

const SIZE = 11;
const SWAP = SIZE * SIZE;
const STEPS = [[0, -1], [0, 1], [-1, 0], [-1, 1], [1, 0], [1, -1]];
const sides = {
  1: [Array.from({length: SIZE}, (_, i) => i), Array.from({length: SIZE}, (_, i) => SWAP - SIZE + i)],
  "-1": [Array.from({length: SIZE}, (_, i) => i * SIZE), Array.from({length: SIZE}, (_, i) => i * SIZE + SIZE - 1)],
};
const adjacent = Array.from({length: SWAP}, (_, cell) => {
  const row = Math.floor(cell / SIZE), col = cell % SIZE;
  return STEPS.map(([dr, dc]) => [row + dr, col + dc])
    .filter(([r, c]) => r >= 0 && r < SIZE && c >= 0 && c < SIZE)
    .map(([r, c]) => r * SIZE + c);
});

function path(board, colour) {
  const parent = new Int16Array(SWAP).fill(-2);
  const [start, end] = sides[colour];
  const queue = start.filter(cell => board[cell] === colour);
  for (const cell of queue) parent[cell] = -1;
  for (let i = 0; i < queue.length; i++) {
    const cell = queue[i];
    if (end.includes(cell)) {
      const chain = [];
      for (let next = cell; next !== -1; next = parent[next]) chain.push(next);
      return chain;
    }
    for (const next of adjacent[cell]) {
      if (board[next] === colour && parent[next] === -2) {
        parent[next] = cell;
        queue.push(next);
      }
    }
  }
  return [];
}

function moveCosts(board) {
  const costs = new Int16Array(SWAP);
  for (const colour of [1, -1]) {
    const neighbours = adjacent.map(list => [...list]);
    sides[colour].forEach((cells, i) => {
      neighbours.push(cells);
      for (const cell of cells) neighbours[cell].push(SWAP + i);
    });
    const graph = neighbours.map((list, cell) => new Set(
      (cell >= SWAP || board[cell] === 0) ? list.filter(next => next >= SWAP || board[next] === 0) : []
    ));
    const seen = new Uint8Array(SWAP);
    for (let cell = 0; cell < SWAP; cell++) {
      if (seen[cell] || board[cell] !== colour) continue;
      const group = [cell], boundary = new Set();
      seen[cell] = 1;
      for (const stone of group) {
        for (const next of neighbours[stone]) {
          if (next >= SWAP || board[next] === 0) boundary.add(next);
          else if (board[next] === colour && !seen[next]) {
            seen[next] = 1;
            group.push(next);
          }
        }
      }
      for (const a of boundary) for (const b of boundary) if (a !== b) graph[a].add(b);
    }
    for (const goal of [SWAP, SWAP + 1]) {
      const missing = SWAP + 2;
      const distance = new Int16Array(missing).fill(missing);
      const hits = new Uint8Array(missing), queue = [...graph[goal]];
      distance[goal] = 0;
      for (const cell of queue) distance[cell] = 1;
      for (const cell of queue) {
        for (const next of graph[cell]) {
          if (distance[next] === missing && ++hits[next] === 2) {
            distance[next] = distance[cell] + 1;
            queue.push(next);
          }
        }
      }
      for (let i = 0; i < SWAP; i++) costs[i] += distance[i];
    }
  }
  return costs;
}

const bytes = Uint8Array.from(atob(document.getElementById("weights").textContent.trim()), character => character.charCodeAt(0));
const weights = new Float32Array(bytes.buffer);
let layerOffset = 0;
function dense(inputs, outputs, activation = x => x) {
  const matrix = layerOffset;
  const bias = matrix + inputs * outputs;
  layerOffset = bias + outputs;
  return vector => {
    const result = new Float32Array(outputs);
    for (let row = 0; row < outputs; row++) {
      let total = weights[bias + row];
      const start = matrix + row * inputs;
      for (let col = 0; col < inputs; col++) total += vector[col] * weights[start + col];
      result[row] = activation(total);
    }
    return result;
  };
}
const hidden1 = dense(SWAP + 2, 256, x => Math.max(x, 0));
const hidden2 = dense(256, 256, x => Math.max(x, 0));
const policy = dense(256, SWAP + 1);
const value = dense(256, 1, Math.tanh);

function expand(node) {
  const features = hidden2(hidden1([...node.board, node.colour, Number(node.turn === 2)]));
  const logits = policy(features);
  node.edges = [];
  for (let action = 0; action <= SWAP; action++) {
    if (action === SWAP ? node.turn === 2 : node.board[action] === 0) {
      node.edges.push({action, prior: logits[action], child: null});
    }
  }
  const maximum = Math.max(...node.edges.map(edge => edge.prior));
  let total = 0;
  for (const edge of node.edges) total += edge.prior = Math.exp(edge.prior - maximum);
  for (const edge of node.edges) edge.prior /= total;
  return value(features)[0];
}

function position(board, colour, turn, chain = []) {
  return {board, colour, turn, chain, edges: null, visits: 0, sum: 0};
}

function play(node, action) {
  if (action === SWAP) return position(node.board, node.colour, node.turn + 1);
  const board = node.board.slice();
  board[action] = node.colour;
  return position(board, -node.colour, node.turn + 1, path(board, node.colour));
}

function winningMoves(board, colour) {
  if (board.filter(stone => stone === colour).length < SIZE - 1) return [];
  const trial = board.slice(), wins = [];
  for (let cell = 0; cell < SWAP; cell++) {
    if (board[cell]) continue;
    trial[cell] = colour;
    if (path(trial, colour).length) wins.push(cell);
    trial[cell] = 0;
  }
  return wins;
}

function choose(root, simulations = 64) {
  const wins = winningMoves(root.board, root.colour);
  if (wins.length) return wins[0];
  const threats = winningMoves(root.board, -root.colour);
  if (threats.length === 1) return threats[0];

  expand(root);
  const costs = moveCosts(root.board);
  const placements = root.edges.filter(edge => edge.action !== SWAP);
  const best = Math.min(...placements.map(edge => costs[edge.action]));
  let original = 0, weighted = 0;
  for (const edge of placements) {
    original += edge.prior;
    edge.prior *= Math.exp(-0.25 * Math.min(4, costs[edge.action] - best));
    weighted += edge.prior;
  }
  if (weighted) for (const edge of placements) edge.prior *= original / weighted;

  for (let simulation = 0; simulation < simulations; simulation++) {
    let node = root;
    const branch = [node];
    while (node.edges) {
      const scale = 1.5 * Math.sqrt(Math.max(1, node.visits));
      let bestEdge, bestScore = -Infinity;
      for (const edge of node.edges) {
        const child = edge.child;
        const score = child ? -child.sum / child.visits + scale * edge.prior / (1 + child.visits)
          : scale * edge.prior;
        if (score > bestScore) {
          bestScore = score;
          bestEdge = edge;
        }
      }
      bestEdge.child ??= play(node, bestEdge.action);
      node = bestEdge.child;
      branch.push(node);
    }
    let score = node.chain.length ? -1 : expand(node);
    for (let i = branch.length - 1; i >= 0; i--) {
      branch[i].visits++;
      branch[i].sum += score;
      score = -score;
    }
  }
  return root.edges.reduce((leader, edge) => (edge.child?.visits ?? 0) > (leader.child?.visits ?? 0)
    ? edge : leader).action;
}

const boardElement = document.getElementById("board");
const seat = document.getElementById("seat");
const swap = document.getElementById("swap");
const statusElement = document.getElementById("status");
const detail = document.getElementById("detail");
let game, human, lastMove, version = 0;
const label = colour => colour === 1 ? "Red" : "Blue";
const coordinate = cell => String.fromCharCode(65 + cell % SIZE) + (Math.floor(cell / SIZE) + 1);
const isHumanTurn = () => (game.turn - 1) % 2 === human;

const cells = adjacent.map((_, cell) => {
  const row = Math.floor(cell / SIZE), col = cell % SIZE;
  const button = document.createElement("button");
  button.className = "cell";
  button.style.left = (100 * (col + row / 2) / 16) + "%";
  button.style.top = (100 * row * Math.sqrt(3) / 2 / 9.815) + "%";
  button.innerHTML = "<span></span>";
  button.addEventListener("click", () => takeTurn(cell));
  boardElement.append(button);
  return button;
});

function render() {
  const finished = game.chain.length > 0, humansMove = isHumanTurn();
  const humanColour = humansMove ? game.colour : -game.colour;
  statusElement.textContent = finished ? (humansMove ? "Agent wins" : "You win")
    : humansMove ? "Your turn" : "Agent is thinking…";
  detail.textContent = "You are " + label(humanColour) + (lastMove ? " · " + lastMove : "");
  const canPlay = humansMove && !finished;
  swap.disabled = !canPlay || game.turn !== 2;
  cells.forEach((button, cell) => {
    const stone = game.board[cell];
    button.dataset.stone = stone;
    button.classList.toggle("win", game.chain.includes(cell));
    button.firstChild.textContent = stone === 1 ? "R" : stone === -1 ? "B" : "";
    button.setAttribute("aria-label", coordinate(cell) + (stone ? " " + label(stone) : " empty"));
    button.disabled = !canPlay || stone !== 0;
  });
}

function queueAgentMove() {
  if (!game.chain.length && !isHumanTurn()) {
    const current = version;
    setTimeout(async () => {
      if (version !== current) return;
      try {
        const action = weights.length ? choose(game) : await requestAgentMove();
        if (version === current) takeTurn(action);
      } catch (error) {
        if (version !== current) return;
        statusElement.textContent = "The agent couldn’t move";
        detail.textContent = error.message + " Start a new game to retry.";
      }
    }, 60);
  }
}

async function requestAgentMove() {
  const response = await fetch("/move", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({board: Array.from(game.board), colour: game.colour, turn: game.turn}),
  });
  const {action, error} = await response.json();
  if (!response.ok) throw new Error(error);
  if (!Number.isInteger(action) || action < 0 || action > SWAP ||
      (action === SWAP ? game.turn !== 2 : game.board[action] !== 0)) {
    throw new Error("The agent returned an illegal move.");
  }
  return action;
}

function takeTurn(action) {
  lastMove = (isHumanTurn() ? "You" : "Agent") + (action === SWAP ? " swapped sides" : " played " + coordinate(action));
  game = play(game, action);
  render();
  queueAgentMove();
}

function reset() {
  version++;
  human = Number(seat.value);
  game = position(new Int8Array(SWAP), 1, 1);
  lastMove = "";
  render();
  queueAgentMove();
}
document.getElementById("reset").addEventListener("click", reset);
seat.addEventListener("change", reset);
swap.addEventListener("click", () => takeTurn(SWAP));
reset();
