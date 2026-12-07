"""Serve the existing Hex board with live moves from a GraphAra-SL checkpoint."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import traceback
import webbrowser

from match import SIZE, connects, engine, occupied, save_position, start_ara


HERE = Path(__file__).resolve().parent
DEMO = HERE.parents[1] / "tools" / "hex_demo"
SWAP = SIZE * SIZE
ENGINE_ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
LOG = logging.getLogger(__name__)


def move(args, position):
    board = position["board"]
    side = position["colour"]
    turn = position["turn"]
    if (
        not isinstance(board, list) or len(board) != SWAP
        or any(type(cell) is not int or cell not in (-1, 0, 1) for cell in board)
        or type(side) is not int or side not in (-1, 1)
        or type(turn) is not int
    ):
        raise ValueError("Invalid board.")
    red = {cell for cell, stone in enumerate(board) if stone == 1}
    blue = {cell for cell, stone in enumerate(board) if stone == -1}
    stones = {"red": red, "blue": blue}
    placements = len(red) + len(blue)
    colour = "red" if side == 1 else "blue"
    valid_turns = (1,) if not placements else (placements + 1, placements + 2)
    if (
        turn not in valid_turns or len(red) != (placements + 1) // 2
        or side != (1 if placements % 2 == 0 else -1)
        or any(connects(stones, player) for player in stones)
    ):
        raise ValueError("This board is out of turn or the game has finished.")

    with TemporaryDirectory(prefix="play-graphara-") as work:
        directory = Path(work)
        sgf = directory / "position.sgf"
        save_position(sgf, stones, colour)
        with engine([str(args.graphara)], directory, "graphara", ENGINE_ENV) as ara:
            start_ara(ara, args)
            state = ara.ara(f"sgf {sgf}")
            if occupied(state) != stones or state["onturn"] != colour:
                raise RuntimeError("GraphAra loaded a different position.")
            reduction = ara.ara("prune_root")
            status = reduction.get("Root_pruning")
            if status not in ("applied", "terminal_fallback"):
                raise RuntimeError("GraphAra did not report root pruning.")
            LOG.debug("turn=%s root_pruning=%s pruned_cells=%s",
                      turn, status, reduction.get("Root_pruned_cells", 0))
            evaluation = ara.ara("eval")
            if turn == 2 and float(evaluation["Value"]) < 0:
                return SWAP
            action = int(ara.ara("engine_move")["Engine_board_move"])
            if not 0 <= action < SWAP or board[action] != 0:
                raise RuntimeError("GraphAra returned an illegal move.")
            return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--graphara", type=Path, default=HERE / "native-build" / "HexAra")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the game in your browser")
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    args.graphara = args.graphara.resolve(strict=True)
    args.context = "cpu"
    page = (DEMO / "index.html").read_text(encoding="utf-8")
    script = (DEMO / "play.js").read_text(encoding="utf-8")
    page = (page.replace("@@SCRIPT@@", script).replace("@@WEIGHTS@@", "")
            .replace("<h1>Hex</h1>", "<h1>Hex vs GraphAra-SL</h1>")
            .replace("Hex · Play the agent", "Play GraphAra-SL")).encode()

    class PlayHandler(BaseHTTPRequestHandler):
        def send_content(self, status, content_type, payload):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self.send_content(200, "text/html; charset=utf-8", page)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/move":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 4096:
                    raise ValueError("Invalid request.")
                position = json.loads(self.rfile.read(length))
                action = move(args, position)
            except (KeyError, TypeError, ValueError):
                status, body = 400, {"error": "Invalid game position."}
            except (OSError, RuntimeError, TimeoutError):
                traceback.print_exc()
                status, body = 500, {"error": "GraphAra couldn’t evaluate this position."}
            else:
                status, body = 200, {"action": action}
            self.send_content(status, "application/json; charset=utf-8", json.dumps(body).encode())

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), PlayHandler)
    except OSError as exc:
        parser.exit(1, f"Could not start the local game window: {exc}\n")
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Play GraphAra-SL at {url} ({args.model.name})", flush=True)
        if args.open:
            Thread(target=webbrowser.open, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
