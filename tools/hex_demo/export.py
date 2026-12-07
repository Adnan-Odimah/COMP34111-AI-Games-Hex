"""Create a standalone Hex browser demo from a supervised checkpoint."""

import argparse
import base64
from pathlib import Path

import torch

from tools.csf3.train_supervised import HexModel, SIZE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["board_size"] != SIZE:
        parser.error(f"expected a {SIZE}×{SIZE} checkpoint")

    model = HexModel()
    model.load_state_dict(checkpoint["model"])
    layers = (model.body[0], model.body[2], model.policy, model.value[0])
    weights = b"".join(tensor.detach().numpy().astype("<f4").tobytes()
                       for layer in layers for tensor in (layer.weight, layer.bias))
    source = Path(__file__).parent
    page = (source / "index.html").read_text(encoding="utf-8")
    script = (source / "play.js").read_text(encoding="utf-8")
    page = page.replace("@@SCRIPT@@", script).replace("@@WEIGHTS@@", base64.b64encode(weights).decode("ascii"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
