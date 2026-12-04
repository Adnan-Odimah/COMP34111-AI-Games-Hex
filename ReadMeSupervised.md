# Group 71 Hex supervised baseline

Train the 11×11 Hex agent to predict MoHex’s recommended move and the eventual winner.

Open a terminal in the root of your existing team repo. Use a Python environment with CPU PyTorch and NumPy installed. Download `mohex-11x11-supervised-dataset(1).zip` to Downloads.

## 1. Add the scripts and extract the dataset

If the scripts are missing from your checkout, get these Python files from the team and place them at the paths below:

- `training/train_supervised.py`
- `training/supervised_model.py`
- `agents/SupervisedAgent.py` (for the test game)

```bash
mkdir -p "$HOME/mohex-dataset"
unzip -n "$HOME/Downloads/mohex-11x11-supervised-dataset(1).zip" \
  train.jsonl.gz validation.jsonl.gz -d "$HOME/mohex-dataset"
```

If the ZIP has a different name or location, use its actual path. You can also extract it in Finder and place both `.jsonl.gz` files in `~/mohex-dataset/`.

## 2. Train and validate

```bash
python -m training.train_supervised \
  "$HOME/mohex-dataset" build/mohex-supervised-rerun.pt \
  --epochs 1 --batch-size 256 --threads 4 --seed 42
```

This runs one pass over the training data and evaluates on the separate validation set. The script prints the metrics at the end and saves the new checkpoint to `build/mohex-supervised-rerun.pt`.

## 3. Play a test game

```bash
HEX_SUPERVISED_CHECKPOINT="$PWD/build/mohex-supervised-rerun.pt" \
python Hex.py \
  -p1 "agents.SupervisedAgent SupervisedAgent" \
  -p2 "agents.DefaultAgents.NaiveAgent NaiveAgent" \
  --seed 92000
```
