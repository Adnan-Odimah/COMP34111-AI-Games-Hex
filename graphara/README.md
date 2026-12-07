# GraphAra-SL reproduction with the team’s MoHex corpus

The experiment uses the GraphAra authors’ published GraphSAGE model, native Hex graph conversion and native MCTS. This folder adapts the team’s existing game format to that pipeline. Training uses MoHex move labels and the recorded game outcome. No reinforcement learning or new game generation is part of this run.

[GraphAra paper, sections 5.1 and 5.2](https://arxiv.org/abs/2311.13414) · [Authors’ source at the pinned revision](https://github.com/yannikkellerde/GNN_Hex/tree/f24a9511963aa5a8599c33c089916a01494df158)

## Experiment settings

| Setting | Value |
| --- | --- |
| Corpus | Team’s existing 11×11 MoHex 2.0 corpus |
| Split | 8,000 training games and 2,000 held-out games |
| Position counts | 335,272 train and 83,885 validation after graph conversion |
| Model | Authors’ 15-layer, 60-channel GraphSAGE body with two-layer policy and value heads |
| Loss | Summed policy negative log likelihood and squared outcome error, with equal weight |
| Optimizer | Adam with learning rate and weight decay each set to 0.0001 |
| Batch | 1,024 positions, with gradient accumulation if needed |
| Schedule | 3,000 epochs as stated in the paper |
| MoHex match | 66 openings with both seats, nominal 800 GraphAra nodes and up to 1,000 MoHex playouts |
| Wolve check | Same board and seating procedure, with Wolve set to 1 second per move |

The team corpus was collected on full boards with a 0.2-second cap and up to 1,000 playouts per move. The authors’ generator uses a 10-second default cap and feeds MoHex a board with dead and captured cells filled in. In this run the converter uses all split assignments and the authors’ graph pruning. It omits unavailable policy targets and swap-incompatible opening positions and stops a replay once it reaches a reduced terminal position or a played move that is already pruned. The rest of these games are still represented. There are no exact duplicate game trajectories across splits.

The PyTorch adapter reuses the authors’ GraphSAGE layer and value-head weights. The CPU training path uses sparse mean aggregation. The TorchScript export uses standard PyTorch operators compatible with the native engine. The training program checks both paths against the published Python model before any updates. The compatibility patch also fixes the published engine’s off-by-one root and child inference-batch indexes and disables the graphical viewer during headless play.

The arena uses the authors’ set of openings, paired starting seats, SGF notation and filled-in reduced positions for the GTP opponent. Each game begins with its assigned opening, uses a fixed seed, and records individual moves and the reported GraphAra search nodes. The published search checks its node budget between inference batches, so a final batch can take the count slightly past 800. A solved position can stop early.

## Build and run

Commands below run from the extracted folder containing this README. Use Python 3.12 and a C++17 compiler. The native CPU build uses the CPU PyTorch wheel for its LibTorch dependency. Training can use a separate CUDA PyTorch environment and the same encoded files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install cmake 'numpy<3' orjson 'torch-geometric==2.8.1'
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-scatter torch-sparse \
  -f https://data.pyg.org/whl/torch-2.8.0+cpu.html

git clone https://github.com/yannikkellerde/GNN_Hex.git upstream-graphara
git -C upstream-graphara checkout f24a9511963aa5a8599c33c089916a01494df158
git -C upstream-graphara apply "$PWD/hexara-compat.patch"

git clone https://bitbucket.org/blaze-lib/blaze.git graphara-blaze
git -C graphara-blaze checkout 7a9086596e7783afb3cac0394bbc55d4c8b45a80
./build.sh upstream-graphara graphara-blaze build

# DATASET is the unpacked directory with manifest.json and the split files.
python prepare_corpus.py "$DATASET" encoded
for split in train validation; do
  build/graphara-corpus "encoded/$split.moves" "encoded/$split" \
    > "encoded/$split.encoding.json"
done
```

```bash
export PYTHONPATH="$PWD/upstream-graphara${PYTHONPATH:+:$PYTHONPATH}"
python -u train.py --data encoded --output run --epochs 3000 \
  --device cpu --threads 7 --microbatch 512 --checkpoint-every 20
```

To resume the checkpoint in this download after encoding the corpus, run:

```bash
python -u train.py --data encoded --output paper-run --epochs 3000 \
  --resume paper-run/checkpoint.pt --threads 7 --microbatch 512 --checkpoint-every 20
```
 For CUDA use a working CUDA build of PyTorch and matching PyG extensions, select `--device cuda`, and set `--microbatch` to fit device memory. The native model files work in the CPU engine.

```bash
python match.py --graphara build/HexAra --opponent "$MOHEX" \
  --model run/epoch-3000.pt --output benchmark-mohex --pairs 66 --workers 4
python match.py --graphara build/HexAra --opponent "$WOLVE" --opponent-name wolve \
  --model run/epoch-3000.pt --output benchmark-wolve --pairs 4 --workers 2
```

`MOHEX` and `WOLVE` point to installed Benzene executables. The benchmark run used the MoHex source revision `9d4784f23e5edb93e516bad7bbb685ec2fe80758`. Games already completed for the same model and opponent binaries are reused when the output path stays the same.
