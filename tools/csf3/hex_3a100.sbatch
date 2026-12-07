#!/bin/bash --login
#SBATCH --job-name=hex-3a100
#SBATCH --partition=gpuA
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus=3
#SBATCH --mem=32G
#SBATCH --time=00:45:00

set -eo pipefail
module load apps/binapps/pytorch/2.3.0-311-gpu-cu121
set -u
cd "${SLURM_SUBMIT_DIR:?Submit from the staged Hex directory}"
checkpoint=${1:?Pass the starting checkpoint}
run=${2:?Pass the shared scratch run directory}
shift 2

export HEX_TRAIN_PYTHON
HEX_TRAIN_PYTHON=$(command -v python)
export PYTHONNOUSERSITE=1
architecture=$("$HEX_TRAIN_PYTHON" - "$checkpoint" <<'PY'
import sys

import torch

devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if len(devices) != 3 or any("A100" not in device for device in devices):
    raise SystemExit(f"Expected exactly 3 allocated A100s, found {devices}")
print(f"PyTorch {torch.__version__} | allocated GPUs: {devices}", file=sys.stderr, flush=True)
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
print(state.get("architecture", "mlp"))
PY
)

model_options=(--self-play-two-distance 0.25 --arena-two-distance 0.25)
if [[ "$architecture" == graphara-v1 ]]; then
    model_options=(--workers 2)
fi

exec bash tools/csf3/self_play.sbatch "$checkpoint" "$run" \
    --rounds 1 --games 128 --simulations 64 --search-batch 8 --arena-pairs 16 \
    "${model_options[@]}" "$@" \
    --device cuda --search-device cuda --search-gpus 1 2
