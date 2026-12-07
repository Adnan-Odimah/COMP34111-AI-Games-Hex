#!/bin/bash
# Usage: run_rating_experiment.sh ARCHIVE BASELINE RUN_DIRECTORY [cpu|cuda]
set -euo pipefail

archive=$(realpath -e "${1:?Pass the PlayHex archive}")
baseline=$(realpath -e "${2:?Pass the original supervised checkpoint}")
mkdir -p "${3:?Pass the output directory}"
run=$(realpath -e "$3")
device=${4:-cpu}
python=${HEX_TRAIN_PYTHON:-python3}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

"$python" - "$device" "$archive" "$baseline" <<'PY'
import hashlib
from pathlib import Path
import sys
import torch

device, archive, baseline = sys.argv[1:]
if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
    raise SystemExit(f"Device unavailable: {device}")
state = torch.load(baseline, map_location="cpu", weights_only=True)
checksum = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
if state["corpus"]["archive_sha256"] != checksum:
    raise SystemExit("The archive differs from the original supervised run")
PY

"$python" -m tools.csf3.playhex_corpus "$archive" "$run" --rating-experiment
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for group in strongest control; do
    /usr/bin/time -f 'Training elapsed: %e s' "$python" -u -m tools.csf3.train_supervised \
        "$run/$group.jsonl" "$run/$group.pt" --device "$device" --epochs 8 \
        2>&1 | tee "$run/$group-training.log"
done
for reference in "$run/control.pt" "$baseline"; do
    "$python" -u -m tools.csf3.compare_checkpoints "$reference" "$run/strongest.pt" \
        --workers "$SLURM_CPUS_PER_TASK"
done | tee "$run/comparison.log"
