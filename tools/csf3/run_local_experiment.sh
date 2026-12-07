#!/bin/bash
set -euo pipefail

scripts=$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")
if [[ ${1-} != --limited ]]; then
    case ${HEX_LOCAL_DEVICE:-cpu} in
        cpu|auto) ;;
        *) printf 'Use CPU for the capped desktop runner. The CSF3 GPU launcher supports CUDA.\n' >&2; exit 2 ;;
    esac
    exec bash "$scripts/run_local_limited.sh" bash "$scripts/run_local_experiment.sh" --limited "$@"
fi
shift
bash "$scripts/run_local_limited.sh" --require-limits

stage=${1:?Use supervised or self-play}
shift
case "$stage" in
    supervised)
        archive=$(realpath -e -- "${1:?Pass the PlayHex archive}")
        checkpoint=$(realpath -e -- "${2:?Pass the original supervised checkpoint}")
        output=${3:?Pass the run directory}
        ;;
    self-play)
        checkpoint=$(realpath -e -- "${1:?Pass the selected supervised checkpoint}")
        output=${2:?Pass the run directory}
        ;;
    *) printf 'Expected supervised or self-play, got %s\n' "$stage" >&2; exit 2 ;;
esac

mkdir -p -- "$output"
run=$(realpath -e -- "$output")
exec 9>"$run/.experiment.lock"
if ! flock -n 9; then
    printf 'An experiment is already using %s\n' "$run" >&2
    exit 1
fi

cd -- "$scripts/../.."
export HEX_TRAIN_PYTHON=${HEX_TRAIN_PYTHON:-python3}
export SLURM_CPUS_PER_TASK=${HEX_LOCAL_WORKERS:-2}
if [[ $SLURM_CPUS_PER_TASK != 1 && $SLURM_CPUS_PER_TASK != 2 ]]; then
    printf 'HEX_LOCAL_WORKERS must be 1 or 2.\n' >&2
    exit 2
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

{
    printf '\n[%s] %s experiment in %s\n' "$(date -Is)" "$stage" "$run"
    device=cpu
    "$HEX_TRAIN_PYTHON" - <<'PY'
import sys
import numpy
import torch

print(f"Python {sys.executable}; PyTorch {torch.__version__}; NumPy {numpy.__version__}", file=sys.stderr)
PY
    printf 'Checkpoint: %s\nCPU workers: %s\n' "$checkpoint" "$SLURM_CPUS_PER_TASK"
    if [[ $stage == supervised ]]; then
        bash tools/csf3/run_rating_experiment.sh "$archive" "$checkpoint" "$run" "$device"
    else
        "$HEX_TRAIN_PYTHON" -u -m tools.csf3.train_self_play "$checkpoint" "$run" \
            --device "$device" --workers "$SLURM_CPUS_PER_TASK" --rounds "${HEX_LOCAL_ROUNDS:-3}"
        printf '[%s] Final comparison against the starting checkpoint\n' "$(date -Is)"
        "$HEX_TRAIN_PYTHON" -u -m tools.csf3.compare_checkpoints \
            "$checkpoint" "$run/hex-selfplay-best.pt" --workers "$SLURM_CPUS_PER_TASK" \
            --seed 841977 | tee "$run/comparison.log"
    fi
    printf '[%s] Finished %s\n' "$(date -Is)" "$stage"
} 2>&1 | tee -a "$run/experiment.log"
