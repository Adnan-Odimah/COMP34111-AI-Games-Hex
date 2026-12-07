#!/bin/bash --login
#SBATCH --job-name=hex-selfplay
#SBATCH --partition=multicore
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=48G
#SBATCH --time=7-00:00:00

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

check_python() {
    "$1" -c 'import sys, numpy, torch; print(f"Python {sys.executable} | NumPy {numpy.__version__} | PyTorch {torch.__version__}")'
}

python=${HEX_TRAIN_PYTHON:-python3}
if [[ -z ${HEX_TRAIN_PYTHON:-} ]]; then
    if check_python "$HOME/hex-torch/bin/python" >/dev/null 2>&1; then
        python="$HOME/hex-torch/bin/python"
    elif ! check_python "$python" >/dev/null 2>&1; then
        module load apps/binapps/pytorch/2.3.0-311-gpu-cu121
        python=$(command -v python)
    fi
fi
check_python "$python"
if [[ ${1:-} == --check-environment ]]; then
    exec "$python" -m tools.csf3.train_self_play --help >/dev/null
fi

set -u
: "${SLURM_SUBMIT_DIR:?Submit from the Hex repository root}"
checkpoint=${1:?Pass the starting checkpoint}
run=${2:?Pass the shared scratch run directory}
shift 2
mkdir -p "$run"
exec 9>"$run/.self-play.lock"
if ! flock -n 9; then
    printf 'A self-play job is already using %s\n' "$run" >&2
    exit 1
fi
exec "$python" -u -m tools.csf3.train_self_play "$checkpoint" "$run" \
    --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
