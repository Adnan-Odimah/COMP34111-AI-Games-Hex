#!/bin/bash --login
#SBATCH --job-name=hex-supervised
#SBATCH --partition=multicore_small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=7-00:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Hex repository root}"
export PYTHONDONTWRITEBYTECODE=1
python=${HEX_TRAIN_PYTHON:-${HEX_PYTHON:-python3}}
archive=${1:?Pass the PlayHex archive path}
run=${2:?Pass the scratch run directory}
shift 2
exec 9>"$run/.training.lock"
if ! flock -n 9; then
    printf 'A training job is already using %s\n' "$run" >&2
    exit 1
fi
if [[ ! -s "$run/corpus.jsonl" ]]; then
    "$python" -u tools/csf3/playhex_corpus.py "$archive" "$run/corpus.jsonl"
fi
exec "$python" -u tools/csf3/train_supervised.py "$run/corpus.jsonl" "$run/hex-supervised.pt" "$@"
