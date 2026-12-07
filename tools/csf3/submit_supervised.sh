#!/bin/bash

set -euo pipefail
if [[ $# < 1 || $# > 2 ]]; then
    printf 'Usage: bash tools/csf3/submit_supervised.sh ARCHIVE [EXISTING_RUN_DIRECTORY]\n' >&2
    exit 2
fi
archive=$(realpath -e -- "$1")
if [[ ! -s "$archive" ]]; then
    printf 'PlayHex archive is empty or missing: %s\n' "$archive" >&2
    exit 2
fi
if [[ $# == 2 ]]; then
    run=$(realpath -e -- "$2")
    if [[ ! -d "$run" ]]; then
        printf 'Run directory unavailable: %s\n' "$run" >&2
        exit 2
    fi
else
    run=$(mktemp -d "$HOME/scratch/hex-supervised.XXXXXX")
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export HEX_TRAIN_PYTHON=${HEX_TRAIN_PYTHON:-${HEX_PYTHON:-python3}}
"$HEX_TRAIN_PYTHON" -c 'import torch; print("PyTorch", torch.__version__)'

printf 'Run directory %s\n' "$run"

job=$(sbatch --parsable --output="$run/train-%j.log" \
    tools/csf3/train_supervised.sbatch "$archive" "$run" --epochs 0)
job=${job%%;*}
printf 'Supervised training job %s\n' "$job"
printf 'Check with sacct -j %s --format=JobID,JobName,State,ExitCode,Elapsed\n' "$job"
