#!/bin/bash
set -euo pipefail

checkpoint=$(realpath -e -- "${1:?Pass the local 11x11 starting checkpoint}")
destination=${2:-h55389ae@csf3.itservices.manchester.ac.uk}
if [[ ! -f $checkpoint || ! -r $checkpoint || $checkpoint != *.pt ]]; then
    printf 'Expected a readable .pt checkpoint.\n' >&2
    exit 1
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

tar -czf - tools/csf3/{hex_3a100.sbatch,self_play.sbatch,train_self_play.py,self_play.py,train_supervised.py,graphara.py,playhex_corpus.py,two_distance.py} \
    -C "$(dirname -- "$checkpoint")" -- "$(basename -- "$checkpoint")" |
    ssh "$destination" '
        set -eu
        stage=$(mktemp -d "$HOME/scratch/hex-3a100.XXXXXX")
        cd "$stage"
        tar -xzf -
        set -- ./*.pt
        if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
            printf "Expected one starting checkpoint in %s\n" "$stage" >&2
            exit 1
        fi
        job=$(sbatch --parsable --output="$stage/slurm-%j.log" tools/csf3/hex_3a100.sbatch "$1" "$stage/training")
        printf "Pilot job %s\nCSF run: %s\nLog: %s/slurm-%s.log\n" "$job" "$stage" "$stage" "${job%%;*}"
    '
