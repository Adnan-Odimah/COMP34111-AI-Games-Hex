#!/bin/bash
# Run on the workstation. The optional argument is the SSH destination.
set -euo pipefail
cd "$(dirname -- "$0")/../.."
tar -czf - tools/csf3/{gpu_pilot.sbatch,train_self_play.py,self_play.py,train_supervised.py,graphara.py,playhex_corpus.py,two_distance.py} |
    ssh "${1:-h55389ae@csf3.itservices.manchester.ac.uk}" '
        set -e
        checkpoint="$HOME/scratch/hex-supervised.5YHGry/hex-supervised.pt"
        test -r "$checkpoint"
        run=$(mktemp -d "$HOME/scratch/hex-gpu-pilot.XXXXXX")
        cd "$run"
        tar -xzf -
        job=$(sbatch --parsable --output="$run/slurm-%j.log" tools/csf3/gpu_pilot.sbatch "$checkpoint")
        echo "Pilot job: $job"
        echo "Log: $run/slurm-${job%%;*}.log"
    '
