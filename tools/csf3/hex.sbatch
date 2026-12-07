#!/bin/bash --login
#SBATCH --job-name=hex
#SBATCH --partition=serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the Hex repository root}"
output=${1:?Pass a scratch output directory}
shift

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python=${HEX_PYTHON:-python3}

printf 'Host %s | Slurm job %s | CPU affinity ' "$(hostname)" "$SLURM_JOB_ID"
awk '/^Cpus_allowed_list:/ { print $2 }' /proc/self/status
"$python" --version

if [[ $# == 0 ]]; then
    compiler=${CXX:-g++}
    "$compiler" --version | sed -n '1p'
    probe_dir=$(mktemp -d "${TMPDIR:-/tmp}/hex-cxx.XXXXXX")
    trap 'rm -rf -- "$probe_dir"' EXIT
    printf 'int main() { return 0; }\n' |
        "$compiler" -std=c++17 -x c++ - -o "$probe_dir/compiler-check"
    "$probe_dir/compiler-check"
    printf 'C++ compile and execution passed.\n'
fi

if [[ ${HEX_BIND_CPU:-0} == 1 ]]; then
    srun --cpu-bind=cores "$python" tools/csf3/run_matches.py "$output" "$@"
else
    "$python" tools/csf3/run_matches.py "$output" "$@"
fi
