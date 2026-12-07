#!/bin/bash
set -euo pipefail

unit=hex-local-experiment.service

require_limits() {
    local entry limit cgroup quota period value
    entry=$(sed -n 's/^0:://p' /proc/self/cgroup)
    [[ ${entry##*/} == "$unit" ]] || return 1
    cgroup=/sys/fs/cgroup$entry
    read -r quota period < "$cgroup/cpu.max" || return 1
    [[ $quota =~ ^[0-9]+$ && $period =~ ^[0-9]+$ ]] || return 1
    (( quota <= 2 * period )) || return 1
    for limit in memory.high:1610612736 memory.max:2147483648 memory.swap.max:0 pids.max:64; do
        read -r value < "$cgroup/${limit%:*}" || return 1
        [[ $value =~ ^[0-9]+$ ]] && (( value <= ${limit#*:} )) || return 1
    done
}

if [[ ${1-} == --require-limits ]]; then
    shift
    if ! require_limits; then
        printf 'Hex experiment stopped because its cgroup limits could not be verified.\n' >&2
        exit 1
    fi
    if (($#)); then
        exec "$@"
    fi
    exit 0
fi

if (($# == 0)); then
    printf 'Usage: bash %s COMMAND [ARGUMENTS...]\n' "$0" >&2
    exit 2
fi

script=$(realpath -- "${BASH_SOURCE[0]}")
if ! systemctl --user show --property=Version --value >/dev/null; then
    printf 'Cannot reach the systemd user manager. Run from a regular Fedora terminal.\n' >&2
    exit 1
fi

exec systemd-run --user --unit="$unit" --wait --pipe --collect --same-dir \
    --service-type=exec --expand-environment=no \
    --property=CPUQuota=200% --property=CPUWeight=20 --property=Nice=10 --property=IOSchedulingClass=idle \
    --property=MemoryHigh=1536M --property=MemoryMax=2G --property=MemorySwapMax=0 \
    --property=TasksMax=64 --property=RuntimeMaxSec=30min --property=TimeoutStopSec=10s \
    --property=KillMode=control-group --property=OOMPolicy=kill \
    --setenv="PATH=$PATH" --setenv="HEX_TRAIN_PYTHON=${HEX_TRAIN_PYTHON:-python3}" \
    --setenv="HEX_LOCAL_ROUNDS=${HEX_LOCAL_ROUNDS:-3}" --setenv="HEX_LOCAL_WORKERS=${HEX_LOCAL_WORKERS:-2}" \
    --setenv=CUDA_VISIBLE_DEVICES= --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
    --setenv=OPENBLAS_NUM_THREADS=1 -- \
    /bin/bash "$script" --require-limits "$@"
