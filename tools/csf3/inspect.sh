#!/bin/bash --login

set -u
export SLURM_BITSTR_LEN=256

printf '\n== Host and Slurm ==\n'
hostname -f
id -un
sinfo --version

printf '\n== CPU partitions and allocated/idle/other/total CPUs ==\n'
sinfo -o '%18P %8a %12l %8D %24C %12m %G'
printf '\n== GPU node state and configured/used GRES ==\n'
sinfo -N -O NodeList:20,StateCompact:10,Partition:20,Gres:32,GresUsed:32 |
    awk 'NR == 1 || /gpu:/'

printf '\n== Association and account limits ==\n'
account_user=$(id -un)
sacctmgr -P show user "$account_user" withassoc
sacctmgr -P show assoc where user="$account_user" \
    format=Cluster,Account,User,Partition,DefaultQOS,QOS,GrpTRES,GrpJobs,GrpSubmitJobs,MaxTRES,MaxJobs,MaxSubmitJobs,MaxWall
while IFS= read -r account; do
    [[ -z "$account" ]] && continue
    sacctmgr -P show assoc where account="$account" \
        format=Cluster,Account,User,Partition,GrpTRES,GrpJobs,GrpSubmitJobs,MaxTRES,MaxJobs,MaxSubmitJobs,MaxWall |
        awk -F '|' 'NR == 1 || $3 == ""'
done < <(sacctmgr -nP show assoc where user="$account_user" format=Account | sort -u)
printf '\n== QoS limits and current jobs ==\n'
sacctmgr -P show qos \
    format=Name,GrpTRES,GrpJobs,GrpSubmitJobs,MaxTRESPU,MaxJobsPU,MaxSubmitJobsPU,MaxWall
squeue --user="$account_user"
printf '\n== Partition policy and array size ==\n'
scontrol show partition -o
scontrol show config | awk '/MaxArraySize|AccountingStorageEnforce/'

printf '\n== Installed tools on PATH ==\n'
for tool in gcc g++ clang clang++ python3 cmake make ninja git nvcc; do
    if command -v "$tool" >/dev/null; then
        command -v "$tool"
        "$tool" --version 2>&1 | sed -n '1p'
    fi
done
printf '\n== Loaded and available environment modules ==\n'
module list 2>&1
module -t avail 2>&1

printf '\n== Home and scratch storage ==\n'
df -h "$HOME"
if [[ -d "$HOME/scratch" ]]; then
    realpath "$HOME/scratch"
    df -h "$HOME/scratch"
    [[ -w "$HOME/scratch" ]] && printf 'Scratch is writable.\n'
    if command -v scrusage >/dev/null; then scrusage; fi
else
    printf 'Scratch path %s is unavailable.\n' "$HOME/scratch"
fi
