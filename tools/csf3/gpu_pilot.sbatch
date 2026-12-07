#!/bin/bash --login
#SBATCH --job-name=hex-gpu-pilot
#SBATCH --partition=gpuA
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=00:30:00

set -eo pipefail
module load apps/binapps/pytorch/2.3.0-311-gpu-cu121
set -u
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
checkpoint=${1:?Pass the supervised checkpoint}
python -c 'import torch; print("PyTorch", torch.__version__, "GPU", torch.cuda.get_device_name(0), flush=True)'

# Use the same host, software, seeds and batches for both devices.
for device in cpu cuda; do
    echo "Starting three rounds on $device"
    /usr/bin/time -f "$device total wall seconds %e" \
        python -u -m tools.csf3.train_self_play "$checkpoint" "$PWD/$device-$SLURM_JOB_ID" \
            --workers "$SLURM_CPUS_PER_TASK" --search-batch 8 --search-device "$device" \
            --device "$device" --games 384 --simulations 64 --arena-pairs 32 --rounds 3
done
