#!/bin/bash
# Job 2 (GPU): 5-fold cross-validation as an ARRAY job. Slurm starts 5 copies of this
# script, numbered 0 to 4 in $SLURM_ARRAY_TASK_ID, and each trains one fold on its own GPU.
# They can run at the same time if 5 GPUs are free.
#
# Usually submitted by submit_all.sh. To run it on its own (after job 1 has run once):
#     sbatch --account=${ALLOC}-gpu sockeye/02_train_cv.sh
# Another model, saved under runs/mobilenetv2_100/:
#     sbatch --account=${ALLOC}-gpu --export=ALL,MODEL=mobilenetv2_100 sockeye/02_train_cv.sh
# Extra train.py options, saved under their own run name:
#     sbatch --account=${ALLOC}-gpu --export=ALL,RUN=effnet_unfrozen,EXTRA="--freeze 0 --epochs 15" sockeye/02_train_cv.sh
#
#SBATCH --job-name=lus-train
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
# A Sockeye GPU node has 24 cores and 4 GPUs, so 6 cores per GPU is a fair share.
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --array=0-4
# %A = the array's job ID, %a = this task's number (0-4)
#SBATCH --output=logs/%x-%A_%a.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source sockeye/config.sh

MODEL="${MODEL:-efficientnet_b0}"
RUN="${RUN:-$MODEL}"
# Repeated runs set SEED: a different random split of the patients and a different training seed.
SEED_ARGS=()
if [[ -n "${SEED:-}" ]]; then
    SEED_ARGS=(--seed "$SEED" --folds-file "data/splits/group_folds_s${SEED}.csv")
fi
FOLD="${SLURM_ARRAY_TASK_ID:?This script is meant to run as an array job (sbatch adds --array=0-4)}"
echo "Task $FOLD of array job ${SLURM_ARRAY_JOB_ID:-?} on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 5 worker processes prepare images while the GPU trains; the 6th core runs the training loop.
# ${EXTRA} is left unquoted on purpose, so "--freeze 0 --epochs 15" becomes separate options.
# shellcheck disable=SC2086
"$PY" training/train.py --model "$MODEL" --fold "$FOLD" --workers 5 \
    --out "runs/$RUN/fold$FOLD" "${SEED_ARGS[@]}" ${EXTRA}
echo "Finished $(date)"
