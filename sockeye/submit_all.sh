#!/bin/bash
# Submit the whole pipeline as three chained jobs, from a login node:
#     bash sockeye/submit_all.sh
#
#   1. prepare  (CPU)       resize images, write folds
#   2. train    (GPU x 5)   one array task per fold
#   3. evaluate (CPU)       metrics.md, confusion matrices, Grad-CAM check
#
# Each job waits in the queue until the one before it has finished successfully
# (--dependency=afterok). If a job fails, the jobs after it never start.
#
# Train another model or setting by putting variables in front, e.g.:
#     MODEL=mobilenetv2_100 bash sockeye/submit_all.sh
#     RUN=effnet_unfrozen EXTRA="--freeze 0 --epochs 15" bash sockeye/submit_all.sh
set -eo pipefail
cd "$(dirname "$0")/.."
source sockeye/config.sh
mkdir -p logs

export MODEL="${MODEL:-efficientnet_b0}"
export RUN="${RUN:-$MODEL}"
export EXTRA="${EXTRA:-}"

# --parsable makes sbatch print just the job ID, so we can pass it to the next job.
prep=$(sbatch --parsable --account="$ALLOC" sockeye/01_prepare.sh)
train=$(sbatch --parsable --account="${ALLOC}-gpu" --dependency=afterok:"$prep" sockeye/02_train_cv.sh)
evaluate=$(sbatch --parsable --account="$ALLOC" --dependency=afterok:"$train" sockeye/03_evaluate.sh)

echo "Submitted run '$RUN' (model $MODEL${EXTRA:+, options: $EXTRA}):"
echo "  prepare  job $prep"
echo "  train    job $train (tasks 0-4, one per fold)"
echo "  evaluate job $evaluate"
echo
echo "Check on them:   squeue -u $USER"
echo "Read a log:      less logs/lus-train-${train}_0.out"
echo "Final results:   runs/$RUN/results/metrics.md"
