#!/bin/bash
# Repeated cross-validation for several models, all submitted at once, from a login node:
#     bash sockeye/submit_repeats.sh
#
# For every model and every seed it runs a full 5-fold cross-validation with a different
# random split of the patients, plus the Katumba external test, then evaluates it.
# A last job averages everything into runs/summary/<name>.md, mean ± spread per model.
#
# Defaults: 3 models (the DHF 3 candidates we can train) x 3 seeds, every layer trained
# (--freeze 0) so all models get the same treatment. Change with variables in front:
#     MODELS="efficientnet_b0" SEEDS="1 2 3 4 5" bash sockeye/submit_repeats.sh
#     MODELS="efficientnet_b0 mobilenetv2_100" EXTRA="--freeze 3" TAG=frozen bash sockeye/submit_repeats.sh
#
# Size: each model x seed is 5 GPU jobs for the folds + 1 for the external test (a few
# minutes each) + 1 short CPU job. The default 3 x 3 is 54 GPU jobs, roughly 1 to 2 GPU-hours.
set -eo pipefail
cd "$(dirname "$0")/.."
source sockeye/config.sh
mkdir -p logs

MODELS="${MODELS:-efficientnet_b0 mobilenetv2_100 resnet50}"
SEEDS="${SEEDS:-1 2 3}"
TAG="${TAG:-}"
export EXTRA="${EXTRA:---freeze 0}"
EXTERNAL="${EXTERNAL:-1}"
SUMMARY="${SUMMARY:-comparison${TAG:+_$TAG}}"

# Starting weights for every model. Login nodes have internet, jobs don't.
# shellcheck disable=SC2086
"$PY" training/download_weights.py $MODELS

# 1. One prepare job: image cache (if missing) and one fold table per seed.
prep=$(SEEDS="$SEEDS" sbatch --parsable --account="$ALLOC" sockeye/01_prepare.sh)
echo "prepare             job $prep"

runs=()
evals=()
for model in $MODELS; do
    for seed in $SEEDS; do
        run="${model}${TAG:+_$TAG}_s${seed}"
        runs+=("$run")
        # 2. Five folds on five GPUs (array job), after prepare.
        train=$(MODEL="$model" RUN="$run" SEED="$seed" \
            sbatch --parsable --account="${ALLOC}-gpu" --dependency=afterok:"$prep" sockeye/02_train_cv.sh)
        deps="afterok:$train"
        # 2b. The external Katumba test, on one more GPU.
        if [[ "$EXTERNAL" == 1 ]]; then
            ext=$(MODEL="$model" RUN="$run" SEED="$seed" \
                sbatch --parsable --account="${ALLOC}-gpu" --dependency=afterok:"$prep" sockeye/02b_external.sh)
            deps="$deps:$ext"
        fi
        # 3. Evaluate this run once its training jobs have succeeded.
        evaluate=$(RUN="$run" sbatch --parsable --account="$ALLOC" --dependency="$deps" sockeye/03_evaluate.sh)
        evals+=("$evaluate")
        printf '%-20s train %s, external %s, evaluate %s\n' "$run" "$train" "${ext:-skipped}" "$evaluate"
    done
done

# 4. One summary after every evaluation has finished. afterany: still summarize if one run failed.
summary=$(RUNS="${runs[*]}" SUMMARY="$SUMMARY" sbatch --parsable --account="$ALLOC" \
    --dependency=afterany:"$(IFS=:; echo "${evals[*]}")" sockeye/04_summarize.sh)
echo "summary             job $summary"
echo
echo "Training options for every run: $EXTRA"
echo "Check on them:   squeue -u $USER"
echo "Final table:     runs/summary/$SUMMARY.md"
