#!/bin/bash
# Job 2b (GPU): the external test for N3 / E3. Trains on every Born POCUS and COVIDx-US
# patient, then tests on all 44 Katumba patients, a site and scanner the model never saw.
# Usually submitted by submit_repeats.sh. On its own:
#     sbatch --account=${ALLOC}-gpu --export=ALL,RUN=efficientnet_b0 sockeye/02b_external.sh
#
#SBATCH --job-name=lus-ext
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source sockeye/config.sh

MODEL="${MODEL:-efficientnet_b0}"
RUN="${RUN:-$MODEL}"
SEED_ARGS=()
if [[ -n "${SEED:-}" ]]; then
    SEED_ARGS=(--seed "$SEED")
fi
echo "External test for run $RUN on $(hostname), started $(date)"

# shellcheck disable=SC2086
"$PY" training/train.py --model "$MODEL" --holdout-dataset katumba --workers 5 \
    --out "runs/$RUN/external_katumba" "${SEED_ARGS[@]}" ${EXTRA}
echo "Finished $(date)"
