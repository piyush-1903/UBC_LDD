#!/bin/bash
# Job 3 (CPU): score the 5 folds against the DHF 1 targets and check the Grad-CAM maps.
# Usually submitted by submit_all.sh. To run it on its own:
#     sbatch --account=${ALLOC} sockeye/03_evaluate.sh
#     sbatch --account=${ALLOC} --export=ALL,RUN=mobilenetv2_100 sockeye/03_evaluate.sh
#
#SBATCH --job-name=lus-eval
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source sockeye/config.sh

RUN="${RUN:-${MODEL:-efficientnet_b0}}"
echo "Evaluating runs/$RUN on $(hostname), started $(date)"
"$PY" training/evaluate.py --run "$RUN"
"$PY" training/explain.py --run "$RUN"

# Time the full prototype (read, check, standardize, classify, heatmap) on 2 CPU threads,
# roughly a laptop, so models can be compared on E5 / R11. Confirm on the real laptop later.
fold_models=(runs/"$RUN"/fold*/model.pt)
"$PY" training/infer.py --weights "${fold_models[0]}" --benchmark 100 --threads 2 \
    --out "runs/$RUN/benchmark" | grep -E '"(median|p95|weights_mb|peak_ram_gb)"'
echo "Results are in runs/$RUN/results/ (start with metrics.md). Finished $(date)"
