#!/bin/bash
# Job 4 (CPU): one table comparing all the runs (mean ± spread across seeds).
# Usually submitted by submit_repeats.sh. On its own, after the runs have been evaluated:
#     sbatch --account=${ALLOC} --export=ALL,RUNS="efficientnet_b0_s* mobilenetv2_100_s*" sockeye/04_summarize.sh
#
#SBATCH --job-name=lus-summary
#SBATCH --time=00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source sockeye/config.sh

NAME="${SUMMARY:-comparison}"
read -r -a PATTERNS <<< "${RUNS:?Set RUNS to the run names (wildcards allowed)}"
"$PY" training/summarize_runs.py --name "$NAME" "${PATTERNS[@]}"
echo "Summary: runs/summary/$NAME.md"
