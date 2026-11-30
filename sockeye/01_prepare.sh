#!/bin/bash
# Job 1 (CPU): resize the 21,673 stills once into data/cache/ and write the patient folds.
# Usually submitted by submit_all.sh. To run it on its own:
#     sbatch --account=${ALLOC} sockeye/01_prepare.sh
#
#SBATCH --job-name=lus-prep
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source sockeye/config.sh
echo "Job $SLURM_JOB_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPU cores, started $(date)"

if [[ -f data/cache/images_224.npy && -f data/cache/index_224.csv ]]; then
    echo "Image cache already exists, skipping."
else
    "$PY" training/prepare_cache.py
fi
"$PY" training/make_splits.py        # same folds every time (fixed random seed)

# Repeated runs (submit_repeats.sh): one extra fold table per seed, each a different random split.
for seed in ${SEEDS:-}; do
    "$PY" training/make_splits.py --seed "$seed" --out "data/splits/group_folds_s${seed}.csv"
done
echo "Finished $(date)"
