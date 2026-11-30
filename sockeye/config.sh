# Settings shared by every Sockeye script. The scripts load it with:
#     source sockeye/config.sh
#
# EDIT ONE THING: your supervisor's allocation code (looks like st-abcdef-1).
# To see which allocation codes you can use, run this on Sockeye:
#     sacctmgr show associations user=$USER format=account%30
export ALLOC="${ALLOC:-st-CHANGEME-1}"

if [[ "$ALLOC" == *CHANGE*ME* ]]; then
    echo "Set ALLOC in sockeye/config.sh to your allocation code first (e.g. nano sockeye/config.sh)." >&2
    # "return" when the file is sourced, "exit" if someone runs it directly.
    # shellcheck disable=SC2317
    return 1 2>/dev/null || exit 1
fi

# Where things live on Sockeye:
#   /arc/project/$ALLOC  project storage: lasts as long as the allocation, but running jobs
#                        can only READ it, not write to it
#   /scratch/$ALLOC      scratch: fast and writable by jobs, but temporary; copy anything
#                        you want to keep back to project storage or your laptop
export PROJECT_DIR="${PROJECT_DIR:-/arc/project/$ALLOC/$USER}"
export SCRATCH_DIR="${SCRATCH_DIR:-/scratch/$ALLOC/$USER}"

# The repository goes in scratch, because jobs write next to the code
# (data/cache/, data/splits/, runs/ and logs/).
export REPO="${REPO:-$SCRATCH_DIR/UBC_LDD}"

# The Python environment goes in project storage: jobs only read it, and it survives
# scratch clean-ups.
export VENV="${VENV:-$PROJECT_DIR/venvs/ubc_ldd}"
export PY="$VENV/bin/python"

# Package caches go in scratch, not your small home folder.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SCRATCH_DIR/.cache/uv}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SCRATCH_DIR/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SCRATCH_DIR/.cache/matplotlib}"

# Compute nodes have no internet. Make sure nothing tries to download a model.
export HF_HUB_OFFLINE=1

# Write Python's output to the log files as it happens, not in chunks at the end.
export PYTHONUNBUFFERED=1
