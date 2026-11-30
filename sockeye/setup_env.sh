#!/bin/bash
# One-time setup. Run on a Sockeye LOGIN node (the machine you ssh into),
# because login nodes have internet and compute nodes don't:
#     bash sockeye/setup_env.sh
#
# Takes about 10 minutes and downloads about 3 GB, mostly PyTorch.
set -eo pipefail
cd "$(dirname "$0")/.."            # the repository root
source sockeye/config.sh
mkdir -p "$PROJECT_DIR/venvs" "$UV_CACHE_DIR" "$MPLCONFIGDIR" logs

# 1. uv: a fast Python package manager that can also download Python itself,
#    so we don't depend on which Python versions Sockeye's modules happen to have.
if ! command -v uv >/dev/null 2>&1; then
    echo "== Installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# 2. A Python 3.12 virtual environment (a private folder of Python packages).
if [[ ! -x "$PY" ]]; then
    echo "== Creating $VENV"
    uv venv --python 3.12 "$VENV"
fi

# 3. PyTorch built for Sockeye's GPUs (NVIDIA V100s). PyTorch 2.15 and newer dropped V100
#    support, so we pin 2.14, the last version with a CUDA 12.6 build that still includes it.
echo "== Installing PyTorch 2.14 (CUDA 12.6 build)"
uv pip install --python "$PY" "torch==2.14.*" torchvision \
    --index-url https://download.pytorch.org/whl/cu126

# 4. Everything else. The torch pin stops anything from swapping PyTorch for a newer build.
#    OpenCV is the "headless" version because compute nodes have no display libraries.
echo "== Installing the other packages"
uv pip install --python "$PY" "torch==2.14.*" "timm>=1.0" numpy pandas \
    opencv-python-headless scikit-learn matplotlib psutil

# 5. ImageNet starting weights. Downloaded now, because jobs can't reach the internet.
echo "== Downloading pretrained weights"
"$PY" training/download_weights.py efficientnet_b0 mobilenetv2_100

# 6. Check the imports (there is no GPU on the login node; job 00 checks that).
"$PY" -c "import torch, torchvision, timm, cv2, sklearn; \
print('OK: torch', torch.__version__, '| built for CUDA', torch.version.cuda, '| timm', timm.__version__)"

echo
echo "Setup done. Next, check that a GPU job works:"
echo "    sbatch --account=${ALLOC}-gpu sockeye/00_check_gpu.sh"
