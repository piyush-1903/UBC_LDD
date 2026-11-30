#!/bin/bash
# Job 0: a 2-minute test that a GPU job starts and PyTorch can use the GPU.
# Submit it from the repository root on a login node:
#     sbatch --account=${ALLOC}-gpu sockeye/00_check_gpu.sh
#
# Lines starting with #SBATCH are instructions for Slurm, the scheduler that decides when
# and where your job runs. They must come before the first command in the script.
#
# Job name, shown by squeue:
#SBATCH --job-name=lus-check
# Wall-clock time limit (hh:mm:ss). The job is stopped if it runs longer. Short limits start sooner.
#SBATCH --time=00:10:00
# One computer (node), one task, 2 CPU cores and 8 GB of RAM:
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# One GPU. GPU jobs must use your allocation's "-gpu" account (see the sbatch command above).
#SBATCH --gpus-per-node=1
# Where the printed output goes: %x = job name, %j = job ID. The logs/ folder must already exist.
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"             # the folder you ran sbatch from (the repository root)
source sockeye/config.sh

echo "Job $SLURM_JOB_ID on node $(hostname), started $(date)"
nvidia-smi

"$PY" - <<'EOF'
import time
import torch

print(f"PyTorch {torch.__version__}, built for CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch can't see a GPU. Check the nvidia-smi output above and "
                     "that setup_env.sh installed the CUDA 12.6 build.")
print("GPU:", torch.cuda.get_device_name(0))
print("This PyTorch includes code for:", " ".join(torch.cuda.get_arch_list()))
x = torch.randn(4096, 4096, device="cuda")
torch.cuda.synchronize()
t0 = time.time()
y = x @ x
torch.cuda.synchronize()
print(f"A 4096 x 4096 matrix multiply took {1000 * (time.time() - t0):.1f} ms on the GPU. Everything works.")
EOF
