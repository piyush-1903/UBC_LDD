# Training on Sockeye

These scripts run the same training pipeline as `training/` on UBC ARC Sockeye's GPUs instead of a laptop CPU. The five cross-validation folds run as five GPU jobs at the same time. Results land in the same place (`runs/<run>/results/metrics.md`) and look the same.

## How Sockeye works

- **Login node vs. compute nodes.** `ssh` puts you on a *login node*. Use it to edit files, install packages and submit jobs, not to run heavy work. Real work runs on *compute nodes* that the scheduler hands out. Login nodes have internet; compute nodes don't, so everything a job needs must be downloaded first.
- **Slurm, the scheduler.** You write a job script that says what it needs: CPU cores, memory, GPUs and a time limit. Then you submit it with `sbatch`. The job waits in a queue until those resources are free, runs, and writes its output to a log file. Sockeye switched to Slurm in October 2023, so older guides that use `qsub` and `#PBS` are out of date.
- **Allocation code (account).** Every job is charged to your supervisor's allocation, a code like `st-abcdef-1`. GPU jobs use the same code with `-gpu` on the end (`st-abcdef-1-gpu`).
- **Storage.** `/arc/project/<alloc>` lasts for the life of the allocation, but running jobs can only *read* it. `/scratch/<alloc>` is fast and writable by jobs, but temporary. Your home folder is small. These scripts put the code and outputs in scratch and the Python environment in project storage.
- **The GPUs.** NVIDIA V100s with 16 or 32 GB of memory, 4 per node, with 24 CPU cores per node. PyTorch 2.15 and newer no longer support V100s, so the setup script installs PyTorch 2.14.

## Before you start

- **You need a Sockeye account under an allocation.** Your supervisor (or the client, if their lab has the allocation) emails arc.support@ubc.ca with your CWL, UBC email, full name and their allocation code.
- **Off campus, connect to UBC myVPN first.** Logging in uses your CWL password and two-factor authentication.

## 1. Log in and find your allocation code

```bash
ssh <cwl>@sockeye.arc.ubc.ca
sacctmgr show associations user=$USER format=account%30
```

The second command lists the accounts you can charge, e.g. `st-abcdef-1` and `st-abcdef-1-gpu`. Your allocation code is the one without `-gpu`.

## 2. Put the code on Sockeye

On Sockeye, clone the repository into your scratch folder. It's 3.3 GB because it includes the images, so this takes a few minutes.

```bash
mkdir -p /scratch/<alloc>/$USER && cd /scratch/<alloc>/$USER
git clone https://github.com/piyush-1903/UBC_LDD.git
```

If `training/` and `sockeye/` aren't in the GitHub repository yet, copy them up from your laptop. Run this in PowerShell or Terminal on your laptop, from the folder with the zip:

```bash
scp UBC_LDD_sockeye.zip <cwl>@dtn.sockeye.arc.ubc.ca:/scratch/<alloc>/<cwl>/
```

`dtn` is Sockeye's data transfer node, meant for moving files. Then, back on Sockeye:

```bash
cd /scratch/<alloc>/$USER/UBC_LDD
unzip -o ../UBC_LDD_sockeye.zip
```

Last, put your allocation code in `sockeye/config.sh`. It's the only line you need to edit (Ctrl+O saves, Ctrl+X quits):

```bash
nano sockeye/config.sh        # change st-CHANGEME-1 to your code
```

## 3. One-time setup (login node, about 10 minutes)

```bash
bash sockeye/setup_env.sh
```

This installs `uv` (a Python package manager), creates a Python 3.12 environment in project storage, installs PyTorch 2.14 built for the V100s plus the other packages, and downloads the ImageNet starting weights. Run it on the login node, because compute nodes have no internet.

## 4. Test a GPU job (2 minutes)

Always run from the repository folder (`/scratch/<alloc>/$USER/UBC_LDD`), because the scripts use paths relative to it.

```bash
source sockeye/config.sh
sbatch --account=${ALLOC}-gpu sockeye/00_check_gpu.sh
squeue -u $USER            # PD = waiting in the queue, R = running; gone = finished
cat logs/lus-check-*.out   # once it has finished
```

The log should end with "Everything works", after showing the GPU's name and that PyTorch includes code for `sm_70` (the V100).

## 5. Run the whole pipeline

```bash
bash sockeye/submit_all.sh
```

This submits three jobs, each waiting for the one before it to succeed:

| Job | Runs on | What it does |
|---|---|---|
| `lus-prep` | CPU | Resizes the 21,673 stills once and writes the patient folds |
| `lus-train` | 5 GPUs | Array job: one task per fold, each training and testing one model |
| `lus-eval` | CPU | Scores all folds against the DHF 1 targets and checks the Grad-CAM maps |

Once a GPU is free, each fold should take a few minutes, compared with about 6.5 minutes on a 2-core CPU. Waiting in the queue often takes longer than the training itself.

## 6. Check progress and read the results

```bash
squeue -u $USER                          # your waiting and running jobs
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS   # finished jobs too
tail -f logs/lus-train-<jobid>_0.out     # follow fold 0 live (Ctrl+C to stop)
cat runs/efficientnet_b0/results/metrics.md
```

`scancel <jobid>` cancels a job. `seff <jobid>` (if installed) shows how much of the requested CPU and memory a finished job actually used, which helps you ask for less next time.

## 7. Copy results to your laptop

Run this on your laptop:

```bash
scp -r <cwl>@dtn.sockeye.arc.ubc.ca:/scratch/<alloc>/<cwl>/UBC_LDD/runs/efficientnet_b0/results ./results_sockeye
```

Scratch is temporary, so keep anything you need on your laptop or in project storage.

## Things to try

Each run gets its own folder under `runs/`, so experiments don't overwrite each other.

```bash
# Another DHF 3 candidate model, same data, folds and scoring:
MODEL=mobilenetv2_100 bash sockeye/submit_all.sh

# Train every layer for longer (cheap on a GPU, slow on a CPU):
RUN=effnet_unfrozen EXTRA="--freeze 0 --epochs 15" bash sockeye/submit_all.sh
```

Then compare the `metrics.md` files. Every `train.py` option works in `EXTRA` (run `python training/train.py --help` to see them). For ResNet-50, first run `$PY training/download_weights.py resnet50` on the login node.

## Repeated runs and the model comparison (DHF 3.4)

One cross-validation run on 159 patients is noisy: the laptop and Sockeye runs of the same model differed by up to 0.07 in macro-F1. `submit_repeats.sh` runs each model several times, each with a different random split of the patients and a different training seed. It also runs the Katumba external test for every run, then averages everything into one table:

```bash
bash sockeye/submit_repeats.sh
```

By default this covers EfficientNet-B0, MobileNetV2 and ResNet-50 × seeds 1, 2 and 3, training every layer (`--freeze 0`) so all three models are treated the same. That's 54 GPU jobs of a few minutes each, roughly 1 to 2 GPU-hours. They wait their turn on the shared allocation. When the last job finishes:

```bash
cat runs/summary/comparison.md
```

The table lists each DHF 1.5 criterion (E1 to E5, with their weights) and R04 and R12, as mean ± standard deviation per model. Those are the measured values for the weighted decision matrix. A model only beats another if the gap is bigger than the spread.

Smaller or different versions:

```bash
MODELS="efficientnet_b0" SEEDS="1 2 3 4 5" bash sockeye/submit_repeats.sh      # one model, 5 repeats
MODELS="efficientnet_b0 mobilenetv2_100" EXTRA="--freeze 3" TAG=frozen bash sockeye/submit_repeats.sh
```

`TAG` keeps a variant's runs and summary separate (`runs/summary/comparison_frozen.md`). To rebuild a summary by hand from finished runs:

```bash
$PY training/summarize_runs.py --name my_table 'efficientnet_b0_s*' 'mobilenetv2_100_s*'
```

Two notes on the numbers. E4 is a proxy: the share of heatmap peaks that land on the ultrasound image rather than the padding. E5 is timed on a Sockeye CPU node limited to 2 threads, which is fine for comparing models. Confirm the final model on the laptop you'll present from with `python training/infer.py --weights <model.pt> --benchmark 200`.

## An interactive GPU session (for trying things by hand)

Instead of a batch script, you can ask Slurm for a GPU and get a shell on that node:

```bash
salloc --account=${ALLOC}-gpu --time=00:30:00 --cpus-per-task=6 --mem=32G --gpus-per-node=1
# when it starts, you're on a GPU node:
nvidia-smi
$PY training/train.py --fold 0 --epochs 1 --workers 5 --out runs/scratch_test/fold0
exit                        # give the GPU back
```

The clock keeps running while you think, so use this for short tests and batch jobs for real runs.

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `Invalid account or account/partition combination` | Wrong code, or a GPU job without `-gpu` on the end (or a CPU job with it). Check with `sacctmgr` (step 1). |
| A job sits at `PD` for a long time | The GPUs are busy. `squeue -u $USER` shows the reason in the last column. Shorter `--time` limits often start sooner. |
| No log file appears | The `logs/` folder didn't exist when the job started. Run `mkdir -p logs` and resubmit. |
| `/bin/bash^M: bad interpreter` | The scripts were saved with Windows line endings. Fix with `sed -i 's/\r$//' sockeye/*.sh`. |
| `no kernel image is available for execution on the device` | PyTorch is too new for the V100s. Delete the environment folder (`$VENV`) and rerun `setup_env.sh`, which pins PyTorch 2.14. |
| `CUDA out of memory` | Lower `--batch-size` with `EXTRA`. This shouldn't happen with these models on a V100. |
| `Read-only file system` | Something tried to write into `/arc/project` from a job. Keep the repository in scratch. |
| Job killed for time or memory | Raise `--time` or `--mem` in that script's `#SBATCH` lines. `sacct` shows `TIMEOUT` or `OUT_OF_MEMORY`. |
