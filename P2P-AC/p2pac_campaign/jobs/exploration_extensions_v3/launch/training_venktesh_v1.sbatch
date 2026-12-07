#!/bin/bash
#SBATCH --job-name=p2pac-v3-venktesh-v1
#SBATCH --account=naiss2026-3-607-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=100G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-2%2
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_exploration_v3_v1/P2P-AC/p2pac_campaign/logs/exploration_extensions_v3/venktesh/v1/%A_%a.out
#SBATCH --error=/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_exploration_v3_v1/P2P-AC/p2pac_campaign/logs/exploration_extensions_v3/venktesh/v1/%A_%a.err

set -euo pipefail

cd /nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_exploration_v3_v1/P2P-AC

[[ "$(uname -m)" == "aarch64" ]] || {
    echo "ERROR: Unexpected compute architecture" >&2
    exit 1
}

TASK="${SLURM_ARRAY_TASK_ID:?Missing array task}"

python3 -B p2pac_campaign/jobs/exploration_extensions_v3/batch/verify_runtime.py '{"allowed_tracked_changes": {"P2P-AC/p2pac/config.py": "cc31e68b2bb0acf69998beac465297ed62357a5a174cf9700416fdf503aec396", "P2P-AC/p2pac/runtime/callbacks.py": "12ab89009794008f8e7ba575cc40f899a7233e0fa8b669111c04d7c9d7c86055"}, "campaign_files": {"p2pac_campaign/jobs/exploration_extensions_v3/allocation/training_venktesh_v1.txt": "7919b960e0be3ecf24345e93c577088c5469cad0a8eb9c45d13962549da8c82b", "p2pac_campaign/jobs/exploration_extensions_v3/batch/verify_runtime.py": "8be5ca5f1031c2231306439116e75fbea7e7ce334ab2058eadf2ef9f5ec27622", "p2pac_campaign/jobs/exploration_extensions_v3/operational/run_group_v2.py": "1aa12674f71fa6792ce83d5be842aef2e445d4badd4df751c0e4ed378043fd56", "p2pac_campaign/jobs/exploration_extensions_v3/run_manifest.json": "4ac504264496adec98bd20a20cea25140dbe6eae2827ce503a758cff1d789aaa"}, "command_file": "p2pac_campaign/jobs/exploration_extensions_v3/allocation/training_venktesh_v1.txt", "group_count": 3, "learner_count": 9, "scientific_revision": "ebde20a53addd81572b38d0364578b89ac2da3f7", "worktree": "/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_exploration_v3_v1/P2P-AC"}' "$TASK"

export ISAACSIM_SIF=/nobackup/proj/disk/naiss2024-22-1645/personal/mohsena/P2P-AC_UnitreeGo2/P2P-AC/container/isaac-sim-5.1.0-aarch64.sif
export P2PAC_PIPBASE="$HOME/.p2pac_pipbase/aarch64"
# Prefer node-local scratch for temporary simulator caches.
V3_LOCAL_CACHE="/scratch/local/${USER}/p2pac_isaac_cache/v3"

if [[ -d /scratch/local && -w /scratch/local ]] \
    && mkdir -p "$V3_LOCAL_CACHE" \
    && [[ -w "$V3_LOCAL_CACHE" ]]; then

    export P2PAC_CACHE_ROOT="$V3_LOCAL_CACHE"

else

    export P2PAC_CACHE_ROOT="$PWD/.isaac_cache"

fi

echo "Selected Isaac Sim cache: $P2PAC_CACHE_ROOT"


[[ -r "$ISAACSIM_SIF" && -s "$ISAACSIM_SIF" ]] || {
    echo "ERROR: Isaac Sim container unavailable" >&2
    exit 1
}

[[ -d "$P2PAC_PIPBASE/lib/python3.11/site-packages" ]] || {
    echo "ERROR: Python overlay unavailable" >&2
    exit 1
}

[[ -d third_party/IsaacLab/source ]] || {
    echo "ERROR: IsaacLab source unavailable" >&2
    exit 1
}

source scripts/container.sh
declare -F p2pac_run >/dev/null

echo "========== P2P-AC V3 CAMPAIGN =========="
echo "Resource: venktesh"
echo "Scientific generation: v1"
echo "Job: $SLURM_JOB_ID"
echo "Array task: $TASK"
echo "Node: $(hostname)"
echo "Architecture: $(uname -m)"
echo "Scientific revision: $(git rev-parse HEAD)"
echo "Container: $ISAACSIM_SIF"
echo "Python overlay: $P2PAC_PIPBASE"
echo "Started: $(date -Is)"

nvidia-smi

echo "========== V3 CONTAINER STARTUP CHECK =========="
p2pac_run python -c '
import sys
import torch
import stable_baselines3

print("Container Python:", sys.version)
print("PyTorch version:", torch.__version__)
print("SB3 version:", stable_baselines3.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable inside Isaac Sim container")

device = torch.device("cuda:0")

x = torch.ones(8, device=device)

result = float(x.sum().item())

torch.cuda.synchronize()

if result != 8.0:
    raise RuntimeError("CUDA tensor computation failed")

print("Visible CUDA devices:", torch.cuda.device_count())
print("CUDA device:", torch.cuda.get_device_name(device))
print("CUDA tensor computation: VERIFIED")
'
echo "V3 container startup check: PASSED"

exec python3 -B p2pac_campaign/jobs/exploration_extensions_v3/operational/run_group_v2.py p2pac_campaign/jobs/exploration_extensions_v3/allocation/training_venktesh_v1.txt "$TASK" 3 60
