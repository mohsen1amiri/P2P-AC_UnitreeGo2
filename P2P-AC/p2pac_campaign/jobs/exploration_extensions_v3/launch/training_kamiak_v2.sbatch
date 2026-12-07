#!/bin/bash -l
#SBATCH --job-name=p2pac-v3-kamiak-v2
#SBATCH --account=hosseinzadeh
#SBATCH --partition=camas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=6-23:00:00
#SBATCH --array=0-2%2
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC_exploration_v3_v2/P2P-AC/p2pac_campaign/logs/exploration_extensions_v3/kamiak/v2/%A_%a.out
#SBATCH --error=/data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC_exploration_v3_v2/P2P-AC/p2pac_campaign/logs/exploration_extensions_v3/kamiak/v2/%A_%a.err

set -euo pipefail

module load StdEnv apptainer/1.3.4

cd /data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC_exploration_v3_v2/P2P-AC

[[ "$(uname -m)" == "x86_64" ]] || {
    echo "ERROR: Unexpected compute architecture" >&2
    exit 1
}

TASK="${SLURM_ARRAY_TASK_ID:?Missing array task}"

python3 -B p2pac_campaign/jobs/exploration_extensions_v3/batch/verify_runtime.py '{"allowed_tracked_changes": {}, "campaign_files": {"p2pac_campaign/jobs/exploration_extensions_v3/allocation/training_kamiak_v2.txt": "b1c5868dabecc9933ca8dfe8f964bbfbba57abdd214a8416ced76a1eac151c84", "p2pac_campaign/jobs/exploration_extensions_v3/batch/verify_runtime.py": "8be5ca5f1031c2231306439116e75fbea7e7ce334ab2058eadf2ef9f5ec27622", "p2pac_campaign/jobs/exploration_extensions_v3/operational/run_group_v2.py": "1aa12674f71fa6792ce83d5be842aef2e445d4badd4df751c0e4ed378043fd56", "p2pac_campaign/jobs/exploration_extensions_v3/run_manifest.json": "4ac504264496adec98bd20a20cea25140dbe6eae2827ce503a758cff1d789aaa"}, "command_file": "p2pac_campaign/jobs/exploration_extensions_v3/allocation/training_kamiak_v2.txt", "group_count": 3, "learner_count": 9, "scientific_revision": "90fcf596b5d79861ebf713f332d52d8fcc5c5caf", "worktree": "/data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC_exploration_v3_v2/P2P-AC"}' "$TASK"

export ISAACSIM_SIF=/data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC/P2P-AC/container/isaac-sim-5.1.0-x86_64.sif
export P2PAC_PIPBASE="$HOME/.p2pac_pipbase/x86_64"
export P2PAC_CACHE_ROOT="$HOME/.cache/p2pac-isaac"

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
echo "Resource: kamiak"
echo "Scientific generation: v2"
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

exec python3 -B p2pac_campaign/jobs/exploration_extensions_v3/operational/run_group_v2.py p2pac_campaign/jobs/exploration_extensions_v3/allocation/training_kamiak_v2.txt "$TASK" 3 60
