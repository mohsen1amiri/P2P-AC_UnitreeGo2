#!/bin/bash
#SBATCH --job-name=p2pac-v4-venktesh-independent
#SBATCH --account=naiss2026-3-607-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=100G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-5%2
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_ungated_ablations_v4/P2P-AC/p2pac_campaign/logs/ungated_ablations_v4/venktesh/independent/%A_%a.out
#SBATCH --error=/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_ungated_ablations_v4/P2P-AC/p2pac_campaign/logs/ungated_ablations_v4/venktesh/independent/%A_%a.err

set -euo pipefail

cd /nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_ungated_ablations_v4/P2P-AC

[[ "$(uname -m)" == "aarch64" ]] || {
    echo "ERROR: Unexpected compute architecture" >&2
    exit 1
}

TASK="${SLURM_ARRAY_TASK_ID:?Missing array task}"

python3 -B p2pac_campaign/jobs/ungated_ablations_v4/batch/verify_runtime.py '{"allowed_tracked_changes": {"P2P-AC/p2pac/algos/__init__.py": "888fe8148a082207d9517c39b06991de2439dd3eb86d4c73347a877575b379b0", "P2P-AC/p2pac/algos/buffers.py": "8d8409dfaae63637cd4635f06d4ab677d098387502723e015dff862ee7f05da6", "P2P-AC/p2pac/algos/p2p.py": "6bcb35d5d750e4c259fb683973bab26e936c0cb717469512b52dd139661c7302", "P2P-AC/p2pac/algos/schedule.py": "e519442217972b6e2c284487ea9a029bae3eaed3429ec1b77332ced484cbca30", "P2P-AC/p2pac/config.py": "9edcbca77118fb5b8455d8a816cb121c1f2e285ee962c9d3bb00f62f6063ff54", "P2P-AC/p2pac/runtime/forking.py": "d009d7c52409a91324083b893af0e75a8cbb088577f4630a99909de8ad66f6a6"}, "campaign_files": {"p2pac_campaign/jobs/ungated_ablations_v4/allocation/training_venktesh_independent.txt": "2979fc5166cc32beef52644f9f05c672d24dccd049b253c6e7f0bc46642fbb64", "p2pac_campaign/jobs/ungated_ablations_v4/batch/verify_runtime.py": "8be5ca5f1031c2231306439116e75fbea7e7ce334ab2058eadf2ef9f5ec27622", "p2pac_campaign/jobs/ungated_ablations_v4/operational/run_group_v2.py": "dc44db6f7f1a80fd9383f11a84f4a094e007f5e278cebb849f4a79d90db2118b", "p2pac_campaign/jobs/ungated_ablations_v4/run_manifest.json": "9fffa960d6a1aa97c31d022e65b2a2bd47debd70dadf45a31e405eb70ad34eac"}, "command_file": "p2pac_campaign/jobs/ungated_ablations_v4/allocation/training_venktesh_independent.txt", "group_count": 6, "learner_count": 18, "scientific_revision": "90fcf596b5d79861ebf713f332d52d8fcc5c5caf", "worktree": "/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_ungated_ablations_v4/P2P-AC"}' "$TASK"

export ISAACSIM_SIF=/nobackup/proj/disk/naiss2024-22-1645/personal/mohsena/P2P-AC_UnitreeGo2/P2P-AC/container/isaac-sim-5.1.0-aarch64.sif
export P2PAC_PIPBASE="$HOME/.p2pac_pipbase/aarch64"
# Prefer node-local scratch for temporary simulator caches.
V4_LOCAL_CACHE="/scratch/local/${USER}/p2pac_isaac_cache/v4"

if [[ -d /scratch/local && -w /scratch/local ]] \
    && mkdir -p "$V4_LOCAL_CACHE" \
    && [[ -w "$V4_LOCAL_CACHE" ]]; then

    export P2PAC_CACHE_ROOT="$V4_LOCAL_CACHE"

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

echo "========== P2P-AC V4 CAMPAIGN =========="
echo "Resource: venktesh"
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

echo "========== V4 CONTAINER STARTUP CHECK =========="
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
echo "V4 container startup check: PASSED"

exec python3 -B p2pac_campaign/jobs/ungated_ablations_v4/operational/run_group_v2.py p2pac_campaign/jobs/ungated_ablations_v4/allocation/training_venktesh_independent.txt "$TASK" 3 60
