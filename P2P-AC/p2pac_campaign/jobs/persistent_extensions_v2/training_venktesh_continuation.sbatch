#!/bin/bash
#SBATCH --job-name=p2pac-v2-venktesh_continuation
#SBATCH --account=naiss2026-3-607-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=100G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-0%1
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_UnitreeGo2_extensions_v2/P2P-AC/p2pac_campaign/logs/persistent_extensions_v2/venktesh/continuation/%A_%a.out
#SBATCH --error=/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_UnitreeGo2_extensions_v2/P2P-AC/p2pac_campaign/logs/persistent_extensions_v2/venktesh/continuation/%A_%a.err

set -euo pipefail

ORIGINAL="/nobackup/proj/disk/naiss2024-22-1645/personal/mohsena/P2P-AC_UnitreeGo2/P2P-AC"
CAMPAIGN="/nobackup/proj/disk/naiss2026-3-292/personal/mohsena/P2P-AC_UnitreeGo2_extensions_v2/P2P-AC"

cd "$CAMPAIGN"

EXPECTED_COMMIT="${P2PAC_EXPECTED_COMMIT:?Missing expected Git commit}"
ACTUAL_COMMIT="$(git rev-parse HEAD)"

if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
    echo "ERROR: Unexpected Git revision: $ACTUAL_COMMIT" >&2
    exit 1
fi

if ! git diff --quiet HEAD --; then
    echo "ERROR: Modified tracked files in HPC worktree" >&2
    exit 1
fi

export ISAACSIM_SIF="$(
    source "$ORIGINAL/scripts/container.sh"
    printf '%s' "$ISAACSIM_SIF"
)"

export P2PAC_PIPBASE="$HOME/.p2pac_pipbase/aarch64"

source scripts/container.sh

echo "========== P2P-AC CAMPAIGN =========="
echo "Resource: venktesh"
echo "Account: naiss2026-3-607-gpu"
echo "Job: $SLURM_JOB_ID"
echo "Group: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "Architecture: $(uname -m)"
echo "Git commit: $(git rev-parse HEAD)"
echo "Container: $ISAACSIM_SIF"
echo "Started: $(date -Is)"

nvidia-smi

exec bash p2pac_campaign/jobs/persistent_extensions_v2/run_group_v2.sh \
    p2pac_campaign/jobs/persistent_extensions_v2/training_venktesh_continuation.txt \
    "$SLURM_ARRAY_TASK_ID" 3 60
