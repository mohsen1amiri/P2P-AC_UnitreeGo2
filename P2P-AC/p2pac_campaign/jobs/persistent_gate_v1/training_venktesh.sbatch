#!/bin/bash
#SBATCH --job-name=p2pac-v1-venktesh
#SBATCH --account=naiss2026-3-607-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=100G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-4%2
#SBATCH --signal=B:USR1@900
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/nobackup/proj/disk/naiss2024-22-1645/personal/mohsena/P2P-AC_UnitreeGo2_gated_v1/P2P-AC/p2pac_campaign/logs/persistent_gate_v1/venktesh/%A_%a.out
#SBATCH --error=/nobackup/proj/disk/naiss2024-22-1645/personal/mohsena/P2P-AC_UnitreeGo2_gated_v1/P2P-AC/p2pac_campaign/logs/persistent_gate_v1/venktesh/%A_%a.err

set -euo pipefail

ORIGINAL="/nobackup/proj/disk/naiss2024-22-1645/personal/mohsena/P2P-AC_UnitreeGo2/P2P-AC"
CAMPAIGN="/nobackup/proj/disk/naiss2024-22-1645/personal/mohsena/P2P-AC_UnitreeGo2_gated_v1/P2P-AC"

cd "$CAMPAIGN"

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

exec bash p2pac_campaign/run_group.sh \
    p2pac_campaign/jobs/persistent_gate_v1/training_venktesh.txt \
    "$SLURM_ARRAY_TASK_ID" 3 60
