#!/bin/bash -l
#SBATCH --job-name=p2pac-v2-kamiak_independent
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
#SBATCH --output=/data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC_extensions_v2/P2P-AC/p2pac_campaign/logs/persistent_extensions_v2/kamiak/independent/%A_%a.out
#SBATCH --error=/data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC_extensions_v2/P2P-AC/p2pac_campaign/logs/persistent_extensions_v2/kamiak/independent/%A_%a.err

set -euo pipefail

module load StdEnv apptainer/1.3.4

ORIGINAL="/data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC/P2P-AC"
CAMPAIGN="/data/lab/hosseinzadeh/personal/mohsen.amiri/P2P-AC_extensions_v2/P2P-AC"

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

export P2PAC_PIPBASE="$HOME/.p2pac_pipbase/x86_64"
export P2PAC_CACHE_ROOT="$HOME/.cache/p2pac-isaac"

source scripts/container.sh

echo "========== P2P-AC CAMPAIGN =========="
echo "Resource: Kamiak"
echo "Job: $SLURM_JOB_ID"
echo "Group: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "Architecture: $(uname -m)"
echo "Git commit: $(git rev-parse HEAD)"
echo "Container: $ISAACSIM_SIF"
echo "Started: $(date -Is)"

nvidia-smi

exec bash p2pac_campaign/jobs/persistent_extensions_v2/run_group_v2.sh \
    p2pac_campaign/jobs/persistent_extensions_v2/training_kamiak_independent.txt \
    "$SLURM_ARRAY_TASK_ID" 3 60
