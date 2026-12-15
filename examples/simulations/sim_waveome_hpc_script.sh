#!/bin/sh

# One-time setup (login node, from examples/simulations). The environment is
# in the lab's shared space so anyone in the group can rerun the sweep, and
# requirements-pegasus.txt pins every dependency to the version it was built
# with. The library itself is installed as a snapshot of this checkout, not an
# editable link, so library edits cannot reach a sweep that is already
# running; re-run the last line after every pull that changes waveome/. (If
# it fails with Permission denied under build/, a stale build/ from an
# earlier install is in the way; it is git-ignored and safe to remove.)
#   module load gcc/12.2.0 python3/3.10.11
#   umask 022
#   python3 -m venv /GWSPH/groups/rahlab/venvs/waveome
#   . /GWSPH/groups/rahlab/venvs/waveome/bin/activate
#   pip install --upgrade pip
#   pip install -c requirements-pegasus.txt ../../. scikit-learn
#
# Submit the large cells (units * rate >= 1000) and the small cells
# separately, so each group can get its own resources (override any #SBATCH
# line below on the sbatch command line, e.g. -t or --mem). SLURM does not
# create the log directory, and a job whose log path does not exist fails
# with no output at all, so create it first:
#   . /GWSPH/groups/rahlab/venvs/waveome/bin/activate
#   mkdir -p logs
#   sbatch --array=1-$(python sim_waveome_hpc_run.py --size large --cells-per-task 1 --count-tasks) \
#       --cpus-per-task=12 --mem=64G \
#       --export=ALL,SIZE=large,CELLS_PER_TASK=1 sim_waveome_hpc_script.sh
#   sbatch --array=1-$(python sim_waveome_hpc_run.py --size small --cells-per-task 1 --count-tasks) \
#       --mem=24G --export=ALL,SIZE=small,CELLS_PER_TASK=1 sim_waveome_hpc_script.sh
# The largest cells (500 units x rate 16, large tasks 1-450) need more: at
# 64G with 12 CPUs, their permutation step ran out of memory after 19 h to
# 3 days. Give those tasks 8 CPUs and 90G (fewer parallel model copies, more
# memory each; every cpu node has at least 96 GB):
#   sbatch --array=1-450 --cpus-per-task=8 --mem=90G \
#       --export=ALL,SIZE=large,CELLS_PER_TASK=1 sim_waveome_hpc_script.sh
# and the rest of the large tasks with --array=451-<count> as above.
# One cell per task: a 6,400-observation cell takes ~3 days on 12 CPUs, so
# several per task would approach the 14-day limit.
# Array indices are capped by the cluster's MaxArraySize (see
# `scontrol show config | grep -i MaxArraySize`). TASK_OFFSET is added to
# every index, so a longer range goes in chunks: tasks 1001-2000 are
#   sbatch --array=1-1000 --export=ALL,SIZE=...,CELLS_PER_TASK=...,TASK_OFFSET=1000 ...
# Finished cells are skipped, so resubmitting the same command resumes.
# Each setting gets 50 replicates. To extend to more (say 75), add
# NUM_REPLICATES=75 to --export and --num-replicates 75 to the --count-tasks
# call: only the new replicates run, since each replicate's data come from
# its own seed. (The task-to-cell mapping depends on the count, so keep the
# two in step.)

# Specify output files
#SBATCH -o ./logs/sim_waveome_%A_%a.out
#SBATCH -e ./logs/sim_waveome_%A_%a.err
# A requeued job (e.g. after a node failure) reopens the same log; append
# rather than truncate so the earlier run's output survives
#SBATCH --open-mode=append

# One process per array task; each GPSearch fit runs its 4 outcomes in parallel
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4

# Default partition: 14-day limit, nodes with 96 GB+ (list: sinfo -o "%P %l %c %m")
#SBATCH -p cpu

# Time limit (14 days)
#SBATCH -t 14-00:00:00

# Array ID: given on the sbatch command line (see above)

# Debug check
# SBATCH -p large-gpu
# SBATCH -t 4:00:00
# SBATCH --array=5

# Specify memory (64Gb)
# Comment out for now: SBATCH --mem=64000
# This always errors as well: SBATCH --mem-per-cpu=4GB

# Modules to load
module purge
module load gcc/12.2.0
module load python3/3.10.11
# module --ignore_cache load "gcc/12.2.0"
# module --ignore_cache load "python3/3.10.11"

# Environment built once by the setup above
VENV=${VENV:-/GWSPH/groups/rahlab/venvs/waveome}
if [ ! -f "$VENV/bin/activate" ]; then
    echo "No environment at $VENV; run the one-time setup at the top of this script" >&2
    exit 1
fi
. "$VENV/bin/activate"

if [ -z "$SLURM_ARRAY_TASK_ID" ] || [ -z "$SIZE" ] || [ -z "$CELLS_PER_TASK" ]; then
    echo "Submit as an array with SIZE and CELLS_PER_TASK exported (see top of script)" >&2
    exit 1
fi

# One thread per Ray worker: the CPUs are already split across workers by
# --num-jobs (defaults to $SLURM_CPUS_PER_TASK)
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
# Write progress and stage times to the log as they happen, not at exit
export PYTHONUNBUFFERED=1
# Each task gets its own Ray directory. Ray defaults to /tmp/ray, shared by
# every task on the node, and tasks sharing it deleted each other's session
# files mid-run (FileNotFoundError under /tmp/ray/session_*). It goes on the
# node's local disk, /local: /tmp sits on the node's in-memory root
# filesystem (43G, shared with every job there), which filled up and killed
# tasks ("No space left on device"). /tmp only if /local is not writable.
RAY_BASE=/tmp
if [ -d /local ] && [ -w /local ]; then RAY_BASE=/local; fi
export RAY_TMPDIR=$RAY_BASE/ray_$SLURM_JOB_ID
mkdir -p "$RAY_TMPDIR"
echo "Ray temp dir: $RAY_TMPDIR"
trap 'rm -rf "$RAY_TMPDIR"' EXIT

TASK_ID=$((SLURM_ARRAY_TASK_ID + ${TASK_OFFSET:-0}))
python sim_waveome_hpc_run.py $TASK_ID --size $SIZE --cells-per-task $CELLS_PER_TASK \
    ${NUM_REPLICATES:+--num-replicates $NUM_REPLICATES}
