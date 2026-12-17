#!/usr/bin/env bash
# Slurm job for the UIN HPC node (partition l40s: 2x L40S, 128 CPUs, 500 GB, 3-day limit).
# Runs scr/colab_closed_loop.sh twice in parallel, one policy server per GPU, each with its own
# half of the checkpoints. Everything is resumable: if the job hits the time limit, sbatch it again.
#
# Once, on the login node (it has internet; this installs openpi, the LIBERO venv and LangGap):
#   SETUP_ONLY=1 BENCHMARK=langgap bash scr/hpc_closed_loop.sbatch
# Then:
#   sbatch scr/hpc_closed_loop.sbatch                 # LangGap, all 9 checkpoints
#   squeue -u $USER ; tail -f $ROOT/logs/gpu0.log     # watch it
#
#SBATCH --job-name=grandpa-cl
#SBATCH --partition=l40s
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

ROOT=${ROOT:-/virtiofs/work/$USER/grandpa}               # everything lives here (code, venvs, results)
export GRANDPA=${GRANDPA:-$ROOT/GRANDPA}                 # this repo (only scr/ is needed)
export OPENPI=${OPENPI:-$ROOT/openpi}
export LANGGAP=${LANGGAP:-$ROOT/langgap}
export MERGED=${MERGED:-$ROOT/grandpa_merged}             # the merged *.tar copied from Drive
export OUT=${OUT:-$ROOT/grandpa_closed_loop}               # copy back to Drive with rclone when done
export BENCHMARK=${BENCHMARK:-langgap}
export LANGGAP_TYPE=${LANGGAP_TYPE:-all}
export N_CLIENTS=${N_CLIENTS:-12}                          # clients per GPU (each one is a MuJoCo process)
# keep caches off the (small) home directory
export UV_CACHE_DIR=${UV_CACHE_DIR:-$ROOT/cache/uv}
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$ROOT/cache/openpi}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$ROOT/cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$ROOT/cache/uv-python}   # the Python 3.8 uv downloads
mkdir -p "$ROOT/logs" "$OUT" "$UV_CACHE_DIR" "$OPENPI_DATA_HOME"
RUNNER="$GRANDPA/scr/colab_closed_loop.sh"

if [ "${SETUP_ONLY:-0}" = 1 ]; then
  SETUP_ONLY=1 LOG_DIR="$ROOT/logs" WORK="$ROOT/work0" bash "$RUNNER"
  exit 0
fi

# Same priority order as Colab, split so both GPUs get a similar load (alpha 0 is short: 10 trials).
CKPTS_GPU0=${CKPTS_GPU0:-"pi05_libero:1.00 pi05_libero:0.95 pi05_libero:0.90 pi05_libero:0.80 pi05_libero:0.00"}
CKPTS_GPU1=${CKPTS_GPU1:-"pi0_libero:1.00 pi0_libero:0.95 pi0_libero:0.90 pi0_libero:0.00"}
SCRATCH=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/grandpa_$$       # extracted checkpoints (node-local if possible)

echo "=== $(date) job ${SLURM_JOB_ID:-local} on $(hostname): $BENCHMARK, $N_CLIENTS clients per GPU"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# setup checks once, before the two runners start (fast when installed; fails early if not)
SETUP_ONLY=1 LOG_DIR="$ROOT/logs" WORK="$SCRATCH/work0" bash "$RUNNER" > "$ROOT/logs/setup.log" 2>&1 \
  || { echo "setup failed, see $ROOT/logs/setup.log" >&2; tail -20 "$ROOT/logs/setup.log" >&2; exit 1; }
pids=()
run_gpu() {       # $1 = GPU index, $2 = checkpoints
  CUDA_VISIBLE_DEVICES=$1 PORT=$((8000 + $1)) CKPTS="$2" WORK="$SCRATCH/work$1" LOG_DIR="$ROOT/logs" \
    bash "$RUNNER" > "$ROOT/logs/gpu$1.log" 2>&1
}
run_gpu 0 "$CKPTS_GPU0" & pids+=($!)
sleep 30
run_gpu 1 "$CKPTS_GPU1" & pids+=($!)
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
rm -rf "$SCRATCH"
echo "=== $(date) job done (status $status); per-GPU logs: $ROOT/logs/gpu0.log gpu1.log"
exit $status
