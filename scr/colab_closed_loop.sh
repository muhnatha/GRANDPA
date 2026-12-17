#!/usr/bin/env bash
# Closed-loop rollouts for merged checkpoints: Colab (over `colab ssh`) by default, or any Linux GPU
# machine by overriding the paths (scr/hpc_closed_loop.sbatch does that for the Slurm L40S node).
# On Colab, run inside tmux so it survives an SSH disconnect:
#   tmux new -s cl
#   bash /content/GRANDPA/scr/colab_closed_loop.sh 2>&1 | tee -a /content/cl.log
#
# Pilot (alpha 1 pi0.5, libero_spatial, 10 tasks x 5, 2 clients):
#   CKPTS="pi05_libero:1.00" SUITES=libero_spatial TRIALS=5 N_CLIENTS=2 \
#   OUT=/content/drive/MyDrive/grandpa_closed_loop_pilot/n2 bash /content/GRANDPA/scr/colab_closed_loop.sh
#
# LangGap: clones LangGap at LANGGAP_REF, builds the task list, results in <OUT>/<tag>/langgap.
#   BENCHMARK=langgap LANGGAP_TYPE=all bash scr/colab_closed_loop.sh
# SETUP_ONLY=1 only installs (no GPU needed; e.g. on a cluster login node).
#
# Safe to rerun: installs, finished checkpoints and finished episodes are skipped.
# On Colab, flush Drive before stopping: drive.flush_and_unmount() from the notebook kernel.
set -euo pipefail

OPENPI=${OPENPI:-/content/openpi}
GRANDPA=${GRANDPA:-/content/GRANDPA}
MERGED=${MERGED:-/content/drive/MyDrive/grandpa_merged}
OUT=${OUT:-/content/drive/MyDrive/grandpa_closed_loop}
WORK=${WORK:-/content/cl_ckpt}                       # local scratch for the extracted checkpoint
LOG_DIR=${LOG_DIR:-/content}                         # server / client logs
SETUP_ONLY=${SETUP_ONLY:-0}
# config:alpha_l[:alpha_v] (alpha_v defaults to 1.00), most important first
CKPTS=${CKPTS:-"pi05_libero:1.00 pi0_libero:1.00 pi05_libero:0.95 pi0_libero:0.95 pi05_libero:0.90 pi0_libero:0.90 pi05_libero:0.80 pi05_libero:0.00 pi0_libero:0.00"}
BENCHMARK=${BENCHMARK:-libero}                       # libero | langgap | manifest (own TASKS_JSON)
TASKS_JSON=${TASKS_JSON:-}                           # task list for BENCHMARK=manifest
LANGGAP=${LANGGAP:-$(dirname "$OPENPI")/langgap}     # LangGap checkout (BENCHMARK=langgap)
LANGGAP_REF=${LANGGAP_REF:-bbefe72}                  # pinned commit, so the task list never moves
LANGGAP_TYPE=${LANGGAP_TYPE:-all}                    # all (40 original + 59 extended) | original | extended
RESULT_NAME=${RESULT_NAME:-$BENCHMARK}               # results go to $OUT/<config>_al<alpha>/$RESULT_NAME
SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}
TRIALS=${TRIALS:-50}
TRIALS_ALPHA0=${TRIALS_ALPHA0:-10}                   # alpha 0 fails -> max-length episodes; start small
N_CLIENTS=${N_CLIENTS:-4}
PORT=${PORT:-8000}
VIDEO_EVERY=${VIDEO_EVERY:-25}                       # videos for ep 0, 25, ... of every task
PROGRESS_EVERY=${PROGRESS_EVERY:-60}                 # seconds between progress blocks

LIBERO_VENV=$OPENPI/examples/libero/.venv
LPY=$LIBERO_VENV/bin/python

echo "=== $(date) start on $(hostname)"
case "$OUT$MERGED" in
  */content/drive/*) [ -d /content/drive/MyDrive ] || { echo "Drive not mounted. On your Mac run: colab drivemount -s cl" >&2; exit 1; } ;;
esac
export PATH="$HOME/.local/bin:$PATH"                 # uv from `pip install --user` on a cluster
ensure_uv() { command -v uv >/dev/null || pip install -q uv 2>/dev/null || pip install -q --user uv; }

# --- openpi (policy server) -------------------------------------------------------------------
if [ ! -x "$OPENPI/.venv/bin/python" ]; then
  echo "=== $(date) installing openpi"
  [ -d "$OPENPI" ] || git clone https://github.com/Physical-Intelligence/openpi.git "$OPENPI"
  ensure_uv
  # uv sync alone is enough. Do NOT add `uv pip install -e .` (Colab sets UV_SYSTEM_PYTHON=true).
  (cd "$OPENPI" && GIT_LFS_SKIP_SMUDGE=1 uv sync)
fi
PY="$OPENPI/.venv/bin/python"
# the policy server downloads the PaliGemma tokenizer on first start; fetch it now (no-op when cached)
"$PY" -c "from openpi.shared import download; print('tokenizer:', download.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token': 'anon'}))"

# --- LIBERO client venv (Python 3.8), per openpi examples/libero/README.md ---------------------
if [ ! -f "$OPENPI/third_party/libero/setup.py" ]; then
  echo "=== $(date) fetching the LIBERO submodule"
  (cd "$OPENPI" && git submodule update --init --recursive third_party/libero)
fi
# libero needs third_party/libero on PYTHONPATH, otherwise a good venv looks broken and is rebuilt
if [ ! -x "$LPY" ] || ! PYTHONPATH="$OPENPI/third_party/libero" "$LPY" -c "import libero, robosuite, openpi_client" 2>/dev/null; then
  echo "=== $(date) installing the LIBERO client venv"
  ensure_uv
  rm -rf "$LIBERO_VENV"     # a half-finished venv from a dead session: start clean
  (cd "$OPENPI" && uv venv --python 3.8 "$LIBERO_VENV" \
    && uv pip sync --python "$LPY" examples/libero/requirements.txt third_party/libero/requirements.txt \
         --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match \
    && uv pip install --python "$LPY" -e packages/openpi-client -e third_party/libero)
fi
# headless MuJoCo rendering needs the EGL/GL user-space libraries
if ! ldconfig -p | grep -q "libEGL.so.1"; then
  if [ "$(id -u)" = 0 ]; then
    apt-get -qq update && apt-get -qq install -y libegl1 libgl1 libglvnd0 >/dev/null
  else
    echo "WARNING: libEGL.so.1 not found by ldconfig; headless rendering may fail (ask the admins for libglvnd/libEGL)" >&2
  fi
fi
# LIBERO asks questions on stdin the first time it is imported unless this file exists
LIBERO_ROOT=$OPENPI/third_party/libero/libero/libero
mkdir -p ~/.libero
cat > ~/.libero/config.yaml <<EOF
benchmark_root: $LIBERO_ROOT
bddl_files: $LIBERO_ROOT/bddl_files
init_states: $LIBERO_ROOT/init_files
datasets: $LIBERO_ROOT/../datasets
assets: $LIBERO_ROOT/assets
EOF
export PYTHONPATH="${PYTHONPATH:-}:$OPENPI/third_party/libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
"$LPY" -c "import libero.libero.envs, openpi_client; print('LIBERO client ok')"

# --- LangGap task list -------------------------------------------------------------------------
if [ "$BENCHMARK" = "langgap" ]; then
  if [ ! -d "$LANGGAP/.git" ]; then
    echo "=== $(date) cloning LangGap"
    git clone -q https://github.com/YC11Hou/langgap.git "$LANGGAP"
  fi
  (cd "$LANGGAP" && { git cat-file -e "$LANGGAP_REF^{commit}" 2>/dev/null || git fetch -q origin; } \
     && { [ "$(git rev-parse HEAD)" = "$(git rev-parse "$LANGGAP_REF^{commit}")" ] \
          || git -c advice.detachedHead=false checkout -q "$LANGGAP_REF"; })
  TASKS_JSON=${TASKS_JSON:-$LANGGAP/grandpa_tasks_${LANGGAP_TYPE}.json}
  "$LPY" "$GRANDPA/scr/langgap_manifest.py" --langgap "$LANGGAP" --out "$TASKS_JSON" --type "$LANGGAP_TYPE"
fi
[ "$SETUP_ONLY" = 1 ] && { echo "=== $(date) setup done"; exit 0; }

"$PY" -c "import jax; d = jax.devices(); print('devices:', d); assert d[0].platform == 'gpu', 'no GPU'"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "vCPUs: $(nproc)"; df -h "$(dirname "$WORK")" | tail -1 || true    # /content exists only on Colab

# --- task arguments ------------------------------------------------------------------------------
if [ "$BENCHMARK" = "libero" ]; then
  # shellcheck disable=SC2206  # SUITES is intentionally word-split
  TASK_ARGS=(--benchmark libero --suites $SUITES)
  # shellcheck disable=SC2206
  PROG_TASKS=(--suites $SUITES)
else
  [ -s "$TASKS_JSON" ] || { echo "BENCHMARK=$BENCHMARK needs TASKS_JSON" >&2; exit 1; }
  TASK_ARGS=(--benchmark manifest --tasks-json "$TASKS_JSON")
  PROG_TASKS=(--tasks-json "$TASKS_JSON")
fi
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPU_NAME="$GPU_NAME (GPU $CUDA_VISIBLE_DEVICES)"
# shellcheck disable=SC2086
N_CKPTS=$(echo $CKPTS | wc -w | tr -d ' ')

SERVER_PID=""
pids=()
cleanup() {               # Ctrl-C / error: don't leave clients or the server holding the GPU
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  stop_server
}
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap cleanup EXIT

cd "$GRANDPA"
k=0
for item in $CKPTS; do
  k=$((k + 1))
  # item = config:alpha_l[:alpha_v]; alpha_v (vision encoder) defaults to 1.00
  cfg=${item%%:*}; rest=${item#*:}; alpha=${rest%%:*}; av=1.00
  [ "$rest" != "$alpha" ] && av=${rest#*:}
  tag="${cfg}_al${alpha}"
  [ "$av" != "1.00" ] && tag="${tag}_av${av}"        # language-only tags (and their results) unchanged
  name="${cfg}_al${alpha}_av${av}"                    # merged tar / checkpoint dir name
  tar="$MERGED/$name.tar"
  res="$OUT/$tag/$RESULT_NAME"
  trials=$TRIALS
  if [ "$alpha" = "0.00" ] || [ "$av" = "0.00" ]; then trials=$TRIALS_ALPHA0; fi
  COMMON=("${TASK_ARGS[@]}" --trials "$trials" --out-dir "$res" --tag "$tag" --port "$PORT")
  PROG=("${PROG_TASKS[@]}" --trials "$trials" --out-dir "$res" --tag "$tag" --ckpt "$k/$N_CKPTS")

  left=$("$LPY" scr/closed_loop_eval.py "${COMMON[@]}" --count-only | tail -1)
  if [ "$left" = "0" ]; then echo "=== [$k/$N_CKPTS] $tag: all $trials trials done, skipping"; continue; fi
  [ -f "$tar" ] || { echo "missing $tar" >&2; exit 1; }
  echo
  echo "=================================================================================="
  echo "=== $(date)  checkpoint $k/$N_CKPTS: $tag on $BENCHMARK ($GPU_NAME)"
  echo "===   model config $cfg, language alpha $alpha, vision alpha $av, $trials trials/task, $left episodes to run"
  echo "=================================================================================="
  "$LPY" scr/closed_loop_progress.py "${PROG[@]}" --final || true

  rm -rf "$WORK"; mkdir -p "$WORK"
  tar -xf "$tar" -C "$WORK"
  ckpt="$WORK/$name"
  [ -d "$ckpt/params" ] && [ -d "$ckpt/assets" ] || { echo "unexpected tar layout in $tar" >&2; ls "$WORK" >&2; exit 1; }

  echo "=== $(date) $tag: starting the policy server"
  (cd "$OPENPI" && exec "$PY" scripts/serve_policy.py --env LIBERO --port "$PORT" \
      policy:checkpoint --policy.config "$cfg" --policy.dir "$ckpt") > "$LOG_DIR/server_${tag}.log" 2>&1 &
  SERVER_PID=$!
  for n in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null && break
    [ $((n % 6)) = 0 ] && echo "    loading the model... $((n * 5)) s"
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "server died:" >&2; tail -30 "$LOG_DIR/server_${tag}.log" >&2; exit 1; }
    sleep 5
  done
  curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null || { echo "server not up after 15 min" >&2; exit 1; }
  echo "=== $(date) $tag: server up, $N_CLIENTS clients (logs: $LOG_DIR/client_${tag}_*.log)"
  videos="$res/videos"                 # on Drive, next to the results
  mkdir -p "$videos"

  pids=()
  for i in $(seq 0 $((N_CLIENTS - 1))); do
    "$LPY" scr/closed_loop_eval.py "${COMMON[@]}" --shard "$i" --num-shards "$N_CLIENTS" \
        --video-dir "$videos" --video-every "$VIDEO_EVERY" \
        > "$LOG_DIR/client_${tag}_${i}.log" 2>&1 &
    pids+=($!)
  done
  # progress block every PROGRESS_EVERY seconds until all clients exit
  start=$(date +%s)
  while :; do
    alive=0
    for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    for _ in $(seq 1 $((PROGRESS_EVERY / 5))); do
      sleep 5
      alive=0
      for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
      [ "$alive" = 0 ] && break
    done
    "$LPY" scr/closed_loop_progress.py "${PROG[@]}" --since "$start" --clients "$N_CLIENTS" || true
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  pids=()
  stop_server
  rm -rf "$WORK"

  left=$("$LPY" scr/closed_loop_eval.py "${COMMON[@]}" --count-only | tail -1)
  echo "=== $(date) $tag finished this run:"
  "$LPY" scr/closed_loop_progress.py "${PROG[@]}" --final || true
  if [ "$failed" = 1 ] || [ "$left" != "0" ]; then
    echo "=== $(date) $tag: $left episodes still missing (client logs: $LOG_DIR/client_${tag}_*.log); rerun to resume" >&2
    exit 1
  fi
  echo "=== $(date) $tag done"
done

echo "=== $(date) CLOSED LOOP JOB DONE"
