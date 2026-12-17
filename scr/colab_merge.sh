#!/usr/bin/env bash
# Runs on the Colab CPU (High-RAM) runtime. Installs openpi (once) and merges every
# (ALPHA_L x ALPHA_V) combination for pi0.5 and pi0, moving each .tar to Google Drive as it finishes.
#
#   nohup bash /content/GRANDPA/scr/colab_merge.sh > /content/merge.log 2>&1 &
#
# Vision-encoder grid (keep the VLA language backbone, merge only SigLIP):
#   ALPHA_L="1.0" ALPHA_V="0.8 0.5 0.2 0.0" bash /content/GRANDPA/scr/colab_merge.sh
#
# Safe to rerun: openpi is only installed if missing, and merges already in Drive are skipped.
set -euo pipefail

OPENPI=/content/openpi
GRANDPA=/content/GRANDPA
DRIVE_DIR=${DRIVE_DIR:-/content/drive/MyDrive/grandpa_merged}
LOCAL_OUT=/content/merged
# PaliGemma pt_224 JAX .npz from the gated Hugging Face repo (needs a token)
HF_REPO=google/paligemma-3b-pt-224-jax
HF_FILE=paligemma-3b-pt-224.npz
VLM_DIR=/content/paligemma
VLM=${VLM:-$VLM_DIR/$HF_FILE}
HF_TOKEN_FILE=${HF_TOKEN_FILE:-/content/.hf_token}  # uploaded with `colab upload`, never put on a command line
# loss-basin grid {0, 0.1, ..., 1} plus 0.95 from the main grid; 1.0 first so the baseline check can start early
ALPHA_L=${ALPHA_L:-"1.0 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95"}
# vision-encoder alphas (SigLIP, PaliGemma/img/...): 1 = keep the VLA's encoder, 0 = PaliGemma pt_224's
ALPHA_V=${ALPHA_V:-"1.0"}
CONFIGS=${CONFIGS:-"pi05_libero pi0_libero"}

echo "=== $(date) start"
if [ ! -d /content/drive/MyDrive ]; then
  echo "Google Drive is not mounted. On your Mac run: colab drivemount -s merge" >&2
  exit 1
fi

if [ ! -x "$OPENPI/.venv/bin/python" ]; then
  echo "=== $(date) installing openpi"
  [ -d "$OPENPI" ] || git clone https://github.com/Physical-Intelligence/openpi.git "$OPENPI"
  command -v uv >/dev/null || pip install -q uv
  # uv sync alone is enough. Do NOT add `uv pip install -e .` (Colab sets UV_SYSTEM_PYTHON=true).
  (cd "$OPENPI" && GIT_LFS_SKIP_SMUDGE=1 uv sync)
fi
PY="$OPENPI/.venv/bin/python"
"$PY" -c "import openpi.training.config, jax; print('openpi ok, devices:', jax.devices())"
free -h
df -h /content

if [ ! -f "$VLM" ]; then
  echo "=== $(date) downloading $HF_REPO/$HF_FILE (~11.7 GB)"
  if [ ! -s "$HF_TOKEN_FILE" ]; then
    echo "No Hugging Face token at $HF_TOKEN_FILE. Upload it from your Mac (see the runbook)." >&2
    exit 1
  fi
  HF_TOKEN="$(tr -d '[:space:]' < "$HF_TOKEN_FILE")" HF_REPO="$HF_REPO" HF_FILE="$HF_FILE" VLM_DIR="$VLM_DIR" \
    "$PY" -c "import os; from huggingface_hub import hf_hub_download; print(hf_hub_download(os.environ['HF_REPO'], os.environ['HF_FILE'], local_dir=os.environ['VLM_DIR']))"
fi
ls -lh "$VLM"

cd "$GRANDPA"
for cfg in $CONFIGS; do
  echo "=== $(date) merging $cfg"
  # shellcheck disable=SC2086  # ALPHA_L / ALPHA_V are intentionally word-split into separate args
  "$PY" scr/model_merging.py \
    --config-name "$cfg" \
    --vla-checkpoint "gs://openpi-assets/checkpoints/$cfg" \
    --vlm-checkpoint "$VLM" \
    --alpha-l $ALPHA_L \
    --alpha-v $ALPHA_V \
    --out-root "$LOCAL_OUT" \
    --tar \
    --copy-to "$DRIVE_DIR"
done

ls -lh "$DRIVE_DIR"
echo "=== $(date) ALL MERGES DONE"
