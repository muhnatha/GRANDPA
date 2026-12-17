#!/usr/bin/env bash
# Colab GPU runtime: offline loss basin for every merged tar in Drive.
#   OUT=... EXTRA="..." bash /content/GRANDPA/scr/colab_basin.sh > /content/basin.log 2>&1
#
# Safe to rerun: openpi is only installed if missing, and alphas already in the results JSON are skipped.
set -euo pipefail

OPENPI=/content/openpi
GRANDPA=/content/GRANDPA
MERGED=${MERGED:-/content/drive/MyDrive/grandpa_merged}
OUT=${OUT:-/content/drive/MyDrive/grandpa_loss_basin}
CONFIGS=${CONFIGS:-"pi05_libero pi0_libero"}
EXTRA=${EXTRA:-}   # smoke test: "--n-off 32 --k 1 --alphas 1.0 0.0"

echo "=== $(date) start"
[ -d /content/drive/MyDrive ] || { echo "Drive not mounted. On your Mac run: colab drivemount -s basin" >&2; exit 1; }

if [ ! -x "$OPENPI/.venv/bin/python" ]; then
  echo "=== $(date) installing openpi"
  [ -d "$OPENPI" ] || git clone https://github.com/Physical-Intelligence/openpi.git "$OPENPI"
  command -v uv >/dev/null || pip install -q uv
  # uv sync alone is enough. Do NOT add `uv pip install -e .` (Colab sets UV_SYSTEM_PYTHON=true).
  (cd "$OPENPI" && GIT_LFS_SKIP_SMUDGE=1 uv sync)
fi
PY="$OPENPI/.venv/bin/python"
"$PY" -c "import jax; d = jax.devices(); print('devices:', d); assert d[0].platform == 'gpu', 'no GPU'"
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /content

# LIBERO dataset download: anonymous HF requests get rate-limited on Colab IPs, so log in with the token file
HF_TOKEN_FILE=${HF_TOKEN_FILE:-/content/.hf_token}   # uploaded with `colab upload`, never on a command line
if [ -s "$HF_TOKEN_FILE" ]; then
  HF_TOKEN="$(tr -d '[:space:]' < "$HF_TOKEN_FILE")"
  export HF_TOKEN
  echo "Hugging Face token: found"
else
  echo "No Hugging Face token at $HF_TOKEN_FILE; the dataset download may be rate-limited." >&2
fi

cd "$GRANDPA"
for cfg in $CONFIGS; do
  echo "=== $(date) loss basin $cfg"
  # shellcheck disable=SC2086  # EXTRA is intentionally word-split into separate args
  "$PY" scr/loss_basin.py --config-name "$cfg" --merged-dir "$MERGED" --out-dir "$OUT" $EXTRA
done

ls -lh "$OUT"
echo "=== $(date) BASIN JOB DONE"
