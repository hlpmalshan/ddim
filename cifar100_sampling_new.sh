#!/bin/bash
# CIFAR-100 sampling + evaluation (CIFAR-100 version of cifar10_sampling.sh).
# For each checkpoint: main.py --sample --fid generates 50k images
# (configs/cifar100.yml sampling.n_samples), then evaluation.py (FID, IS, PRDC)
# and evaluation_feature_space.py (FID + Inception-feature PRDC) are run.
#
# Run (single GPU):  GPU_ID=0 bash cifar100_sampling_new.sh
# Before the first run, export the real images once:
#   python cifar100_batch_to_image.py
set -euo pipefail
shopt -s nullglob

# -------- Config --------
# Regularization values to sweep (must match the training folder names:
# cifar100_training_old.sh with reg_values=(0.0) -> logs/ddim_iso_0.0).
# Override without editing the file, e.g. REG_VALUES=0.3 GPU_ID=1 bash cifar100_sampling_new.sh
read -r -a reg_values <<< "${REG_VALUES:-0.0 0.3}"

# EXACT checkpoint steps to process per run.
# e.g., CKPT_STEPS=(254150 508300); leave empty () to auto-discover all.
# All snapshots (snapshot_freq 25415):
# CKPT_STEPS=( 508300 482885 457470 432055 406640 381225 355810 330395 304980 279565 254150 228735 203320 177905 152490 127075 101660 76245 50830 25415 )
CKPT_STEPS=(508300)

# Base config (relative to configs/)
BASE_CONFIG="cifar100.yml"

# Experiment roots
EXP_ROOT="ddim_cifar100"          # where logs/ and image_samples/ live
DATA_ROOT="ddim_cifar100"         # where datasets live

# Real images dir for FID/PRDC
REAL_DIR="$DATA_ROOT/datasets/cifar100/train"

# Fail before sampling when the real-image export is missing.
if [ ! -d "$REAL_DIR" ]; then
  echo "[ERROR] Missing real images: $REAL_DIR" >&2
  echo "Run python cifar100_batch_to_image.py before sampling/evaluation." >&2
  exit 1
fi

# Image size
IMAGE_SIZE=32
# Output / logs
LOGS_DIR="$EXP_ROOT/logs"
GEN_BASE="$EXP_ROOT/image_samples"
EVAL_SCRIPT="evaluation.py"
FEATURE_EVAL_SCRIPT="evaluation_feature_space.py"

# Sampling params
TIMESTEPS=${TIMESTEPS:-1000}
ETA=${ETA:-1}

# Single-GPU / DDP
GPU_ID=${GPU_ID:-0}
DISTRIBUTED=${DISTRIBUTED:-false}
GPUS=${GPUS:-}
NPROC_PER_NODE=${NPROC_PER_NODE:-0}
MASTER_PORT=${MASTER_PORT:-29501}
DIST_BACKEND=${DIST_BACKEND:-nccl}

# -------- Helpers --------
run_main() {
  if [ "$DISTRIBUTED" = true ]; then
    if [ -n "$GPUS" ]; then
      export CUDA_VISIBLE_DEVICES="$GPUS"
      if [ "${NPROC_PER_NODE}" -le 0 ]; then
        IFS=',' read -r -a _gpu_array <<< "$GPUS"
        NPROC_PER_NODE=${#_gpu_array[@]}
      fi
    fi
    [ "${NPROC_PER_NODE}" -le 0 ] && NPROC_PER_NODE=1
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
    export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
    export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
    export DIST_BACKEND
    torchrun --standalone \
      --master_port="$MASTER_PORT" \
      --nproc_per_node="$NPROC_PER_NODE" \
      main.py --distributed "$@"
  else
    python main.py "$@" --gpu "$GPU_ID"
  fi
}

# Copy the base config with sampling.ckpt_id set to <step>.
# (Keep ckpt_id commented out in cifar100.yml so it is not duplicated.)
make_cfg_with_ckpt() {
  local step="$1" in_rel="$2" out_rel="$3"
  awk -v step="$step" '
    BEGIN { in_sampling=0; saw_ckpt=0 }
    /^[[:space:]]*sampling:[[:space:]]*$/ { in_sampling=1; print; next }
    in_sampling && /^[[:space:]]*[^[:space:]]/ && !/^[[:space:]]*ckpt_id:/ {
      if (!saw_ckpt) print "    ckpt_id: " step;
      in_sampling=0; saw_ckpt=1
    }
    {
      if (in_sampling && $1 ~ /^ckpt_id:/) {
        sub(/ckpt_id:[[:space:]]*[0-9]+/, "ckpt_id: " step); saw_ckpt=1
      }
      print
    }
  ' "configs/${in_rel}" > "configs/${out_rel}"
}

discover_steps_for_reg() {
  local reg="$1"
  local dir="$LOGS_DIR/ddim_iso_${reg}"
  ls -1 "$dir"/ckpt_*.pth 2>/dev/null \
    | sed -E 's@.*/ckpt_([0-9]+)\.pth@\1@' \
    | sort -V || true
}

ckpt_path_for() {
  local reg="$1" step="$2"
  echo "$LOGS_DIR/ddim_iso_${reg}/ckpt_${step}.pth"
}

parse_eval_to_csv_row() {
  local txt="$1" reg="$2" step="$3"
  local fid is_mean is_std precision recall density coverage
  fid=$(awk -F": " '/^FID:/ {print $2}' "$txt" | head -n1 || true)
  precision=$(awk -F": " '/^Precision:/ {print $2}' "$txt" | head -n1 || true)
  recall=$(awk -F": "    '/^Recall:/ {print $2}' "$txt"    | head -n1 || true)
  density=$(awk -F": "   '/^Density:/ {print $2}' "$txt"   | head -n1 || true)
  coverage=$(awk -F": "  '/^Coverage:/ {print $2}' "$txt"  | head -n1 || true)
  is_line=$(awk -F": " '/^Inception Score:/ {print $2}' "$txt" | head -n1 || true)
  is_mean=$(awk '{print $1}' <<<"$is_line" || true)
  is_std=$(awk '{print $3}'  <<<"$is_line" || true)
  printf "%s,%s,%s,%s,%s,%s,%s,%s,%s\n" \
    "${reg}" "${step}" "${fid:-NA}" "${precision:-NA}" "${recall:-NA}" "${density:-NA}" "${coverage:-NA}" "${is_mean:-NA}" "${is_std:-NA}"
}

# -------- Build checkpoint-first order --------
declare -a STEPS
if [ ${#CKPT_STEPS[@]} -gt 0 ]; then
  STEPS=("${CKPT_STEPS[@]}")
else
  tmp_steps=()
  for reg in "${reg_values[@]}"; do
    while IFS= read -r s; do tmp_steps+=("$s"); done < <(discover_steps_for_reg "$reg")
  done
  mapfile -t STEPS < <(printf "%s\n" "${tmp_steps[@]}" | sort -V | awk '!seen[$0]++')
fi
[ ${#STEPS[@]} -gt 0 ] || { echo "[INFO] No checkpoints to process."; exit 0; }

# -------- Main (by step, then by reg) --------
for step in "${STEPS[@]}"; do
  echo "=== STEP $step ==="
  for reg in "${reg_values[@]}"; do
    DOC="ddim_iso_${reg}"
    REG_LOG_DIR="$LOGS_DIR/$DOC"
    REG_GEN_DIR="$GEN_BASE"

    CKPT_PATH="$(ckpt_path_for "$reg" "$step")"
    if [ ! -f "$CKPT_PATH" ]; then
      echo "[SKIP] reg=$reg step=$step (missing $CKPT_PATH)"
      continue
    fi

    echo "--- Sampling & Evaluating: reg=$reg, step=$step ---"
    IDIR="cifar100_iso_${reg}_s${step}"
    GEN_DIR="$REG_GEN_DIR/$IDIR"

    # reg in the name, so two copies of this script (one per reg) never share it.
    TMP_CFG_NAME="_tmp_cifar100_${reg}_ckpt_${step}.yml"
    make_cfg_with_ckpt "$step" "$BASE_CONFIG" "$TMP_CFG_NAME"

    # Sampling. main.py creates GEN_DIR; with --fid it counts the PNGs already
    # there and only generates the rest, so an interrupted run continues.
    run_main \
      --config "$TMP_CFG_NAME" \
      --exp "$EXP_ROOT" \
      --doc "$DOC" \
      --reg "$reg" \
      --sample --fid \
      --timesteps "$TIMESTEPS" --eta "$ETA" --ni \
      -i "$IDIR"
    rm -f "configs/$TMP_CFG_NAME"

    # Evaluation. Each result is written to .tmp first and kept only when the
    # evaluator finishes; a finished result is not recomputed on a rerun.
    EVAL_TXT="$REG_LOG_DIR/eval_ckpt_${step}.txt"
    if [ ! -f "$EVAL_TXT" ]; then
      python "$EVAL_SCRIPT" \
        --image_size "$IMAGE_SIZE" \
        --real_dir "$REAL_DIR" \
        --gen_dir  "$GEN_DIR" | tee "$EVAL_TXT.tmp"
      mv "$EVAL_TXT.tmp" "$EVAL_TXT"

      CSV_OUT="$REG_LOG_DIR/eval_summary.csv"
      if [ ! -f "$CSV_OUT" ]; then
        echo "reg,step,fid,precision,recall,density,coverage,is_mean,is_std" > "$CSV_OUT"
      fi
      parse_eval_to_csv_row "$EVAL_TXT" "$reg" "$step" >> "$CSV_OUT"
    else
      echo "[SKIP] $EVAL_TXT already exists"
    fi

    FEATURE_EVAL_TXT="$REG_LOG_DIR/eval_feature_space_ckpt_${step}.txt"
    if [ ! -f "$FEATURE_EVAL_TXT" ]; then
      python "$FEATURE_EVAL_SCRIPT" \
        --image_size "$IMAGE_SIZE" \
        --real_dir "$REAL_DIR" \
        --gen_dir "$GEN_DIR" | tee "$FEATURE_EVAL_TXT.tmp"
      mv "$FEATURE_EVAL_TXT.tmp" "$FEATURE_EVAL_TXT"

      FEATURE_CSV_OUT="$REG_LOG_DIR/eval_feature_space_summary.csv"
      if [ ! -f "$FEATURE_CSV_OUT" ]; then
        echo "reg,step,fid,precision,recall,density,coverage" > "$FEATURE_CSV_OUT"
      fi
      # Retain FID and PRDC fields; this evaluator does not calculate IS.
      parse_eval_to_csv_row "$FEATURE_EVAL_TXT" "$reg" "$step" \
        | cut -d, -f1-7 >> "$FEATURE_CSV_OUT"
    else
      echo "[SKIP] $FEATURE_EVAL_TXT already exists"
    fi
  done
done

echo "CIFAR100 sampling & evaluation done."
