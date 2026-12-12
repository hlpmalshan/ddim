#!/bin/bash
set -euo pipefail
shopt -s nullglob

# CelebA (64x64) version of cifar100_sampling_cov.sh.
# Sampling + predicted-noise covariance from the SAME reverse trajectories.
# For each checkpoint, transient_covarince_ddpm_resumable.py (works for any
# config passed with --config; here 3x64x64; resumes after a reboot) runs NUM_IMAGES full 1000-step DDPM
# trajectories, records the covariance of eps_theta at 25 timesteps, and saves
# each trajectory's final image. FID/PRDC are then computed on those images.
#
# Run one reg per GPU:
#   REG_VALUES=0.0 CUDA_VISIBLE_DEVICES=0 GPU_ID=0 bash celeba_sampling_cov.sh
#   REG_VALUES=0.3 CUDA_VISIBLE_DEVICES=1 GPU_ID=0 bash celeba_sampling_cov.sh
#
# Size: at 64x64 each covariance matrix is 12288 x 12288 float64 (1.2 GB), so
# 25 timesteps + the Gaussian reference take ~31 GB per reg per checkpoint
# (16x CIFAR). A disk-space check below stops before sampling if it won't fit.
# Fewer timesteps: TIMESTAMPS=1000,500,100,0 (comma-separated labels).

# -------- Config --------
# Regularization values to sweep (must match your training runs: logs/ddim_iso_<reg>)
read -r -a reg_values <<< "${REG_VALUES:-0.0 0.3}"

# EXACT checkpoint steps to process per run.
# e.g., CKPT_STEPS=(250000 500000); leave empty () to auto-discover all
# (~31 GB of covariance matrices per checkpoint, so prefer a short list).
CKPT_STEPS=(500000)

# Base config (relative to configs/)
BASE_CONFIG="celeba.yml"

# Experiment roots
EXP_ROOT="ddim_celeba"          # where logs/ and image_samples/ live
DATA_ROOT="ddim_celeba"         # where datasets live

# Real images dir for FID/PRDC: CelebA with the exact training crop
# (128x128 at cx=89, cy=121) resized to 64x64, made by celeba_preprocessing.py.
# The evaluators use the first 50,000 (sorted) = images 000001-050000 (train split).
REAL_DIR="$DATA_ROOT/datasets/celeba/celeba/prepocessed_imgs"

# Fail before sampling when the real-image export is missing.
if [ ! -d "$REAL_DIR" ]; then
  echo "[ERROR] Missing real images: $REAL_DIR" >&2
  echo "Run once before sampling/evaluation:" >&2
  echo "  python celeba_preprocessing.py --src_dir $DATA_ROOT/datasets/celeba/celeba/img_align_celeba --dst_dir $REAL_DIR" >&2
  exit 1
fi

# Image size
IMAGE_SIZE=64
# Output / logs
LOGS_DIR="$EXP_ROOT/logs"
GEN_BASE="$EXP_ROOT/image_samples"
EVAL_SCRIPT="evaluation.py"
FEATURE_EVAL_SCRIPT="evaluation_feature_space.py"
COV_SCRIPT="transient_covarince_ddpm_resumable.py" # cahnge to COV_SCRIPT="transient_covarince_cifar10_ddpm_save.py"

# Sampling params (single GPU)
NUM_IMAGES=${NUM_IMAGES:-50000}
SAMPLE_BATCH=${SAMPLE_BATCH:-128}
GPU_ID=${GPU_ID:-0}
TIMESTAMPS=${TIMESTAMPS:-auto}   # auto = same 25 timesteps as the CIFAR runs

# Disk needed for the covariance matrices of one reg/checkpoint (GB, float64):
# (timesteps + 1 Gaussian reference) x 8 bytes x d^2, d = 3*64*64, plus 2 GB margin
DIM=$((3 * IMAGE_SIZE * IMAGE_SIZE))
if [ "${TIMESTAMPS,,}" = "auto" ]; then
  N_T=25
else
  N_T=$(awk -F, '{n=0; for (i=1; i<=NF; i++) if ($i ~ /[0-9]/) n++; print n}' <<< "$TIMESTAMPS")
fi
NEED_GB=$(( (N_T + 1) * 8 * DIM * DIM / 1000000000 + 2 ))

# -------- Helpers --------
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

    CKPT_PATH="$(ckpt_path_for "$reg" "$step")"
    if [ ! -f "$CKPT_PATH" ]; then
      echo "[SKIP] reg=$reg step=$step (missing $CKPT_PATH)"
      continue
    fi

    # Separate names from celeba_sampling.sh so the two never mix.
    TAG="_n${NUM_IMAGES}"
    GEN_DIR="$GEN_BASE/celeba_iso_${reg}_s${step}_cov${TAG}"
    COV_OUT="$REG_LOG_DIR/covariance_ckpt_${step}${TAG}"

    # 1) Sampling + covariance in one pass. Skipped when already complete; an
    #    interrupted run resumes from its last checkpoint (saved every 30 min).
    if [ ! -f "$COV_OUT/covariance_summary.csv" ]; then
      # Disk check first (an interrupted run reuses its files, so count them as free).
      avail_gb=$(df --output=avail -BG "$REG_LOG_DIR" | tail -n1 | tr -dc '0-9')
      old_gb=0
      if [ -d "$COV_OUT" ]; then old_gb=$(du -s -BG "$COV_OUT" | cut -f1 | tr -dc '0-9'); fi
      if [ $(( avail_gb + old_gb )) -lt "$NEED_GB" ]; then
        echo "[ERROR] reg=$reg step=$step needs ~${NEED_GB} GB for covariance matrices; only $(( avail_gb + old_gb )) GB free." >&2
        echo "        Free disk space or use fewer timesteps (e.g. TIMESTAMPS=1000,500,100,0)." >&2
        continue
      fi

      echo "--- Sampling + covariance: reg=$reg, step=$step (~${NEED_GB} GB of matrices) ---"
      if ! python "$COV_SCRIPT" \
          --ckpt "$CKPT_PATH" \
          --config "configs/$BASE_CONFIG" \
          --outdir "$COV_OUT" \
          --save_images_dir "$GEN_DIR" \
          --num_images_per_t "$NUM_IMAGES" \
          --batch_size "$SAMPLE_BATCH" \
          --timestamps "$TIMESTAMPS" \
          --label "reg=$reg" \
          --device "cuda:$GPU_ID" \
          --overwrite; then
        echo "[WARN] Sampling + covariance failed for reg=$reg step=$step; skipping its evaluation."
        continue
      fi
    fi

    # 2) Evaluation on the images from step 1 (written to .tmp first, so an
    #    interrupted evaluation is redone on the next run).
    EVAL_TXT="$REG_LOG_DIR/eval_cov_ckpt_${step}${TAG}.txt"
    if [ ! -f "$EVAL_TXT" ]; then
      echo "--- Evaluating: reg=$reg, step=$step ---"
      python "$EVAL_SCRIPT" \
        --image_size "$IMAGE_SIZE" \
        --real_dir "$REAL_DIR" \
        --gen_dir  "$GEN_DIR" | tee "$EVAL_TXT.tmp"
      mv "$EVAL_TXT.tmp" "$EVAL_TXT"

      CSV_OUT="$REG_LOG_DIR/eval_cov${TAG}_summary.csv"
      if [ ! -f "$CSV_OUT" ]; then
        echo "reg,step,fid,precision,recall,density,coverage,is_mean,is_std" > "$CSV_OUT"
      fi
      parse_eval_to_csv_row "$EVAL_TXT" "$reg" "$step" >> "$CSV_OUT"
    fi

    FEATURE_EVAL_TXT="$REG_LOG_DIR/eval_feature_space_cov_ckpt_${step}${TAG}.txt"
    if [ ! -f "$FEATURE_EVAL_TXT" ]; then
      python "$FEATURE_EVAL_SCRIPT" \
        --image_size "$IMAGE_SIZE" \
        --real_dir "$REAL_DIR" \
        --gen_dir "$GEN_DIR" | tee "$FEATURE_EVAL_TXT.tmp"
      mv "$FEATURE_EVAL_TXT.tmp" "$FEATURE_EVAL_TXT"

      FEATURE_CSV_OUT="$REG_LOG_DIR/eval_feature_space_cov${TAG}_summary.csv"
      if [ ! -f "$FEATURE_CSV_OUT" ]; then
        echo "reg,step,fid,precision,recall,density,coverage" > "$FEATURE_CSV_OUT"
      fi
      # Retain FID and PRDC fields; this evaluator does not calculate IS.
      parse_eval_to_csv_row "$FEATURE_EVAL_TXT" "$reg" "$step" \
        | cut -d, -f1-7 >> "$FEATURE_CSV_OUT"
    fi
  done
done

echo "CelebA sampling + covariance + evaluation done."
