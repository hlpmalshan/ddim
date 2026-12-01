#!/bin/bash
# Run this (single GPU; GPU_ID below, or pick the card with CUDA_VISIBLE_DEVICES):
#   CUDA_VISIBLE_DEVICES=0 bash cifar100_training_old.sh
# Multi-GPU:
#   RESUME=true DISTRIBUTED=true NPROC_PER_NODE=2 GPUS=0,1 bash cifar100_training_old.sh
set -euo pipefail
shopt -s nullglob

# Train CIFAR-100 only (no sampling/evaluation).
# Same logic as cifar10_training_old.sh: original (batch-mode) iso loss,
# fresh start when there is no ckpt.pth, automatic resume when there is one.

# -------- Configurable knobs --------
# Regularization values to sweep
reg_values=(0.3)

# Base config to use for training (relative to configs/)
BASE_CONFIG="cifar100.yml"

# Experiment root (where logs/ and datasets/ live)
EXP_ROOT="ddim_cifar100"

# Single-GPU settings (used when DISTRIBUTED=false)
GPU_ID=0

# Multi-GPU (DDP) toggle and settings
DISTRIBUTED=${DISTRIBUTED:-false}
GPUS=${GPUS:-}
NPROC_PER_NODE=${NPROC_PER_NODE:-0}
MASTER_PORT=${MASTER_PORT:-29501}
DIST_BACKEND=${DIST_BACKEND:-nccl}

# Training params
TIMESTEPS=${TIMESTEPS:-1000}
ETA=${ETA:-1}
RESUME=${RESUME:-true}

# Derived dirs
LOGS_DIR="$EXP_ROOT/logs"

# Launcher helper (switches between single GPU and DDP)
run_main() {
  if [ "$DISTRIBUTED" = true ]; then
    if [ -n "$GPUS" ]; then
      export CUDA_VISIBLE_DEVICES="$GPUS"
      if [ "${NPROC_PER_NODE}" -le 0 ]; then
        IFS=',' read -r -a _gpu_array <<< "$GPUS"
        NPROC_PER_NODE=${#_gpu_array[@]}
      fi
    fi
    if [ "${NPROC_PER_NODE}" -le 0 ]; then
      echo "[WARN] NPROC_PER_NODE not set; defaulting to 1"
      NPROC_PER_NODE=1
    fi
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

for reg in "${reg_values[@]}"; do
  echo "=== reg=$reg ==="
  DOC="ddim_iso_${reg}"
  REG_LOG_DIR="$LOGS_DIR/$DOC"
  # No mkdir here: main.py creates logs/<DOC> and tensorboard/<DOC> on a fresh run.

  echo "[Train] CIFAR100, reg=$reg"

  CKPT="$REG_LOG_DIR/ckpt.pth"
  have_ckpt=false
  if [ -f "$CKPT" ]; then
    have_ckpt=true
  fi

  resume_arg=()
  if [ "$RESUME" = true ] && [ "$have_ckpt" = true ]; then
    resume_arg=(--resume_training)
  fi

  # Train if RESUME=true (and ckpt exists) OR no checkpoint yet
  if [ "$RESUME" = true ] || [ "$have_ckpt" = false ]; then
    run_main \
      --config "$BASE_CONFIG" \
      --exp "$EXP_ROOT" \
      --doc "$DOC" \
      --reg "$reg" \
      "${resume_arg[@]}" \
      --timesteps "$TIMESTEPS" --eta "$ETA" --ni
  else
    echo "Checkpoint exists ($CKPT) and RESUME=false — skipping."
  fi

done

echo "CIFAR100 training completed."
