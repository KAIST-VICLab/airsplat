#!/usr/bin/env bash
# Evaluate AirSplat on the DL3DV benchmark (140 scenes, 36 context views, 8 target views).
#   CKPT=pretrained_weights/airsplat-dl3dv.ckpt ./eval_dl3dv_36v.sh
# Optional: DATA_ROOT (default datasets/dl3dv), CUDA_VISIBLE_DEVICES (default 0).
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
CKPT="${CKPT:-pretrained_weights/airsplat-dl3dv.ckpt}"
DATA_ROOT="${DATA_ROOT:-datasets/dl3dv}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${CONDA_PREFIX:-${VIRTUAL_ENV:-$HOME/.cache}}/torch_extensions}"

python -m src.main +experiment=dl3dv mode=test \
    dataset.roots="[${DATA_ROOT}]" \
    dataset.image_shape="[252,448]" \
    dataset.near=1. dataset.far=200. \
    dataset.test_chunk_interval=1 \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=36 \
    dataset.view_sampler.index_path=assets/dl3dv_evaluation/dl3dv_ctx_36v_tgt_8v.json \
    checkpointing.pretrained_model="${CKPT}" \
    test.compute_scores=true \
    output_dir=outputs/eval_dl3dv_36v "$@"
