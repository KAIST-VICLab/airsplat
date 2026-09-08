<p align="center">
  <h1 align="center">AirSplat: Alignment and Rating for Robust Feed-Forward 3D Gaussian Splatting</h1>
  <p align="center">
    <a href="https://quan5609.github.io/">Minh-Quan Viet Bui</a><sup>*</sup>
    ·
    <a href="https://sites.google.com/view/jaehomoon">Jaeho Moon</a><sup>*</sup>
    ·
    <a href="https://www.viclab.kaist.ac.kr/">Munchurl Kim</a>
    <br>
    KAIST, South Korea
    <br>
    <sup>*</sup>Co-first authors (equal contribution)
  </p>
  <h3 align="center">ECCV 2026</h3>
  <h3 align="center"><a href="https://arxiv.org/abs/2603.25129">Paper</a> | <a href="https://kaist-viclab.github.io/airsplat-site/">Project Page</a> | <a href="https://github.com/KAIST-VICLab/airsplat">Code</a> | <a href="https://huggingface.co/quan5609/AirSplat">Models</a></h3>
</p>

<p align="center">
  <img src="https://kaist-viclab.github.io/airsplat-site/static/images/main_architecture.png" alt="AirSplat overview" width="100%">
</p>

AirSplat adapts a 3D vision foundation model ([Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)) into a robust feed-forward 3D Gaussian Splatting model for novel-view synthesis from many unposed-quality views. Two ingredients make the adaptation robust:

- **Self-Consistent Pose Alignment (SCPA)** — training-time feedback that resolves the pose–geometry misalignment of foundation-model predictions through pixel-aligned supervision.
- **Rating-based Opacity Matching** — filters inconsistent primitives by distilling geometric-consistency knowledge from a teacher model.

This repository contains the **inference and evaluation code** for AirSplat on the DL3DV benchmark, together with the released checkpoint. Training code is not part of this release.

## Table of Contents
- [Installation](#installation)
- [Datasets](#datasets)
- [Pre-trained Checkpoints](#pre-trained-checkpoints)
- [Evaluation](#evaluation)
- [Camera Conventions](#camera-conventions)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Installation

Reference environment (the one the released checkpoint was evaluated with): **Python 3.11, PyTorch 2.5.1 + torchvision 0.20.1 (CUDA 12.1), NVIDIA A100 40 GB**. The `requirements.txt` install path was additionally validated on NVIDIA B200 with PyTorch 2.8.0 (CUDA 12.8). A CUDA toolkit with `nvcc` is required to build the `gsplat` rasteriser.

```bash
conda create -n airsplat python=3.11 -y
conda activate airsplat

# 1. PyTorch — reference environment (CUDA 12.1, used for the released results):
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
#    Newer GPUs (Hopper/Blackwell, e.g. B200) need a CUDA 12.8 build instead:
#    pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Everything else (includes gsplat, which compiles CUDA kernels, and the
#    vendored Depth Anything 3 model code as an editable package)
export CUDA_HOME=/usr/local/cuda   # must point at a toolkit that provides nvcc
pip install -r requirements.txt
```

> **First run compiles CUDA kernels.** `gsplat` builds its rasteriser with `nvcc` the first time it is imported (about a minute on a modern CPU; cached under `$TORCH_EXTENSIONS_DIR`, default `~/.cache/torch_extensions`). Two recommendations: give each environment its own cache, e.g. `export TORCH_EXTENSIONS_DIR=$CONDA_PREFIX/torch_extensions`, and run one evaluation on its own before launching several in parallel — concurrent first-time builds can leave a broken `gsplat_cuda.so` (`file too short` / `undefined symbol` on import); delete that cache directory and rerun if it happens.

Optional extras, not needed for evaluation:
- [`xformers`](https://github.com/facebookresearch/xformers) — faster SwiGLU/attention in the DA3 backbone; the code falls back automatically when it is absent (the reference run had xformers 0.0.29 installed).
- [`diff-gaussian-rasterization`](https://github.com/dcharatan/diff-gaussian-rasterization-modified) — only used by the orthographic projection preview (`render_projections`).

## Datasets

Please refer to [DATASETS.md](DATASETS.md) for preparing the DL3DV benchmark (140 test scenes at 480P). By default the loader expects `datasets/dl3dv/test/`.

## Pre-trained Checkpoints

The AirSplat checkpoint is on [Hugging Face 🤗](https://huggingface.co/quan5609/AirSplat) — `airsplat-dl3dv.ckpt` (5.6 GB, fp32). It is **self-contained**: it includes the full DA3-Giant backbone plus the AirSplat Gaussian heads, so nothing is downloaded at run time. Download it into `pretrained_weights/`:

```bash
wget -P pretrained_weights https://huggingface.co/quan5609/AirSplat/resolve/main/airsplat-dl3dv.ckpt
```

> The weights are released under **CC BY-NC 4.0 (non-commercial)** because they derive from the DA3-Giant weights — see [WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md).

## Evaluation

Three launchers evaluate novel-view synthesis on the 140-scene DL3DV benchmark with **12, 24 or 36 context views and 8 target views** at 252×448:

```bash
CKPT=pretrained_weights/airsplat-dl3dv.ckpt ./eval_dl3dv_24v.sh      # also eval_dl3dv_12v.sh / eval_dl3dv_36v.sh
```

Set `DATA_ROOT=/path/to/dl3dv` if the dataset is not at `datasets/dl3dv`, and `CUDA_VISIBLE_DEVICES` to pick a GPU (the eval needs ~19 GB). Extra Hydra overrides can be appended, e.g. `./eval_dl3dv_24v.sh test.save_image=true` to also write the rendered views.

The underlying command:

```bash
python -m src.main +experiment=dl3dv mode=test \
    dataset.roots="[datasets/dl3dv]" \
    dataset.image_shape="[252,448]" dataset.near=1. dataset.far=200. \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.num_context_views=24 \
    dataset.view_sampler.index_path=assets/dl3dv_evaluation/dl3dv_ctx_24v_tgt_8v.json \
    checkpointing.pretrained_model=pretrained_weights/airsplat-dl3dv.ckpt \
    test.compute_scores=true \
    output_dir=outputs/eval_dl3dv_24v
```

Scores are written to `<output_dir>/test/scores_all_avg.json` (dataset averages) and `scores_all.json` (per scene). Target-view poses are refined at test time by a short gradient-based alignment (`test.align_pose=true`, `test.pose_align_steps=100`); the backbone runs in bfloat16 autocast.

## Camera Conventions
We follow the [pixelSplat](https://github.com/dcharatan/pixelsplat) camera system: normalized intrinsics (first row ÷ width, second row ÷ height), and OpenCV-style camera-to-world extrinsics (+X right, +Y down, +Z into the screen).

## License
The source code is released under the [MIT License](LICENSE). The pretrained weights are released under [CC BY-NC 4.0](WEIGHTS_LICENSE.md). Third-party components and their licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Acknowledgements
This project is built upon these excellent repositories: [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [DepthSplat](https://github.com/cvg/depthsplat), [ZPressor](https://github.com/ziplab/ZPressor), [MVSplat](https://github.com/donydchen/mvsplat), [pixelSplat](https://github.com/dcharatan/pixelsplat), and [gsplat](https://github.com/nerfstudio-project/gsplat). We thank the original authors for their excellent work.

## Citation
If you find AirSplat useful, please cite:

```bibtex
@inproceedings{bui2026airsplatalignmentratingrobust,
    title={AirSplat: Alignment and Rating for Robust Feed-Forward 3D Gaussian Splatting},
    author={Minh-Quan Viet Bui and Jaeho Moon and Munchurl Kim},
    booktitle={ECCV},
    year={2026}
}
```
