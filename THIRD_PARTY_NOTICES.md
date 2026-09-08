# Third-party notices

This repository builds on the following projects. Full license texts for the
vendored code are in `third_party/LICENSES/`.

| Component | Where | License |
|---|---|---|
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) — model code (pruned vendor copy) | `third_party/depth_anything_3/` | Apache-2.0, Copyright 2025 The Depth Anything 3 Team (`third_party/LICENSES/LICENSE-Depth-Anything-3.txt`) |
| Depth Anything 3 — DA3-Giant **weights** (embedded in the released checkpoint) | Hugging Face | CC BY-NC 4.0 — see `WEIGHTS_LICENSE.md` |
| [ZPressor](https://github.com/ziplab/ZPressor) — training/eval framework this code base was forked from; `src/misc/center_filter.py` | `src/` | MIT, Copyright 2025 Zhuang Intelligent Processing Lab (`third_party/LICENSES/LICENSE-ZPressor.txt`) |
| [DepthSplat](https://github.com/cvg/depthsplat) — dataset, view-sampling and evaluation code lineage | `src/` | MIT |
| [MVSplat](https://github.com/donydchen/mvsplat) / [pixelSplat](https://github.com/dcharatan/pixelsplat) — original codebase lineage (camera conventions, shims, metrics) | `src/` | MIT |
| [gsplat](https://github.com/nerfstudio-project/gsplat) — Gaussian rasteriser | pip dependency | Apache-2.0 |
| [diff-gaussian-rasterization (modified)](https://github.com/dcharatan/diff-gaussian-rasterization-modified) — optional, orthographic preview only | optional pip dependency | Gaussian-Splatting license (non-commercial research) |
