# Datasets

This inference release evaluates on the **DL3DV-10K benchmark split** (140 scenes)
at 480P (270×480, `images_8`). Training data is not needed.

Expected folder structure (`datasets/dl3dv` by default; override with
`dataset.roots=[<path>]` or `DATA_ROOT=<path>` for the launchers):

```
datasets
└── dl3dv
    └── test
        ├── 000000.torch
        ├── ...
        └── index.json
```

## DL3DV benchmark (test split)

1. Download the **DL3DV benchmark** scenes (the 140-scene test set) with the
   [official download script](https://github.com/DL3DV-10K/Dataset/blob/main/scripts/download.py)
   at 480P. Each scene must provide `images_8/` (270×480) and its COLMAP poses.
2. Convert the scenes to chunked `.torch` files (this is DepthSplat's converter as
   modified by ZPressor):
   ```bash
   python src/scripts/convert_dl3dv_test.py \
       --input_dir  /path/to/DL3DV-Benchmark \
       --output_dir datasets/dl3dv \
       --img_subdir images_8
   ```
3. Build the index:
   ```bash
   python src/scripts/generate_dl3dv_index.py --dataset_path datasets/dl3dv --bench --stage test
   ```

The evaluation view splits shipped in `assets/dl3dv_evaluation/` are keyed by the
scene hashes produced by this conversion:

| file | context views | target views | scenes |
|---|---|---|---|
| `dl3dv_ctx_12v_tgt_8v.json` | 12 | 8 | 140 |
| `dl3dv_ctx_24v_tgt_8v.json` | 24 | 8 | 140 |
| `dl3dv_ctx_36v_tgt_8v.json` | 36 | 8 | 140 |

## Camera conventions

Same as [pixelSplat](https://github.com/dcharatan/pixelsplat): intrinsics are
normalised (first row divided by width, second by height) and extrinsics are
OpenCV-style camera-to-world matrices (+X right, +Y down, +Z into the screen).
