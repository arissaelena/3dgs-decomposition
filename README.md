# Intrinsic Decomposition of 3D Gaussian Splats with Imperfect 2D Priors
## Repository Structure

Our repository is structured as follows:
```
3dgs_decomposition/
├── data/                           # (gitignored) hypersim/ & mipnerf360/
│   ├── data_urls.txt               # urls for fetching scene zips
│   ├── download_script.sh          # bash script for downloading zips and extracting data
│   └── get_data.py                 # script to get a list of image paths for a dataset and scene
├── diffusion-renderer/             # DiffusionRenderer submodule
├── eval/                           # metrics, cross-view reprojection, recolouring
│   ├── hypersim_metrics.py         # PSNR, SI-MSE (scale-invariant) vs hypersim ground truth
│   ├── reprojection.py             # depth-warped cross-view albedo variance
│   └── recolor_scene.py            # scene recoloring script for mipnerf360 scenes
├── fusion/                         # extensions - multi-view consistency methods
│   ├── color_correction.py         # (a) per-view affine/scale color shift
│   ├── down_weight.py              # (b) pixel down-weighting via reprojection variance
│   └── gaussian_average.py         # (c) 3D gaussian weighted average target
├── intr_decomp_3dgs/               # baseline submodule
├── predictors/                     # 2D prior generation
│   ├── rgbx/ 
|   |   ├── load_image.py           # rgbx repo image loading utilities
|   │   ├── pipeline_rgb2x.py       # rgbx repo inference pipeline
|   │   └── rgbx.py                 # rgbx (paper [5])
│   ├── colourful_iid.py            # colourful iid (paper [4])
│   ├── depth_anything.py           # depth anything V2
│   ├── diffusion_renderer.py       # diffusion renderer video model (paper [7])
│   └── marigold.py                 # marigold (paper [6])
├── splat/                          # 3-layer gsplat / 3DGS model
│   ├── fit_baseline_gsplat.ipynb   # fitting albedo, freezing shading and residual sets with gsplat
│   ├── fit_baseline.py             # wrapper for fiting albedo, freeze, then fit shading and residual sets
│   └── train_baseline_copy.py      # training: albedo -> freeze -> shading -> residual from baseline repo
├── predictors.ipynb                # colab notebook for getting the albedo predictions
├── prepare_hypersim_data.ipynb     # colab notebook for converting the hypersim dataset into colmap mipnerf360 format
└── run_baseline.ipynb              # colab notebook for reproducing the baseline paper

```

## Datasets and Pipeline

// remember to add explanation of how to clone and use our notebooks in colab
// add notebook for downloading and formatting data on drive

// add description of the stages in our pipeline //
1. Fetch data and run albedo predictors

## Evaluation

// explain the files in eval/ and any notebooks that produce evaluation stats

## Training
