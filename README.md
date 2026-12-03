# Intrinsic Decomposition of 3D Gaussian Splats with Imperfect 2D Priors
## Repository Structure

Our repository is structured as follows:
```
3dgs_decomposition/
├── data/                            # (gitignored) hypersim/ & mipnerf360/
│   ├── data_urls.txt                # urls for fetching scene zips
│   ├── download_script.sh           # bash script for downloading zips and extracting data
│   ├── get_data.py                  # script to get a list of image paths for a dataset and scene
│   └── prepare_hypersim.py          # functions to convert hypersim data to COLMAP sparse/0/
├── diffusion-renderer/              # DiffusionRenderer submodule
├── eval/                            # metrics, cross-view reprojection, recolouring
│   ├── colmap_reader.py             # reads colmap style mipnerf-360 and converted hypersim data
│   ├── loaders.py                   # return paths to scene components (albedo, depth, etc.)
│   ├── metrics.py                   # evaluation functions for similarity metrics
│   ├── mv_metrics.py                # evaluation functions for cross-view reprojection quality
│   ├── properties_3dgs.py           # helper function to obtain depths from gaussian splats
│   ├── recolor_scene.py             # scene recoloring scripts for mipnerf360 scenes
│   └── reprojection.py              # depth-warped cross-view albedo variance
├── fusion/                          # extensions - multi-view consistency methods
│   ├── color_correction.py          # (a) per-view affine/scale color shift helper functions
│   ├── down_weight.py               # (b) pixel down-weighting via reprojection variance helpers
│   ├── gaussian_average_with_mlp.py # (c) 3DGS weighted avg target using mlp for weight computation
│   └── gaussian_average.py          # (c) 3DGS weighted avg target inverse squared depths
├── intr_decomp_3dgs/                # baseline submodule
├── predictors/                      # 2D prior generation helpers
│   ├── rgbx/ 
|   |   ├── load_image.py            # rgbx repo image loading utilities
|   │   ├── pipeline_rgb2x.py        # rgbx repo inference pipeline
|   │   └── rgbx.py                  # rgbx (paper [5])
│   ├── colourful_iid.py             # colourful iid (paper [4])
│   ├── depth_anything.py            # depth anything v2
│   ├── diffusion_renderer.py        # diffusion renderer video model (paper [7])
│   └── marigold.py                  # marigold (paper [6])
├── splat/                           # 3-layer gsplat / 3DGS model
│   ├── evaluate_albedo.py           # baseline evaluation scripts modified for albedo layer
│   ├── fit_baseline_gsplat.ipynb    # fitting albedo, shading and residual sets with gsplat
│   ├── fit_baseline.py              # wrapper for using baseline training and evaluation pipeline
│   └── train_baseline_copy.py       # baseline training scripts augmented with extensions
├── predictors.ipynb                 # notebook for getting the albedo and depth predictions
├── prepare_hypersim_data.ipynb      # notebook for converting the hypersim dataset into colmap
├── recolour_demo.ipynb              # notebook for creating recolouring demo
├── reprojection_metrics.ipynb       # notebook for computing reprojection cross-view consistency
├── run_baseline_gsplat.ipynb        # notebook for reproducing the baseline using gsplat
└── run_baseline.ipynb               # colab notebook for reproducing the baseline paper

```

## Datasets and Pipeline

// remember to add explanation of how to clone and use our notebooks in colab
// add notebook for downloading and formatting data on drive

// add description of the stages in our pipeline //
1. Fetch data and run albedo predictors

## Evaluation

// explain the files in eval/ and any notebooks that produce evaluation stats

## Training
