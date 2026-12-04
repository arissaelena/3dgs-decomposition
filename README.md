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
│   ├── fit_baseline_gsplat.py       # fitting albedo, shading and residual sets with gsplat
│   ├── fit_baseline.py              # wrapper for using baseline training and evaluation pipeline
│   └── train_baseline_copy.py       # baseline training scripts augmented with extensions
├── full_demo.ipynb                  # demo notebook
├── predictors.ipynb                 # notebook for getting the albedo and depth predictions
├── prepare_hypersim_data.ipynb      # notebook for converting the hypersim dataset into colmap
├── recolour_demo.ipynb              # notebook for creating recolouring demo
├── reprojection_metrics.ipynb       # notebook for computing reprojection cross-view consistency
├── run_baseline_gsplat.ipynb        # notebook for reproducing the baseline using gsplat
└── run_baseline.ipynb               # colab notebook for reproducing the baseline paper

```

## Datasets and Pipeline

The `full_demo.ipynb` notebook can be ran to correctly clone this repository, then its cells can be ran in order to run the dataset download script to download the Hypersim and Mip-NeRF 360 scenes used by our report, perform the appropriate data preparation, run any of our albedo predictor and depth anything V2 helpers. We included instructions in the notebook on what to change to use different scenes, predictors, and results directories, and by default the pipeline would run on the `ai_001_001` Hypersim scene using the Colorful IID predictor and just the baseline (though the extensions can be easily enabled).

Once the demo notebook is run, our other notebooks can be tested, as the notebook clones all the required directories into Google Drive, to which our `reprojection_metrics.ipynb` and `recolour_demo.ipynb` connect by default, and can be used to generate our other quality metrics (cross-view predictor quality, and the demonstration showing shadows and residual effects stay in place when changing the color of the albedo Gaussians).
