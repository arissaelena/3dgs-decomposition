#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

# This is a copy building on the evaluation script provided by the GraphDeco baseline.
# The main changes are to facilitate evaluation of the albedo layer in isolation.

import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import json
import numpy as np
import torch
import h5py
from argparse import ArgumentParser
from os import makedirs
from shutil import copy
from tqdm import tqdm
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
eval_dir = root / "eval"
for _p in (str(root), str(eval_dir)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
intr_decomp_path = root / "intr_decomp_3dgs"
if str(intr_decomp_path) not in sys.path:
    sys.path.insert(0, str(intr_decomp_path))

from arguments import ModelParams, get_combined_args
from gaussian_renderer import render
from lpipsPyTorch import lpips
from scene.dataset_readers import get_dataset_reader
from scene.gaussian_model import GaussianModel
from utils.general_utils import safe_state
from utils.image_utils import psnr, read_images
from utils.loss_utils import ssim
from eval.mv_metrics import compute_mv_metrics
from eval.reprojection import reproject_view


class Dummy:
    pass


def make_pipe():
    pipe = Dummy()
    pipe.debug = False
    pipe.antialiasing = False
    pipe.compute_cov3D_python = False
    pipe.convert_SHs_python = False
    return pipe


def save_rendering(rendering, out_path, ext):
    rendering = rendering.detach().permute(1, 2, 0).cpu().numpy()
    if ext != ".exr":
        rendering = (rendering.clip(0, 1) * 255.0).astype(np.uint8)
    cv2.imwrite(out_path, rendering[:, :, ::-1])  # render is RGB; cv2 writes BGR

def load_hypersim_albedo(hypersim_root, view):
    base_name = os.path.splitext(os.path.basename(view.image_name))[0]
    frame_id = base_name.replace("frame_", "frame.", 1)
    filename = f"{frame_id}.diffuse_reflectance.hdf5"

    candidate_paths = [
        os.path.join(hypersim_root, filename),
        os.path.join(hypersim_root, os.path.dirname(view.image_name), filename),
        os.path.join(hypersim_root, "images", "scene_cam_00_final_hdf5", filename),
        os.path.join(hypersim_root, "scene_cam_00_final_hdf5", filename),
    ]

    for path in candidate_paths:
        if os.path.isfile(path):
            with h5py.File(path, "r") as f:
                albedo = np.array(f["dataset"], dtype=np.float32)
            albedo = np.nan_to_num(albedo, nan=0.0, posinf=1.0, neginf=0.0)
            return torch.from_numpy(albedo).permute(2, 0, 1)  # [3, H, W]

    raise FileNotFoundError("Could not find Hypersim gt diffuse reflectance")

def render_albedo_only(views, gaussians, pipe, background, out_dir, hypersim_gt_dir=None):
    render_path = os.path.join(out_dir, "renders")
    gt_path = os.path.join(out_dir, "gt")
    makedirs(render_path, exist_ok=True)
    makedirs(gt_path, exist_ok=True)
    ext = ".png"

    for idx, view in enumerate(tqdm(views, desc="Rendering albedo")):
        rendering = render(view, gaussians, pipe, background, colors_activation=True)["render"]
        save_rendering(rendering, os.path.join(render_path, f"{idx:05d}{ext}"), ext)

        if hypersim_gt_dir is not None:
            gt_albedo = load_hypersim_albedo(hypersim_gt_dir, view)
            save_rendering(gt_albedo, os.path.join(gt_path, f"{idx:05d}{ext}"), ext)
        elif hasattr(view, "gt_albedo") and view.gt_albedo is not None:
            save_rendering(view.gt_albedo, os.path.join(gt_path, f"{idx:05d}{ext}"), ext)
        else:
            raise RuntimeError(f"View {view.image_name} has no `gt_albedo` attribute and `--hypersim_gt_dir` was not set")

def load_test_views(dataset):
    input_images_ext = os.listdir(os.path.join(dataset.source_path, dataset.images))[0][-4:]
    convert_images_to_linear = input_images_ext != ".exr"

    dataset_reader = get_dataset_reader(
        path=dataset.source_path,
        images_dir=dataset.images,
        albedo_dir=dataset.albedo,
        depths_dir=dataset.depths,
        eval=dataset.eval,
        llffhold=dataset.llffhold,
        convert_images_to_linear=convert_images_to_linear,
    )
    return dataset_reader.read().test_cameras, input_images_ext


def render_channel(views, gaussians, pipe, background, gt_source_dir, out_dir, render_ext, gt_ext, colors_activation):
    render_path = os.path.join(out_dir, "renders")
    makedirs(render_path, exist_ok=True)
    gt_path = None
    if gt_source_dir is not None:
        gt_path = os.path.join(out_dir, "gt")
        makedirs(gt_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        rendering = render(view, gaussians, pipe, background, colors_activation=colors_activation)["render"]
        save_rendering(rendering, os.path.join(render_path, "{:05d}{}".format(idx, render_ext)), render_ext)
        if gt_path is not None:
            copy(os.path.join(gt_source_dir, view.image_name + gt_ext),
                 os.path.join(gt_path, "{:05d}{}".format(idx, gt_ext)))


def render_full_channel(views, albedo_g, shading_g, residual_g, pipe, background, gt_source_dir, out_dir, ext):
    render_path = os.path.join(out_dir, "renders")
    gt_path = os.path.join(out_dir, "gt")
    makedirs(render_path, exist_ok=True)
    makedirs(gt_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        a = render(view, albedo_g, pipe, background, colors_activation=True)["render"]
        s = render(view, shading_g, pipe, background, colors_activation=False)["render"]
        r = render(view, residual_g, pipe, background, colors_activation=False, enable_shs=True)["render"]
        rendering = a * s + r
        save_rendering(rendering, os.path.join(render_path, "{:05d}{}".format(idx, ext)), ext)
        copy(os.path.join(gt_source_dir, view.image_name + ext),
             os.path.join(gt_path, "{:05d}{}".format(idx, ext)))


def render_test_set(dataset, iteration, albedo_only=False, hypersim_gt_dir=None, eval_subdir="test"):
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    pipe = make_pipe()
    input_images_ext = os.listdir(os.path.join(dataset.source_path, dataset.images))[0][-4:]
    convert_images_to_linear = input_images_ext != ".exr" 

    dataset_reader = get_dataset_reader(
        path=dataset.source_path,
        images_dir=dataset.images,
        albedo_dir=dataset.albedo,
        depths_dir=dataset.depths,
        eval=dataset.eval,
        llffhold=dataset.llffhold,
        convert_images_to_linear=convert_images_to_linear,
    )
    views = dataset_reader.read().test_cameras

    ply_dir = os.path.join(dataset.model_path, "point_cloud", f"iteration_{iteration}")
    out_root = os.path.join(dataset.model_path, eval_subdir, f"ours_{iteration}")
    available = set(os.listdir(ply_dir))

    if albedo_only:
        gaussians = GaussianModel(0)
        gaussians.use_color_activation = True
        gaussians.load_ply(os.path.join(ply_dir, "albedo.ply"))

        channel_name = "albedo_hypersim" if hypersim_gt_dir else "albedo"
        render_albedo_only(
            views,
            gaussians,
            pipe,
            background,
            out_dir=os.path.join(out_root, channel_name),
            hypersim_gt_dir=hypersim_gt_dir,
        )
        return


    for channel in ("albedo", "shading"):
        if f"{channel}.ply" not in available:
            continue
        print(f"\nRendering channel: {channel}")
        gaussians = GaussianModel(0)
        gaussians.use_color_activation = (channel == "albedo")
        gaussians.load_ply(os.path.join(ply_dir, f"{channel}.ply"))

        channel_src_dir = os.path.join(dataset.source_path, channel)
        has_gt = os.path.isdir(channel_src_dir)
        gt_ext = os.listdir(channel_src_dir)[0][-4:] if has_gt else None
        # shading renders are always PNG; other channels match GT when available, else default to PNG
        render_ext = ".png" if (channel == "shading" or not has_gt) else gt_ext

        render_channel(
            views, gaussians, pipe, background,
            gt_source_dir=channel_src_dir if has_gt else None,
            out_dir=os.path.join(out_root, channel),
            render_ext=render_ext,
            gt_ext=gt_ext,
            colors_activation=(channel == "albedo"),
        )

    if {"albedo.ply", "shading.ply", "residual.safetensors"}.issubset(available):
        print("\nRendering channel: full")
        albedo_g = GaussianModel(0)
        albedo_g.use_color_activation = True
        albedo_g.load_ply(os.path.join(ply_dir, "albedo.ply"))

        shading_g = GaussianModel(0)
        shading_g.load_ply(os.path.join(ply_dir, "shading.ply"))

        residual_g = GaussianModel(sh_degree=3, grayscale_dc=True)
        residual_g.load_safetensors(os.path.join(ply_dir, "residual.safetensors"))

        render_full_channel(
            views, albedo_g, shading_g, residual_g, pipe, background,
            gt_source_dir=os.path.join(dataset.source_path, dataset.images),
            out_dir=os.path.join(out_root, "full"),
            ext=input_images_ext,
        )


def view_to_cam(v):
    w, h = int(v.image_width), int(v.image_height)
    fx, fy = float(w / (2.0 * np.tan(v.FoVx * 0.5))), float(h / (2.0 * np.tan(v.FoVy * 0.5)))
    cx, cy = w * 0.5, h * 0.5
    w2c = v.world_view_transform.T.detach().cpu().numpy().astype(np.float32)
    mapping = {
        "w": w, "h": h, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "K": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32),
        "R": w2c[:3, :3], "t": w2c[:3, 3],
    }
    return mapping

def evaluate_mv_consistency(dataset, iteration, step=1, min_overlap=0.1, occ_thresh=0.05, edge_thresh=0.05):
    bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    pipe = make_pipe()

    scene = get_dataset_reader(
        path=dataset.source_path, images_dir=dataset.images, albedo_dir=dataset.albedo,
        depths_dir=dataset.depths, eval=dataset.eval, llffhold=dataset.llffhold,
        convert_images_to_linear=True,
    ).read()
    views = sorted(scene.train_cameras + scene.test_cameras, key=lambda v: v.image_name)
    test_names = {v.image_name for v in scene.test_cameras}

    gaussians = GaussianModel(0)
    gaussians.use_color_activation = True
    gaussians.load_ply(os.path.join(dataset.model_path, "point_cloud", f"iteration_{iteration}", "albedo.ply"))

    cams = [view_to_cam(v) for v in views]
    albedos, depths = [], []
    for v in tqdm(views, desc="Rendering MV albedo + depth"):
        out = render(v, gaussians, pipe, bg, colors_activation=True)
        albedos.append(np.power(out["render"].detach().permute(1, 2, 0).clamp(0, 1).cpu().numpy(), 1.0 / 2.2).astype(np.float32))
        dk = next(k for k in ("depth", "expected_depth", "median_depth", "render_depth", "surf_depth") if k in out)
        inv_depth = out[dk].detach().squeeze().clamp(min=1e-6)
        depths.append((1 / inv_depth).cpu().numpy().astype(np.float32))

    summary, per_pair = {}, {}
    res_list, per_pair[str(step)] = [], {}
    for i in tqdm(range(len(views) - step), desc=f"multi-view consistency (step={step})"):
        if test_names and views[i].image_name not in test_names:
            continue
        j = i + step
        warped, mask = reproject_view(cams[i], cams[j], depths[i], depths[j], albedos[j], occ_thresh=occ_thresh, edge_thresh=edge_thresh)
        if mask.mean() < min_overlap:
            continue
        res = compute_mv_metrics(albedos[i], warped, mask)
        per_pair[str(step)][f"{views[i].image_name}__to__{views[j].image_name}"] = res
        if res["mod_m"] > 0:
            res_list.append(res)

    summary[str(step)] = {"num_pairs": len(res_list), **{m: float(np.mean([r[m] for r in res_list])) for m in ("overlap", "rmse", "mae", "psnr", "lpips") if res_list}}

    for name, data in (("mv_albedo_results.json", summary), ("mv_albedo_per_pair.json", per_pair)):
        with open(os.path.join(dataset.model_path, name), "w") as fp:
            json.dump(data, fp, indent=True)

def compute_metrics(model_path, gamma_correct=False, srgb_input=False, eval_subdir="test", results_prefix="", align_scale=False):
    full_dict, per_view_dict = {}, {}
    test_dir = os.path.join(model_path, eval_subdir)
    print("\nScene:", model_path)

    for method in os.listdir(test_dir):
        method_dir = os.path.join(test_dir, method)
        print("Method:", method)
        for channel in os.listdir(method_dir):
            gt_dir = os.path.join(method_dir, channel, "gt")
            if not os.path.isdir(gt_dir):
                print(f"\n Channel: {channel} — no GT, skipping")
                continue
            print("\n Channel:", channel)
            key = f"{method}_{channel}"
            full_dict[key] = {}
            per_view_dict[key] = {}

            renders, gts, names = read_images(
                os.path.join(method_dir, channel, "renders"),
                gt_dir,
                gamma_correct=gamma_correct,
                convert_gt_to_linear=(srgb_input and not channel.startswith("albedo")),
            )

            ssims, psnrs, lpipss = [], [], []
            for r, g in tqdm(zip(renders, gts), total=len(renders), desc="Metric evaluation progress"):
                if align_scale:
                    scale = (r * g).sum(dim=(-2, -1), keepdim=True) / ((r * r).sum(dim=(-2, -1), keepdim=True) + 1e-8)
                    r = (r * scale).clamp(0.0, 1.0)
                    g = g.clamp(0.0, 1.0)
                ssims.append(ssim(r, g))
                psnrs.append(psnr(r, g))
                lpipss.append(lpips(r, g, net_type="vgg"))

            print("  SSIM : {:>12.7f}".format(torch.tensor(ssims).mean()))
            print("  PSNR : {:>12.7f}".format(torch.tensor(psnrs).mean()))
            print("  LPIPS: {:>12.7f}".format(torch.tensor(lpipss).mean()))
            print("")

            full_dict[key].update({
                "SSIM": torch.tensor(ssims).mean().item(),
                "PSNR": torch.tensor(psnrs).mean().item(),
                "LPIPS": torch.tensor(lpipss).mean().item(),
            })
            per_view_dict[key].update({
                "SSIM": {n: v for v, n in zip(torch.tensor(ssims).tolist(), names)},
                "PSNR": {n: v for v, n in zip(torch.tensor(psnrs).tolist(), names)},
                "LPIPS": {n: v for v, n in zip(torch.tensor(lpipss).tolist(), names)},
            })

    with open(os.path.join(model_path, f"{results_prefix}results.json"), "w") as fp:
        json.dump(full_dict, fp, indent=True)
    with open(os.path.join(model_path, f"{results_prefix}per_view.json"), "w") as fp:
        json.dump(per_view_dict, fp, indent=True)


if __name__ == "__main__":
    parser = ArgumentParser(description="Render the test set and compute metrics on it")
    model = ModelParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--gamma_correct", action="store_true")
    parser.add_argument("--skip_render", action="store_true")
    parser.add_argument("--skip_metrics", action="store_true")
    parser.add_argument("--quiet", action="store_true")

    # new flags for albedo and gt Hypersim eval
    parser.add_argument("--albedo_only", action="store_true")
    parser.add_argument("--hypersim_gt_dir", type=str, default=None)
    parser.add_argument("--align_scale", action="store_true")
    parser.add_argument("--mv_metrics", action="store_true")
    parser.add_argument("--mv_step", type=int, default=1)
    args = get_combined_args(parser)

    hypersim_gt_dir = getattr(args, "hypersim_gt_dir", None)
    albedo_only = getattr(args, "albedo_only", False)
    align_scale = getattr(args, "align_scale", False)
    mv_metrics = getattr(args, "mv_metrics", False)
    mv_step = getattr(args, "mv_step", 1)

    print("Evaluating", args.model_path)

    safe_state(args.quiet)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    dataset = model.extract(args)

    if albedo_only:
        eval_subdir = "test_albedo_hypersim" if hypersim_gt_dir else "test_albedo"
        results_prefix = "albedo_hypersim_" if hypersim_gt_dir else "albedo_"
    else:
        eval_subdir = "test"
        results_prefix = ""

    if not args.skip_render:
        with torch.no_grad():
            render_test_set(dataset, args.iteration, albedo_only=albedo_only, hypersim_gt_dir=hypersim_gt_dir, eval_subdir=eval_subdir)

    if not args.skip_metrics:
        compute_metrics(dataset.model_path, args.gamma_correct, dataset.srgb_input, eval_subdir=eval_subdir, results_prefix=results_prefix, align_scale=align_scale)

    if mv_metrics:
        with torch.no_grad():
            evaluate_mv_consistency(dataset, args.iteration, step=mv_step)
