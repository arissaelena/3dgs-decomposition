# constrain each gaussian’s albedo to a weighted average of its per-view predictions
import torch
import numpy as np
import math
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
intr_decomp_path = repo_root / "intr_decomp_3dgs"
if str(intr_decomp_path) not in sys.path:
    sys.path.insert(0, str(intr_decomp_path))

from gaussian_renderer import render

def project_gaussians_to_camera(gaussians_xyz, camera):
    pos_2d = torch.cat([gaussians_xyz, torch.ones((len(gaussians_xyz), 1)).to("cuda")], dim=1) @ camera.full_proj_transform 
    ndc_pos = pos_2d[:, :2] / pos_2d[:, 3:4]
    u = (ndc_pos[:, 0] + 1) * 0.5 * camera.image_width
    v = (ndc_pos[:, 1] + 1) * 0.5 * camera.image_height

    z = (torch.cat([gaussians_xyz, torch.ones((len(gaussians_xyz), 1)).to("cuda")], dim=1) @ camera.world_view_transform)[..., 2]

    return u, v, z

def compute_gaussian_albedo_targets(albedo_gaussians, train_cameras, pipe):
    xyz = albedo_gaussians.get_xyz
    accum_colors = torch.zeros(xyz.shape, device="cuda")
    accum_weights = torch.zeros((len(xyz), 1), device="cuda")
    bg = torch.zeros(3, device="cuda")

    for camera in train_cameras:
        u, v, z = project_gaussians_to_camera(xyz, camera)
        H, W = camera.image_height, camera.image_width
        albedo = torch.clamp(camera.gt_active, 0.0, 1.0).cuda().permute(1, 2, 0)
        visible = (v >= 0) & (v < H) & (u >= 0) & (u < W) & (z > 0.1)
        vis_idx = torch.where(visible)[0]
        if len(vis_idx) == 0:
            continue

        u_vis = u[visible].long()
        v_vis = v[visible].long()
        z_vis = z[visible]

        rend_inv_depth = render(camera, albedo_gaussians, pipe, bg)["depth"].squeeze()[v_vis, u_vis]
        rend_z = 1.0 / rend_inv_depth.clamp(min=1e-6)
        valid_depths = (torch.abs(z_vis - rend_z) / rend_z) < 0.05
        valid_idx = vis_idx[valid_depths]
        u_vis = u[valid_idx].long()
        v_vis = v[valid_idx].long()

        sampled_albedo = albedo[v_vis, u_vis]
        # weight by inverse squared depth (closer views have higher pixel resolution)
        w = (1.0 / (z[valid_idx] ** 2)).unsqueeze(1)
        accum_colors[valid_idx] += sampled_albedo * w
        accum_weights[valid_idx] += w

    return torch.where(accum_weights > 0, accum_colors / accum_weights.clamp(min=1e-6), torch.sigmoid(albedo_gaussians._features_dc)[:, 0, :])
