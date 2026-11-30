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

class ConsensusScorer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scorer = torch.nn.Sequential(
            torch.nn.Linear(7, 32), # uses RGB (3 channels), RGB - mean RGB (3 channels) and log(Z) as inputs (7 total)
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(32, 1),
        )

    def forward(self, per_view_albedo, per_view_z, vis_mask, fallback_rgb):
        vis_f = vis_mask.float().unsqueeze(-1)
        vis_count = vis_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_rgb = (per_view_albedo * vis_f).sum(dim=1, keepdim=True) / vis_count

        log_z = torch.log(per_view_z.clamp(min=1e-3)).unsqueeze(-1)
        feats = torch.cat([per_view_albedo, per_view_albedo - mean_rgb, log_z], dim=-1)  # (gaussian count, camera count, 7)

        logits = self.scorer(feats).squeeze(-1).masked_fill(~vis_mask, -1e9)
        weights = torch.softmax(logits, dim=-1)
        merged = (weights.unsqueeze(-1) * per_view_albedo).sum(dim=1)
        return torch.where(vis_mask.any(dim=-1, keepdim=True), merged, fallback_rgb)

scorer = ConsensusScorer().to("cuda")
optimiser = torch.optim.Adam(scorer.parameters(), lr=1e-3)

def project_gaussians_to_camera(gaussians_xyz, camera):
    pos_2d = torch.cat([gaussians_xyz, torch.ones((len(gaussians_xyz), 1)).to("cuda")], dim=1) @ camera.full_proj_transform 
    ndc_pos = pos_2d[:, :2] / pos_2d[:, 3:4]
    u = (ndc_pos[:, 0] + 1) * 0.5 * camera.image_width
    v = (1 - ndc_pos[:, 1]) * 0.5 * camera.image_height

    z = (torch.cat([gaussians_xyz, torch.ones((len(gaussians_xyz), 1)).to("cuda")], dim=1) @ camera.world_view_transform)[..., 2]

    return u, v, z

def compute_gaussian_albedo_targets(albedo_gaussians, train_cameras, pipe):
    xyz = albedo_gaussians.get_xyz
    gaussian_count = len(xyz)
    camera_count = len(train_cameras)
    device = xyz.device

    with torch.no_grad():
        per_view_albedo = torch.zeros((gaussian_count, camera_count, 3), device=device)
        per_view_z = torch.ones((gaussian_count, camera_count), device=device)
        vis_mask = torch.zeros((gaussian_count, camera_count), dtype=torch.bool, device=device)
        bg = torch.zeros(3, device="cuda")

        for idx, camera in enumerate(train_cameras):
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

            per_view_albedo[valid_idx, idx] = albedo[v[valid_idx].long(), u[valid_idx].long()]
            per_view_z[valid_idx, idx] = z[valid_idx]
            vis_mask[valid_idx, idx] = True

        fallback_rgb = torch.sigmoid(albedo_gaussians._features_dc)[:, 0, :].detach()

    return scorer(per_view_albedo, per_view_z, vis_mask, fallback_rgb)
