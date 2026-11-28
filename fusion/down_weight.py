# down-weight pixels where predictions disagree across views
# add baseline repo to path
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "intr_decomp_3dgs"))

import torch
import lpips
import numpy as np
from intr_decomp_3dgs.scene import Camera, Scene, GaussianModel
from intr_decomp_3dgs.gaussian_renderer import render
from intr_decomp_3dgs.arguments import PipelineParams
from intr_decomp_3dgs.utils.graphics_utils import fov2focal

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_LPIPS_FN = lpips.LPIPS(net="vgg", spatial=True).to(_DEVICE).eval()

def generate_confidence_maps(vp: Camera, scene: Scene, albedo_gaussians: GaussianModel, pipe: PipelineParams, background: torch.Tensor) -> torch.Tensor:
    # take scene (for all the cameras), and the camera/viewpoint
    # get cameras within certain distance
    # warp them to origina;
    # find differences between them

    vp_depth = get_depth(vp, albedo_gaussians, pipe, background)

    vp.set_active_layer("albedo")
    vp_albedo = vp.gt_active()

    nearby_cams = get_nearby_cams(vp, scene) 

    warped_nearby_cams: list[tuple[torch.Tensor, torch.Tensor]] = [] # warped, M
    for cam in nearby_cams:
        cam_depth = get_depth(cam, albedo_gaussians, pipe, background)
        cam.set_active_layer("albedo")
        cam_albedo = cam.gt_active()
        warped_view, mask = reproject_view(vp, cam, vp_depth, cam_depth, cam_albedo)

        warped_nearby_cams.append((warped_view, mask))
    
    wnv_stacked = torch.stack(warped_nearby_cams[0])
    wnm_stacked = torch.stack(warped_nearby_cams[1])
    conf_map = get_conf_map(vp_albedo, wnv_stacked, wnm_stacked)

    return conf_map


def get_nearby_cams(vp: Camera, scene: Scene, rad_ratio: float = 0.25, min_angle: float = 0.5, max_cams: int = 5) -> list[Camera]:
    # return up to max_cams nearby cams within rad_ratio*cameras radius of the vp with cos angle max 0.5
    # distance were allowing from center of vp
    max_dist = rad_ratio * scene.cameras_extent
    vp_pos = vp.camera_center

    # forward axis in world space to compare the directopn cameras are looking
    vp_fwd = torch.nn.functional.normalize(vp.world_view_transform[:3, 2], dim=0)

    candidates: list[tuple[float, Camera]] =[]

    for cam in scene.getTrainCameras():
        if cam is vp or cam.image_name == vp.image_name:
            continue
        dist = float(torch.norm(cam.camera_center - vp_pos))
        if dist < 1e-5 or dist > max_dist:
            continue

        cam_fwd = torch.nn.functional.normalize(cam.world_view_transform[:3, 2], dim=0)
        if float(torch.dot(vp_fwd, cam_fwd)) < min_angle:
            continue

        candidates.append((dist, cam))

    candidates.sort(key=lambda x: x[0])
    return [cam for _, cam in candidates[:max_cams]]



def get_depth(vp: Camera, gaussians: GaussianModel, pipe: PipelineParams, bg_color: torch.Tensor) -> torch.Tensor:
    out = render(vp, gaussians, pipe, bg_color)
    depth_map: torch.Tensor = out["depth"] # (1, H, W)
    return depth_map


# for taking Camera type rather than dict
def reproject_view(cam_src: Camera, cam_tgt: Camera, depth_src: np.ndarray, depth_tgt: np.ndarray, albedo_tgt: np.ndarray, occ_thresh: float = 0.05, edge_thresh: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    # BACKWARD warp target albedo into source camera pov where center is 0.5 because colmap does 0-1
    # need to be in the right shape
    if depth_src.ndim == 3:
        depth_src = depth_src.squeeze(0)
    if depth_tgt.ndim == 3:
        depth_tgt = depth_tgt.squeeze(0)
    

    device = depth_src.device
    dtype = depth_src.dtype
    h, w = depth_src.shape
    h_tgt, w_tgt = depth_tgt.shape

    fx_s = float(fov2focal(cam_src.FoVx, w))
    fy_s = float(fov2focal(cam_src.FoVy, h))
    cx_s = w / 2.0
    cy_s = h / 2.0

    fx_t = float(fov2focal(cam_tgt.FoVx, w_tgt))
    fy_t = float(fov2focal(cam_tgt.FoVy, h_tgt))
    cx_t = w_tgt / 2.0
    cy_t = h_tgt / 2.0

    # back project source pixel centers (+0.5) to camera coords in 3d world
    # swapped horizontal and vertical
    v, u = torch.meshgrid(torch.arange(h, device=device, dtype=dytpe) + 0.5, torch.arange(w, device=device, dtype=dtype) + 0.5, indexing="ij")

    # pixel centers for every pixel in view
    # shift center
    u_cent = u - cx_s
    v_cent = v - cy_s
    # to normalised camera coords
    x_norm = u_cent / fx_s
    y_norm = v_cent / fy_s
    # scale ray by planar depth
    X_i = x_norm * depth_src
    Y_i = y_norm * depth_src

    pts_i = torch.stack([X_i, Y_i, depth_src], dim=-1)  # (H, W, 3)

    # source camera -> target camera
    w2v_src = cam_src.world_view_transform.to(device=device, dtype=dtype)
    w2v_tgt = cam_tgt.world_view_transform.to(device=device, dtype=dtype)
    src_to_tgt = torch.linalg.inv(w2v_src) @ w2v_tgt
    pts_j = pts_i @ src_to_tgt[:3, :3] + src_to_tgt[3, :3]  # (H, W, 3)

    # keep jumps below threshold
    z_safe = torch.clamp(depth_src, 1e-4)

    # project onto target pixel indices and switch to opencv indexing
    X_j, Y_j, Z_j = pts_j[..., 0], pts_j[..., 1], pts_j[..., 2]

    # continuous coords in tgt
    u_cont = fx_t * (X_j / z_safe) + cx_t
    v_cont = fy_t * (Y_j / z_safe) + cy_t 

    # to get the pixel centers right
    grid_x = (2.0 * u_cont / w_tgt) - 1.0
    grid_y = (2.0 * v_cont / h_tgt) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0) # (1, H, W, 2)

    # last bit of conversion
    # take target pixels and sample from target pixels onto source view
    sampled_z_tgt = torch.nn.functional.grid_sample(depth_tgt[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0).squeeze(0)  # (H, W)
    warped_albedo = torch.nn.functional.grid_sample(albedo_tgt.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0) # (3, H, W)

    # depth jumps to right and down
    gx = torch.zeros_like(depth_src)
    gy = torch.zeros_like(depth_src)
    gx[:, :-1] = depth_src[:, 1:] - depth_src[:, :-1]
    gy[:-1, :] = depth_src[1:, :] - depth_src[:-1, :]
    grad_mag = torch.sqrt(gx**2 + gy**2)

    u_j = u_cont - 0.5
    v_j = v_cont - 0.5
    # in front of camera in image
    in_bounds = (Z_j > 1e-4) & (u_j >= 0) & (u_j <= w_tgt - 1) & (v_j >= 0) & (v_j <= h_tgt - 1)
    # difference in depth means its occluded
    not_occluded = (sampled_z_tgt > 1e-4) & (torch.abs(Z_j - sampled_z_tgt) / Z_j < occ_thresh)
    not_edge = (depth_src > 1e-4) & ((grad_mag / z_safe) < edge_thresh)

    M = in_bounds & not_occluded & not_edge
    return warped_albedo, M


@torch.no_grad()
def get_conf_map(vp_albedo: torch.Tensor, warped_views: torch.Tensor, masks: torch.Tensor, a_mae: float = 6.0, a_lpips: float = 4.0, w: float = 0.5) -> torch.Tensor:
    # conf map needs to be a torch.Tensor with same: 
    # device and dtype of image and gt_image
    # shape (1, H, W)
    # generated inside torch no grad block

    # using mae and lpips to balance human perception and pixel level accuracy

    if vp_albedo.ndim == 4:
        vp_albedo = vp_albedo.squeeze(0)
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    # its easier if they're a standard format


    device = vp_albedo.device
    out_dtype = vp_albedo.dtype
    _, h, w_img = vp_albedo.shape

    # all empty then give up
    if warped_views.numel() == 0 or masks.numel() == 0:
        return torch.ones((1, h, w_img), device=device, dtype=out_dtype)
    
    # needs to be compatible with VGG
    vp_f = vp_albedo.float()
    warped_f = warped_views.to(device=device, dtype=torch.float32)
    masks_b = masks.to(device=device, dtype=torch.bool)
    masks_f = masks_b.float()

    # mae 
    # stretch
    vp_large = vp_f.unsqueeze(0).expand_as(warped_f)
    mae = (vp_large - warped_f).abs().mean(dim=1)

    # lpips
    warped_temp = torch.where(masks_b.unsqueeze(1), warped_f, vp_large)
    lpips = _LPIPS_FN(warped_temp, vp_large, normalize=True).squeeze(1)

    # error to conf 
    conf_mae = torch.exp(-a_mae * mae)
    conf_lpips = torch.exp(-a_lpips * lpips)
    conf_per_view = w * conf_mae + (1.0 - w) * conf_lpips

    # don't want to assign values to pixels that don't appear twice
    valid_counts = masks_f.sum(dim=0, keepdim=True)  # (1, H, W)
    conf_map = ((conf_per_view * masks_f).sum(dim=0, keepdim=True) / valid_counts.clamp(min=1.0)).to(dtype=out_dtype)

    conf_avg = (conf_per_view * masks_f).sum(dim=0, keepdim=True) / valid_counts.clamp(min=1.0)


