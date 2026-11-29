# down-weight pixels where predictions disagree across views
# add baseline repo to path
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "intr_decomp_3dgs"))

import torch
import lpips
from intr_decomp_3dgs.scene import Camera, Scene, GaussianModel
from intr_decomp_3dgs.gaussian_renderer import render
from intr_decomp_3dgs.arguments import PipelineParams
from intr_decomp_3dgs.utils.graphics_utils import fov2focal

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_LPIPS_FN = lpips.LPIPS(net="vgg", spatial=True).to(_DEVICE).eval()
_LPIPS_FN.requires_grad_(False)

@torch.no_grad()
def generate_confidence_maps(vp: Camera, scene: Scene, albedo_gaussians: GaussianModel, pipe: PipelineParams, background: torch.Tensor, clamp_albedo: bool) -> torch.Tensor:
    # take scene (for all the cameras), and the camera/viewpoint
    # get cameras within certain distance
    # warp them to origina;
    # find differences between them

    vp_depth = get_depth(vp, albedo_gaussians, pipe, background)
    vp_albedo = vp.gt_albedo.to(_DEVICE)
    if clamp_albedo:  
        vp_albedo = torch.clamp(vp_albedo, 0.0, 1.0)
    _, h, w = vp_albedo.shape

    nearby_cams = get_nearby_cams(vp, scene) 
    if not nearby_cams:
        return torch.ones((1, h, w), device=vp_albedo.device, dtype=vp_albedo.dtype)

    depths_tgt_lst = []
    albedos_tgt_lst = []

    for cam in nearby_cams:
        depths_tgt_lst.append(get_depth(cam, albedo_gaussians, pipe, background))
        cam_albedo = cam.gt_albedo.to(device=vp_albedo.device, dtype=vp_albedo.dtype)
        if clamp_albedo:
            cam_albedo = torch.clamp(cam_albedo, 0.0, 1.0)
        albedos_tgt_lst.append(cam_albedo)

    depths_tgt = torch.stack(depths_tgt_lst, dim=0)
    albedos_tgt = torch.stack(albedos_tgt_lst, dim=0)

    wnv, wnm = reproject_views(vp, nearby_cams, vp_depth, depths_tgt, albedos_tgt)

    conf_map = get_conf_map(vp_albedo, wnv, wnm)

    return conf_map


def get_nearby_cams(vp: Camera, scene: Scene, rad_ratio: float = 0.75, min_angle: float = 0.5, max_cams: int = 5) -> list[Camera]:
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
    inv_depth: torch.Tensor = out["depth"] # (1, H, W)
    depth_map = torch.where(inv_depth > 1e-6, 1.0 / inv_depth.clamp(min=1e-6), torch.zeros_like(inv_depth))
    return depth_map


# for taking multiple Camera types rather than a dict
def reproject_views(cam_src: Camera, cams_tgt: list[Camera], depth_src: torch.Tensor, depths_tgt: torch.Tensor, albedos_tgt: torch.Tensor, occ_thresh: float = 0.05, edge_thresh: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    # BACKWARD warp target albedo into source camera pov where center is 0.5 because colmap does 0-1
    # need to be in the right shape
    if depth_src.ndim == 3:
        depth_src = depth_src.squeeze(0)
    if depths_tgt.ndim == 3:
        depths_tgt = depths_tgt.unsqueeze(1)
    

    device = depth_src.device
    dtype = depth_src.dtype
    h, w = depth_src.shape
    _, _, h_tgt, w_tgt = depths_tgt.shape
    batch_size = len(cams_tgt) # K

    fx_s = float(fov2focal(cam_src.FoVx, w))
    fy_s = float(fov2focal(cam_src.FoVy, h))
    cx_s = w / 2.0
    cy_s = h / 2.0

    # back project source pixel centers (+0.5) to camera coords in 3d world
    # swapped horizontal and vertical
    v, u = torch.meshgrid(torch.arange(h, device=device, dtype=dtype) + 0.5, torch.arange(w, device=device, dtype=dtype) + 0.5, indexing="ij")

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
    
    w2v_tgts = torch.stack([c.world_view_transform for c in cams_tgt], dim=0).to(device=device, dtype=dtype)  # (K, 4, 4)
    src_to_tgts = torch.linalg.inv(w2v_src).unsqueeze(0) @ w2v_tgts # (K, 4, 4)
    
    pts_j = torch.stack([pts_i @ src_to_tgts[k, :3, :3] + src_to_tgts[k, 3, :3] for k in range(batch_size)], dim=0)

    fx_t = torch.tensor([fov2focal(c.FoVx, w_tgt) for c in cams_tgt], device=device, dtype=dtype).view(batch_size, 1, 1)
    fy_t = torch.tensor([fov2focal(c.FoVy, h_tgt) for c in cams_tgt], device=device, dtype=dtype).view(batch_size, 1, 1)
    cx_t = w_tgt / 2.0
    cy_t = h_tgt / 2.0

    # project onto target pixel indices and switch to opencv indexing
    X_j, Y_j, Z_j = pts_j[..., 0], pts_j[..., 1], pts_j[..., 2]

    # keep jumps below threshold
    z_tgt_safe = Z_j.clamp(min=1e-4)

    # continuous coords in tgt
    u_cont = fx_t * (X_j / z_tgt_safe) + cx_t
    v_cont = fy_t * (Y_j / z_tgt_safe) + cy_t 

    # to get the pixel centers right
    grid_x = (2.0 * u_cont / w_tgt) - 1.0
    grid_y = (2.0 * v_cont / h_tgt) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)

    # last bit of conversion
    # take target pixels and sample from target pixels onto source view
    sampled_z_tgt = torch.nn.functional.grid_sample(depths_tgt, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(1)  
    warped_albedo = torch.nn.functional.grid_sample(albedos_tgt, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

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
    not_occluded = (sampled_z_tgt > 1e-4) & ((torch.abs(Z_j - sampled_z_tgt) / z_tgt_safe) < occ_thresh)
    not_edge = ((depth_src > 1e-4) & ((grad_mag / depth_src.clamp(min=1e-4)) < edge_thresh)).unsqueeze(0)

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
    lpips_map = _LPIPS_FN(warped_temp, vp_large, normalize=True).squeeze(1)

    # error to conf 
    conf_mae = torch.exp(-a_mae * mae)
    conf_lpips = torch.exp(-a_lpips * lpips_map)
    conf_per_view = w * conf_mae + (1.0 - w) * conf_lpips

    # don't want to assign values to pixels that don't appear twice
    valid_counts = masks_f.sum(dim=0, keepdim=True)  # (1, H, W)
    conf_avg = (conf_per_view * masks_f).sum(dim=0, keepdim=True) / valid_counts.clamp(min=1.0)

    conf_map = torch.where(valid_counts > 0, conf_avg, 1.0).to(dtype=out_dtype)

    return conf_map


