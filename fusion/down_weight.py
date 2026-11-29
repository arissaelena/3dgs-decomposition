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
_CONF_CACHE: dict[str, torch.Tensor] = {}  
_CACHE_KEY: tuple[int, int, int] | None = None 

@torch.no_grad()
def generate_confidence_maps(scene: Scene, albedo_gaussians: GaussianModel, pipe: PipelineParams, background: torch.Tensor, clamp_albedo: bool) -> dict[str, torch.Tensor]:
    # generates ALL maps at once
    # take scene (for all the cameras), and the camera/viewpoint
    # get cameras within certain distance
    # warp them to origina;
    # find differences between them

    train_cams = scene.getTrainCameras()
    if not train_cams:
        return {}

    # we dont need to rerender for each camera averytime it comes up
    # deduplicate work for cameras in multiple others' orbit
    depth_cache: dict[str, torch.Tensor] = {}
    for cam in train_cams:
        out = render(cam, albedo_gaussians, pipe, background)
        inv_depth: torch.Tensor = out["depth"].squeeze(0)
        depth_cache[cam.image_name] = torch.where(
            inv_depth > 1e-6, 1.0 / inv_depth.clamp(min=1e-6), torch.zeros_like(inv_depth)
        )
    # same for albedo
    albedo_cache: dict[str, torch.Tensor] = {}
    for cam in train_cams:
        alb = cam.gt_albedo.to(device=_DEVICE, dtype=torch.float16, non_blocking=True)
        if clamp_albedo:
            alb = torch.clamp(alb, 0.0, 1.0)
        albedo_cache[cam.image_name] = alb

    nearby_map = get_all_nearby_cams(train_cams, scene.cameras_extent)

    uv_cache = {} # cache grids for speedup

    conf_maps  = {}
    for vp in train_cams:
        vp_albedo=  albedo_cache[vp.image_name].float()
        out_dtype = vp.gt_albedo.dtype
        vp_depth = depth_cache[vp.image_name]

        _, h, w = vp_albedo.shape
        nearby_cams = nearby_map[vp.image_name]
        if not nearby_cams:
            conf_maps[vp.image_name] = torch.ones((1, h, w), device=vp_albedo.device, dtype=vp_albedo.dtype)
            continue

        # reuse the grid since its the same for images with same res
        if (h, w) not in uv_cache:
            uv_cache[(h, w)] = torch.meshgrid(torch.arange(h, device=_DEVICE, dtype=torch.float32) + 0.5, torch.arange(w, device=_DEVICE, dtype=torch.float32) + 0.5, indexing="ij")

        depths_tgt = torch.stack([depth_cache[c.image_name] for c in nearby_cams], dim=0)
        albedos_tgt = torch.stack([albedo_cache[c.image_name] for c in nearby_cams], dim=0).float()

        wnv, wnm = reproject_views(vp, nearby_cams, vp_depth, depths_tgt, albedos_tgt, uv_grid=uv_cache[(h, w)])
        conf_maps[vp.image_name] = get_conf_map(vp_albedo, wnv, wnm).to(device=_DEVICE, dtype=out_dtype)

    # clear space
    del depth_cache, albedo_cache, uv_cache
    if _DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return conf_maps


def get_all_nearby_cams(cams: list[Camera], cameras_extent: float, rad_ratio: float = 0.75, min_angle: float = 0.5, max_cams: int = 5) -> dict[str, list[Camera]]:
    # return up to max_cams nearby cams within rad_ratio*cameras radius of the vp with cos angle max 0.5
    # distance were allowing from center of vp
    max_dist = rad_ratio * cameras_extent

    centers = torch.stack([c.camera_center.to(_DEVICE) for c in cams], dim=0)
    # forward axis in world space to compare the directopn cameras are looking
    fwds = torch.nn.functional.normalize(torch.stack([c.world_view_transform[:3, 2].to(_DEVICE) for c in cams], dim=0), dim=-1)

    # all pairs of distances and angles at once - not duplicated per call
    dists = torch.cdist(centers, centers)
    cos_angles = fwds @ fwds.T
    valid = (dists > 1e-5) & (dists <= max_dist) & (cos_angles >= min_angle)
    
    nearby_map = {}
    for i, cam in enumerate(cams):
        valid_idx = torch.nonzero(valid[i], as_tuple=True)[0]
        if valid_idx.numel() == 0:
            nearby_map[cam.image_name] = []
            continue
        order = torch.argsort(dists[i, valid_idx])[:max_cams]
        nearby_map[cam.image_name] = [cams[int(j)] for j in valid_idx[order]]

    return nearby_map



# for taking multiple Camera types rather than a dict
def reproject_views(cam_src: Camera, cams_tgt: list[Camera], depth_src: torch.Tensor, depths_tgt: torch.Tensor, albedos_tgt: torch.Tensor, occ_thresh: float = 0.05, edge_thresh: float = 0.05, uv_grid: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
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
    if uv_grid is None:
        v, u = torch.meshgrid(torch.arange(h, device=device, dtype=dtype) + 0.5, torch.arange(w, device=device, dtype=dtype) + 0.5, indexing="ij")
    else:
        v, u = uv_grid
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
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
        lpips_map = _LPIPS_FN(warped_temp, vp_large, normalize=True).squeeze(1).float()
    
    # error to conf 
    conf_mae = torch.exp(-a_mae * mae)
    conf_lpips = torch.exp(-a_lpips * lpips_map)
    conf_per_view = w * conf_mae + (1.0 - w) * conf_lpips

    # don't want to assign values to pixels that don't appear twice
    valid_counts = masks_f.sum(dim=0, keepdim=True)  # (1, H, W)
    conf_avg = (conf_per_view * masks_f).sum(dim=0, keepdim=True) / valid_counts.clamp(min=1.0)

    conf_map = torch.where(valid_counts > 0, conf_avg, 1.0).to(dtype=out_dtype)

    return conf_map


@torch.no_grad() 
def get_cached_confidence_map(vp: Camera, scene: Scene, albedo_gaussians: GaussianModel, pipe: PipelineParams, background: torch.Tensor, clamp_albedo: bool = False, iteration: int = 1500, refresh_interval: int = 200) -> torch.Tensor:
    global _CONF_CACHE, _CACHE_KEY 
    bucket = max(0, iteration - 1500) // refresh_interval
    key = (id(scene), id(albedo_gaussians), bucket)
    if _CACHE_KEY != key or vp.image_name not in _CONF_CACHE:
        _CONF_CACHE = generate_confidence_maps(scene, albedo_gaussians, pipe, background, clamp_albedo=clamp_albedo)
        _CACHE_KEY = key
    return _CONF_CACHE[vp.image_name]