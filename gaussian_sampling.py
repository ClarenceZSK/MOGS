"""Select initialization pixels using mask boundaries, texture and local render residuals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import supervision as sv


ArrayLike = Union[np.ndarray, torch.Tensor]


@dataclass
class QuantityConfig:
    """Pixel selection settings for Gaussian initialization.

    Edge modes are inner, outer and both. Gradient scores use a mask mean,
    mask z-score or local mean. A random sparse ratio overrides the stride.
    When a point limit is set, edges and unfitted pixels have first priority.
    """

    edge_width: int = 2
    edge_mode: str = "inner"
    grad_block_size: int = 3
    rel_grad_threshold: float = 1.5
    sparse_stride: int = 8
    sparse_random_ratio: Optional[float] = None
    gradient_method: str = "mask_mean_ratio"
    include_unfitted_region: bool = True
    unfitted_random_ratio: float = 0.25
    valid_depth_only: bool = True
    max_points: Optional[int] = None
    random_seed: int = 0


def _is_numpy(x: ArrayLike) -> bool:
    return isinstance(x, np.ndarray)


def _to_tensor(x: ArrayLike, *, device: Optional[torch.device] = None, dtype=None) -> torch.Tensor:
    if torch.is_tensor(x):
        t = x
    else:
        t = torch.from_numpy(np.asarray(x))
    if device is not None:
        t = t.to(device)
    if dtype is not None:
        t = t.to(dtype=dtype)
    return t


def _restore_type(x: torch.Tensor, like: Optional[ArrayLike], return_numpy: Optional[bool] = None):
    if return_numpy is None:
        return_numpy = like is not None and _is_numpy(like)
    if return_numpy:
        return x.detach().cpu().numpy()
    return x


def _ensure_2d_mask(mask: ArrayLike, *, device: Optional[torch.device] = None) -> torch.Tensor:
    m = _to_tensor(mask, device=device)
    if m.ndim != 2:
        raise ValueError(f"mask must have shape [H, W], got {tuple(m.shape)}")
    return m.bool()


def _ensure_masks(masks: ArrayLike, *, device: Optional[torch.device] = None) -> torch.Tensor:
    m = _to_tensor(masks, device=device)
    if m.ndim == 2:
        m = m[None, ...]
    if m.ndim != 3:
        raise ValueError(f"masks must have shape [N, H, W] or [H, W], got {tuple(m.shape)}")
    return m.bool()


def _ensure_image_hwc(image: ArrayLike, *, device: Optional[torch.device] = None) -> torch.Tensor:
    img = _to_tensor(image, device=device, dtype=torch.float32)
    if img.ndim != 3:
        raise ValueError(f"image must have shape [H, W, C] or [C, H, W], got {tuple(img.shape)}")

    # Accept CHW or HWC. If first dim is likely channel count, convert to HWC.
    if img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
        img = img.permute(1, 2, 0).contiguous()

    if img.shape[-1] not in (1, 3, 4):
        raise ValueError(f"image channel dimension should be 1, 3, or 4, got {tuple(img.shape)}")

    # Normalize uint8-like images to 0-1. Float images in 0-1 are kept unchanged.
    if img.max() > 2.0:
        img = img / 255.0
    return img


def _odd_kernel_size(k: int) -> int:
    k = int(k)
    if k < 1:
        raise ValueError("kernel/block size must be >= 1")
    # max_pool2d padding is cleanest with odd kernels. For even user inputs such
    # as 4, we still use 4 and asymmetric crop in _dilate_bool.
    return k


def _max_pool_same(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """2D max-pooling with output cropped back to the original H, W.

    Supports both odd and even kernels.
    x shape: [1, 1, H, W]
    """
    k = _odd_kernel_size(kernel_size)
    h, w = x.shape[-2:]
    pad_left = k // 2
    pad_right = k - 1 - pad_left
    pad_top = k // 2
    pad_bottom = k - 1 - pad_top
    x_pad = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0)
    y = F.max_pool2d(x_pad, kernel_size=k, stride=1, padding=0)
    return y[..., :h, :w]


def _dilate_bool(mask: torch.Tensor, width_or_kernel: int) -> torch.Tensor:
    if width_or_kernel <= 0:
        return mask.bool()
    x = mask.float()[None, None]
    return (_max_pool_same(x, width_or_kernel) > 0)[0, 0]


def _erode_bool(mask: torch.Tensor, width: int) -> torch.Tensor:
    if width <= 0:
        return mask.bool()
    # Erosion by width pixels is equivalent to not dilating the background.
    # Kernel is 2*width+1.
    k = 2 * int(width) + 1
    bg_dilated = _dilate_bool(~mask.bool(), k)
    return mask.bool() & (~bg_dilated)


def extract_mask_boundary(
    mask: ArrayLike,
    edge_width: int = 2,
    edge_mode: str = "inner",
    *,
    return_numpy: Optional[bool] = None,
) -> ArrayLike:
    """Extract a controllable-width boundary from a single mask.

    Parameters
    ----------
    mask:
        Boolean or 0/1 array with shape [H, W].
    edge_width:
        Boundary width in pixels.
    edge_mode:
        "inner", "outer", or "both".

    Returns
    -------
    boundary_mask:
        Boolean mask with shape [H, W].
    """
    m = _ensure_2d_mask(mask)
    edge_width = int(edge_width)
    if edge_width < 1:
        raise ValueError("edge_width must be >= 1")

    mode = edge_mode.lower()
    eroded = _erode_bool(m, edge_width)
    inner = m & (~eroded)

    if mode == "inner":
        boundary = inner
    elif mode == "outer":
        # Outer ring width uses a dilation kernel of 2*edge_width+1.
        dilated = _dilate_bool(m, 2 * edge_width + 1)
        boundary = dilated & (~m)
    elif mode == "both":
        dilated = _dilate_bool(m, 2 * edge_width + 1)
        boundary = dilated & (~eroded)
    else:
        raise ValueError('edge_mode must be one of: "inner", "outer", "both"')

    return _restore_type(boundary, mask, return_numpy)


def extract_fitted_mask_edges(
    masks: ArrayLike,
    fitted_indices: Optional[Sequence[int]] = None,
    fitted_valid: Optional[ArrayLike] = None,
    edge_width: int = 2,
    edge_mode: str = "inner",
    *,
    return_numpy: Optional[bool] = None,
) -> Dict[str, ArrayLike]:
    """Extract boundary and interior masks for all fitted geometric masks.

    Either `fitted_indices` or `fitted_valid` can be used to specify which masks
    have successfully fitted geometric models.
    """
    ms = _ensure_masks(masks)
    n, h, w = ms.shape

    if fitted_valid is not None:
        valid = _to_tensor(fitted_valid, device=ms.device).bool().flatten()
        if valid.numel() != n:
            raise ValueError(f"fitted_valid length should be {n}, got {valid.numel()}")
    elif fitted_indices is not None:
        valid = torch.zeros(n, dtype=torch.bool, device=ms.device)
        if len(fitted_indices) > 0:
            idx = torch.as_tensor(list(fitted_indices), dtype=torch.long, device=ms.device)
            valid[idx] = True
    else:
        # If not specified, assume every mask is fitted.
        valid = torch.ones(n, dtype=torch.bool, device=ms.device)

    edge_union = torch.zeros((h, w), dtype=torch.bool, device=ms.device)
    per_inner = torch.zeros_like(ms, dtype=torch.bool)

    for i in range(n):
        if not bool(valid[i]):
            continue
        edge_i = _ensure_2d_mask(extract_mask_boundary(ms[i], edge_width, edge_mode, return_numpy=False))
        edge_union |= edge_i
        per_inner[i] = ms[i] & (~edge_i)

    inner_union = per_inner.any(dim=0)
    fitted_union = ms[valid].any(dim=0) if bool(valid.any()) else torch.zeros((h, w), dtype=torch.bool, device=ms.device)

    out = {
        "per_mask_inner": per_inner,
        "edge_union": edge_union,
        "inner_union": inner_union,
        "fitted_union": fitted_union,
        "fitted_valid": valid,
    }
    return {k: _restore_type(v, masks, return_numpy) for k, v in out.items()}


def compute_color_gradient(image: ArrayLike, *, return_numpy: Optional[bool] = None) -> ArrayLike:
    """Compute Sobel color-gradient magnitude from an RGB/gray image.

    Input image may be HWC or CHW. Output shape is [H, W].
    """
    img = _ensure_image_hwc(image)

    if img.shape[-1] == 1:
        gray = img[..., 0]
    else:
        rgb = img[..., :3]
        # Standard luminance conversion. This is only for gradient calculation.
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    x = gray[None, None]
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=img.device,
        dtype=img.dtype,
    )[None, None]
    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=img.device,
        dtype=img.dtype,
    )[None, None]

    gx = F.conv2d(x, sobel_x, padding=1)[0, 0]
    gy = F.conv2d(x, sobel_y, padding=1)[0, 0]
    grad = torch.sqrt(gx * gx + gy * gy + 1e-12)
    return _restore_type(grad, image, return_numpy)


def _masked_local_mean(value: torch.Tensor, mask: torch.Tensor, block_size: int, eps: float = 1e-6) -> torch.Tensor:
    """Masked local mean for [H, W] tensors."""
    k = int(block_size)
    if k < 1:
        raise ValueError("block_size must be >= 1")
    h, w = value.shape[-2:]
    pad_left = k // 2
    pad_right = k - 1 - pad_left
    pad_top = k // 2
    pad_bottom = k - 1 - pad_top

    v = (value * mask.float())[None, None]
    m = mask.float()[None, None]
    v_pad = F.pad(v, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0)
    m_pad = F.pad(m, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0)

    kernel = torch.ones((1, 1, k, k), dtype=value.dtype, device=value.device)
    s = F.conv2d(v_pad, kernel)[0, 0][..., :h, :w]
    c = F.conv2d(m_pad, kernel)[0, 0][..., :h, :w]
    return s / (c + eps)


def compute_inner_relative_gradient(
    image: ArrayLike,
    masks: ArrayLike,
    fitted_indices: Optional[Sequence[int]] = None,
    fitted_valid: Optional[ArrayLike] = None,
    edge_width: int = 2,
    edge_mode: str = "inner",
    block_size: int = 3,
    method: str = "mask_mean_ratio",
    eps: float = 1e-6,
    *,
    return_numpy: Optional[bool] = None,
) -> Dict[str, ArrayLike]:
    """Compute relative gradient change only inside fitted-mask interiors.

    Returns the relative gradient score for fitted-mask interiors.
    """
    img = _ensure_image_hwc(image)
    ms = _ensure_masks(masks, device=img.device)
    _, h, w = ms.shape
    if img.shape[:2] != (h, w):
        raise ValueError(f"image shape {tuple(img.shape[:2])} does not match masks shape {(h, w)}")

    edges = extract_fitted_mask_edges(
        ms,
        fitted_indices=fitted_indices,
        fitted_valid=fitted_valid,
        edge_width=edge_width,
        edge_mode=edge_mode,
        return_numpy=False,
    )
    per_inner = edges["per_mask_inner"]
    n = len(per_inner)
    inner_union = edges["inner_union"]
    valid = edges["fitted_valid"]

    grad = _to_tensor(compute_color_gradient(img, return_numpy=False), device=img.device, dtype=torch.float32)
    rel = torch.zeros((h, w), dtype=torch.float32, device=img.device)

    method = method.lower()
    if method not in {"mask_mean_ratio", "mask_zscore", "local_mean_ratio"}:
        raise ValueError('method must be "mask_mean_ratio", "mask_zscore", or "local_mean_ratio"')

    if method == "local_mean_ratio":
        local_mean = _masked_local_mean(grad, inner_union, block_size=block_size, eps=eps)
        rel = torch.where(inner_union, grad / (local_mean + eps), torch.zeros_like(grad))
    else:
        for i in range(n):
            if not bool(valid[i]):
                continue
            inner_i = per_inner[i]
            pix = grad[inner_i]
            if pix.numel() == 0:
                continue
            mean_i = pix.mean()
            if method == "mask_mean_ratio":
                score_i = grad / (mean_i + eps)
            else:
                score_i = (grad - mean_i) / (pix.std(unbiased=False) + eps)
            # For overlapping masks, keep the larger relative score.
            rel = torch.where(inner_i, torch.maximum(rel, score_i), rel)

    return {"relative_gradient": _restore_type(rel, image, return_numpy)}


def uniform_sparse_sample_mask(
    mask: ArrayLike,
    stride: int = 8,
    random_ratio: Optional[float] = None,
    random_seed: int = 0,
    *,
    return_numpy: Optional[bool] = None,
) -> ArrayLike:
    """Sparse sampling inside a boolean mask.

    If random_ratio is None, deterministic grid sampling is used.
    If random_ratio is set, random sampling with that probability is used.
    """
    m = _ensure_2d_mask(mask)
    h, w = m.shape

    if random_ratio is not None:
        ratio = float(random_ratio)
        if not (0.0 < ratio <= 1.0):
            raise ValueError("random_ratio must be in (0, 1]")
        gen = torch.Generator(device=m.device)
        gen.manual_seed(int(random_seed))
        keep = torch.rand((h, w), device=m.device, generator=gen) < ratio
        out = m & keep
    else:
        stride = int(stride)
        if stride < 1:
            raise ValueError("stride must be >= 1")
        yy, xx = torch.meshgrid(
            torch.arange(h, device=m.device),
            torch.arange(w, device=m.device),
            indexing="ij",
        )
        grid = ((yy % stride) == 0) & ((xx % stride) == 0)
        out = m & grid

    return _restore_type(out, mask, return_numpy)


def random_sample_mask_exact(
    mask: ArrayLike,
    sample_ratio: float = 0.25,
    random_seed: int = 0,
    *,
    return_numpy: Optional[bool] = None,
) -> ArrayLike:
    """Randomly sample an exact ratio of pixels from a boolean mask.

    This matches the old new-Gaussian style more closely than Bernoulli
    sampling: collect all candidate pixels, randomly permute them, then keep
    `round(N * sample_ratio)` pixels. With sample_ratio=0.25, exactly about
    1/4 of the candidate pixels are selected.
    """
    m = _ensure_2d_mask(mask)
    ratio = float(sample_ratio)
    if ratio <= 0.0:
        out = torch.zeros_like(m, dtype=torch.bool)
        return _restore_type(out, mask, return_numpy)
    if ratio >= 1.0:
        return _restore_type(m.clone(), mask, return_numpy)

    coords = torch.nonzero(m, as_tuple=False)
    n = int(coords.shape[0])
    if n == 0:
        out = torch.zeros_like(m, dtype=torch.bool)
        return _restore_type(out, mask, return_numpy)

    keep_n = int(round(n * ratio))
    keep_n = max(1, min(n, keep_n))

    gen = torch.Generator(device=m.device)
    gen.manual_seed(int(random_seed))
    perm = torch.randperm(n, device=m.device, generator=gen)[:keep_n]
    keep = coords[perm]

    out = torch.zeros_like(m, dtype=torch.bool)
    out[keep[:, 0], keep[:, 1]] = True
    return _restore_type(out, mask, return_numpy)


def _limit_points_by_priority(
    selected: torch.Tensor,
    priority_map: torch.Tensor,
    max_points: Optional[int],
    random_seed: int = 0,
) -> torch.Tensor:
    """Optionally cap number of selected pixels while preserving priority.

    priority_map larger means more important.
    """
    if max_points is None:
        return selected
    max_points = int(max_points)
    if max_points <= 0:
        raise ValueError("max_points must be positive or None")

    coords = torch.nonzero(selected, as_tuple=False)
    if coords.shape[0] <= max_points:
        return selected

    p = priority_map[selected]
    gen = torch.Generator(device=selected.device)
    gen.manual_seed(int(random_seed))
    # Tiny random jitter avoids always keeping top-left pixels for equal priority.
    jitter = torch.rand(p.shape, device=selected.device, generator=gen) * 1e-4
    score = p.float() + jitter
    keep_idx = torch.topk(score, k=max_points, largest=True).indices
    keep_coords = coords[keep_idx]

    limited = torch.zeros_like(selected)
    limited[keep_coords[:, 0], keep_coords[:, 1]] = True
    return limited


def select_pixels_for_gaussian_init(
    image: ArrayLike,
    masks: ArrayLike,
    fitted_indices: Optional[Sequence[int]] = None,
    fitted_valid: Optional[ArrayLike] = None,
    depth: Optional[ArrayLike] = None,
    config: Optional[QuantityConfig] = None,
    *,
    return_numpy: Optional[bool] = None,
) -> Dict[str, ArrayLike]:
    """Select image pixels where new Gaussians should be initialized.

    Selection rules
    ---------------
    1. Fitted-mask edges -> select every pixel.
    2. Non-geometric-model region, i.e. outside fitted masks -> randomly keep cfg.unfitted_random_ratio pixels.
    3. Fitted-mask interior high relative gradient -> dense local block selection.
    4. Fitted-mask interior low relative gradient -> sparse uniform sampling.

    Returns selected coordinates and their sampling categories.
    """
    cfg = config or QuantityConfig()
    img = _ensure_image_hwc(image)
    ms = _ensure_masks(masks, device=img.device)
    _, h, w = ms.shape
    if img.shape[:2] != (h, w):
        raise ValueError(f"image shape {tuple(img.shape[:2])} does not match masks shape {(h, w)}")

    edge_info = extract_fitted_mask_edges(
        ms,
        fitted_indices=fitted_indices,
        fitted_valid=fitted_valid,
        edge_width=cfg.edge_width,
        edge_mode=cfg.edge_mode,
        return_numpy=False,
    )
    edge_union = edge_info["edge_union"]
    inner_union = edge_info["inner_union"]
    fitted_union = edge_info["fitted_union"]

    rel_info = compute_inner_relative_gradient(
        img,
        ms,
        fitted_indices=fitted_indices,
        fitted_valid=fitted_valid,
        edge_width=cfg.edge_width,
        edge_mode=cfg.edge_mode,
        block_size=cfg.grad_block_size,
        method=cfg.gradient_method,
        return_numpy=False,
    )
    rel_grad = rel_info["relative_gradient"]

    # Randomly sample pixels outside all fitted masks.
    no_model_region = ~fitted_union if cfg.include_unfitted_region else torch.zeros((h, w), dtype=torch.bool, device=img.device)
    no_model_sample = _ensure_2d_mask(
        random_sample_mask_exact(
            no_model_region,
            sample_ratio=cfg.unfitted_random_ratio,
            random_seed=cfg.random_seed,
            return_numpy=False,
        )
    )

    # High-texture region inside fitted masks. Expand seed pixels to a local block
    # so a 3x3/4x4 neighborhood around strong gradient change becomes dense.
    high_seed = inner_union & (rel_grad >= float(cfg.rel_grad_threshold))
    high_texture = _dilate_bool(high_seed, int(cfg.grad_block_size)) & inner_union

    # Low-texture interior: sparse uniform sampling.
    low_texture = inner_union & (~high_texture)
    sparse_inner = _ensure_2d_mask(
        uniform_sparse_sample_mask(
            low_texture,
            stride=cfg.sparse_stride,
            random_ratio=cfg.sparse_random_ratio,
            random_seed=cfg.random_seed,
            return_numpy=False,
        )
    )

    selected = edge_union | no_model_sample | high_texture | sparse_inner

    if depth is not None and cfg.valid_depth_only:
        d = _to_tensor(depth, device=img.device, dtype=torch.float32)
        if d.ndim == 3 and d.shape[-1] == 1:
            d = d[..., 0]
        if d.shape != (h, w):
            raise ValueError(f"depth must have shape [H, W], got {tuple(d.shape)}")
        valid_depth_mask = torch.isfinite(d) & (d > 0)
        selected = selected & valid_depth_mask

    # Priority helps if max_points is set.
    # 4: edge/no-model-sampled; 3: high-texture; 2: sparse interior.
    priority = torch.zeros((h, w), dtype=torch.int16, device=img.device)
    priority = torch.where(sparse_inner, torch.full_like(priority, 2), priority)
    priority = torch.where(high_texture, torch.full_like(priority, 3), priority)
    priority = torch.where(edge_union | no_model_sample, torch.full_like(priority, 4), priority)
    selected = _limit_points_by_priority(selected, priority, cfg.max_points, cfg.random_seed)

    coords_yx = torch.nonzero(selected, as_tuple=False)  # [M, 2], columns: y, x

    # 保留采样类别，供边缘筛选和数量上限使用。重叠时边缘优先。
    y, x = coords_yx.unbind(dim=1)
    reason = torch.full((len(coords_yx),), 4, dtype=torch.int16, device=img.device)
    reason[high_texture[y, x]] = 3
    reason[no_model_sample[y, x]] = 2
    reason[edge_union[y, x]] = 1
    return {
        "coords_yx": _restore_type(coords_yx, image, return_numpy),
        "reason": _restore_type(reason, image, return_numpy),
    }


def pixels_to_camera_points(
    coords_yx: ArrayLike,
    depth: ArrayLike,
    K: ArrayLike,
    c2w: Optional[ArrayLike] = None,
    *,
    return_numpy: Optional[bool] = None,
) -> ArrayLike:
    """Back-project selected pixels to 3D points using absolute depth.

    Parameters
    ----------
    coords_yx:
        Pixel coordinates with shape [M, 2], columns are y, x.
    depth:
        Absolute depth map with shape [H, W].
    K:
        Camera intrinsic matrix, shape [3, 3].
    c2w:
        Optional camera-to-world transform, shape [4, 4]. If provided, output
        points are in world coordinates; otherwise camera coordinates.

    Returns
    -------
    points:
        Tensor/array with shape [M, 3].
    """
    coords = _to_tensor(coords_yx, dtype=torch.long)
    d = _to_tensor(depth, device=coords.device, dtype=torch.float32)
    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]
    k = _to_tensor(K, device=coords.device, dtype=torch.float32)
    if k.shape != (3, 3):
        raise ValueError(f"K must have shape [3, 3], got {tuple(k.shape)}")

    y = coords[:, 0].long()
    x = coords[:, 1].long()
    z = d[y, x]
    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[0, 2], k[1, 2]

    x_cam = (x.float() - cx) / fx * z
    y_cam = (y.float() - cy) / fy * z
    pts = torch.stack([x_cam, y_cam, z], dim=-1)

    if c2w is not None:
        t = _to_tensor(c2w, device=coords.device, dtype=torch.float32)
        if t.shape != (4, 4):
            raise ValueError(f"c2w must have shape [4, 4], got {tuple(t.shape)}")
        ones = torch.ones((pts.shape[0], 1), dtype=pts.dtype, device=pts.device)
        pts_h = torch.cat([pts, ones], dim=-1)
        pts = (pts_h @ t.T)[:, :3]

    return _restore_type(pts, coords_yx, return_numpy)


def build_gaussian_init_candidates(
    image: ArrayLike,
    depth: ArrayLike,
    masks: ArrayLike,
    K: Optional[ArrayLike] = None,
    c2w: Optional[ArrayLike] = None,
    fitted_indices: Optional[Sequence[int]] = None,
    fitted_valid: Optional[ArrayLike] = None,
    config: Optional[QuantityConfig] = None,
    *,
    return_numpy: Optional[bool] = None,
) -> Dict[str, ArrayLike]:
    """Return pixel coordinates, RGB, depth, sampling labels and optional 3D points."""
    cfg = config or QuantityConfig()
    img = _ensure_image_hwc(image)
    d = _to_tensor(depth, device=img.device, dtype=torch.float32)
    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]

    sel = select_pixels_for_gaussian_init(
        img,
        masks,
        fitted_indices=fitted_indices,
        fitted_valid=fitted_valid,
        depth=d,
        config=cfg,
        return_numpy=False,
    )
    coords = sel["coords_yx"].long()
    y, x = coords[:, 0], coords[:, 1]

    rgb = img[y, x, :3] if img.shape[-1] >= 3 else img[y, x, :1].repeat(1, 3)
    dep = d[y, x]

    out: Dict[str, ArrayLike] = {
        "coords_yx": coords,
        "rgb": rgb,
        "depth": dep,
        "reason": sel["reason"],
    }

    if K is not None:
        out["points3d"] = pixels_to_camera_points(coords, d, K, c2w=c2w, return_numpy=False)

    return {k: _restore_type(v, image, return_numpy) for k, v in out.items()}


@dataclass(frozen=True)
class RenderGuidanceConfig:
    """由主文件传入的分块采样设置。"""

    densify_enable: bool
    start_frame_offset: int
    valid_depth_only: bool
    min_region_pixels: int
    grid_n: int
    min_block_source_ratio: float
    min_psnr: float
    min_ssim: float
    max_mae: float
    severe_min_psnr: float
    severe_min_ssim: float
    severe_max_mae: float
    affine_ratio: float
    unfitted_medium_ratio: float
    unfitted_dense_ratio: float
    unfitted_no_trigger_ratio: float
    rgc_quality_transition_width: float
    rgc_quality_medium_half_width: float


def sample_unfitted_pixels_by_block_ratio(unfitted_mask, block_ratio_map, grid_n, random_seed=0):
    """按块内各像素的采样比例分组，随机选择非几何区域的像素。"""
    mask = np.asarray(unfitted_mask).astype(bool)
    ratio_map = np.asarray(block_ratio_map, dtype=np.float32)
    H, W = mask.shape
    if ratio_map.shape != (H, W):
        ratio_map = cv2.resize(ratio_map, (W, H), interpolation=cv2.INTER_NEAREST)

    n = max(1, int(grid_n))
    rng = np.random.default_rng(int(random_seed))
    selected_chunks = []

    for by in range(n):
        y0 = int(round(by * H / n))
        y1 = int(round((by + 1) * H / n))
        for bx in range(n):
            x0 = int(round(bx * W / n))
            x1 = int(round((bx + 1) * W / n))
            block_mask = mask[y0:y1, x0:x1]
            if not block_mask.any():
                continue

            ratio_block = np.asarray(ratio_map[y0:y1, x0:x1], dtype=np.float32)
            block_ratio_vals = ratio_block[block_mask]
            # ratio_map 现在可能在同一块内区分 affine 与 affine_failed，按 ratio 分组采样。
            ratio_keys = np.unique(np.round(block_ratio_vals.astype(np.float32), 6))
            for ratio_key in ratio_keys:
                ratio = float(np.clip(float(ratio_key), 0.0, 1.0))
                sub_mask = block_mask & (np.abs(ratio_block - ratio) <= 1e-6)
                if not sub_mask.any():
                    continue

                if ratio <= 0:
                    continue

                yy, xx = np.where(sub_mask)
                coords = np.stack([yy + y0, xx + x0], axis=1).astype(np.int64)
                if ratio >= 1.0:
                    picked = coords
                else:
                    keep_n = int(round(len(coords) * ratio))
                    if keep_n <= 0 and len(coords) > 0:
                        keep_n = 1
                    keep_n = min(keep_n, len(coords))
                    picked = coords[rng.choice(len(coords), size=keep_n, replace=False)]
                selected_chunks.append(picked)

    if not selected_chunks:
        return np.empty((0, 2), dtype=np.int64)
    return np.concatenate(selected_chunks, axis=0)


def make_quantity_config_for_frame(unfitted_random_ratio=None, random_seed=None,
                                   include_unfitted_region=None, max_points="__global__",
                                   *, base_quantity_config):
    """复制基础采样设置，仅覆盖当前帧需要调整的参数。"""
    return replace(
        base_quantity_config,
        include_unfitted_region=(base_quantity_config.include_unfitted_region
                                 if include_unfitted_region is None else bool(include_unfitted_region)),
        unfitted_random_ratio=(base_quantity_config.unfitted_random_ratio
                               if unfitted_random_ratio is None else float(unfitted_random_ratio)),
        max_points=base_quantity_config.max_points if max_points == "__global__" else max_points,
        random_seed=base_quantity_config.random_seed if random_seed is None else int(random_seed),
    )


def _safe_ssim_score(target_crop, rendered_crop):
    """返回 SSIM 均值；兼容新版/旧版 skimage 参数。"""
    from skimage.metrics import structural_similarity

    try:
        return float(structural_similarity(
            target_crop,
            rendered_crop,
            data_range=1.0,
            channel_axis=2,
        ))
    except TypeError:
        try:
            return float(structural_similarity(
                target_crop,
                rendered_crop,
                data_range=1.0,
                multichannel=True,
            ))
        except Exception:
            return np.nan
    except Exception:
        return np.nan


def _block_sampling_ratio(rendered_rgb, target_rgb, mask, guidance, adaptive_enabled):
    """从局部残差直接得到新增高斯的采样概率。调用方保证 mask 非空。"""
    target = target_rgb.astype(np.float32) / 255.0
    rendered = rendered_rgb.astype(np.float32) / 255.0

    target_pix = target[mask]
    rendered_pix = rendered[mask]
    diff = target_pix - rendered_pix
    mse = float(np.mean(diff ** 2))
    psnr_val = float('inf') if mse <= 1e-12 else float(20.0 * np.log10(1.0 / np.sqrt(mse)))
    mae_val = float(np.mean(np.abs(diff)))

    # SSIM 使用掩膜外接矩形，其余误差只来自掩膜内像素。
    ssim_val = np.nan
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if y1 - y0 >= 7 and x1 - x0 >= 7:
        ssim_val = _safe_ssim_score(target[y0:y1, x0:x1], rendered[y0:y1, x0:x1])

    if not adaptive_enabled:
        if (psnr_val < guidance.severe_min_psnr or mae_val > guidance.severe_max_mae
                or ssim_val < guidance.severe_min_ssim):
            return guidance.unfitted_dense_ratio
        if (psnr_val < guidance.min_psnr or mae_val > guidance.max_mae
                or ssim_val < guidance.min_ssim):
            return guidance.unfitted_medium_ratio
        return guidance.unfitted_no_trigger_ratio

    # 自适应模式将归一化的局部误差连续映射到三个采样锚点。
    terms = []
    if np.isfinite(psnr_val) or np.isposinf(psnr_val):
        terms.append(np.clip((guidance.min_psnr - psnr_val) /
                             (guidance.min_psnr - guidance.severe_min_psnr), 0.0, 1.0))
    if np.isfinite(ssim_val):
        terms.append(np.clip((guidance.min_ssim - ssim_val) /
                             (guidance.min_ssim - guidance.severe_min_ssim), 0.0, 1.0))
    if np.isfinite(mae_val):
        terms.append(np.clip((mae_val - guidance.max_mae) /
                             (guidance.severe_max_mae - guidance.max_mae), 0.0, 1.0))
    low = float(guidance.unfitted_no_trigger_ratio)
    medium = float(guidance.unfitted_medium_ratio)
    high = float(guidance.unfitted_dense_ratio)
    if not terms:
        return high
    u = float(max(terms))
    width = float(guidance.rgc_quality_transition_width)
    half = float(guidance.rgc_quality_medium_half_width)
    if not 0 < width < 0.5 or not low <= medium-half <= medium+half <= high:
        raise ValueError('Invalid RGC quality probability calibration anchors')
    return float(np.interp(u, [0.0, width, 1.0-width, 1.0],
                          [low, medium-half, medium+half, high]))


def rgc_unsupported_region(source_masks):
    """选出有效、非天空且没有几何或仿射支持的区域。"""
    valid = np.asarray(source_masks['valid_depth_mask'], dtype=bool)
    source = np.asarray(source_masks['source_label_map'])
    return (valid & ~np.asarray(source_masks['geometry_mask'], dtype=bool)
            & ~np.asarray(source_masks['affine_mask'], dtype=bool)
            & (source != sv.DEPTH_SOURCE_SKY))


def block_sampling_probabilities(rendered_rgb, target_rgb, source, *, guidance, adaptive_enabled):
    """计算非几何区域新增高斯的采样概率，只返回 H×W 浮点数组。"""
    h, w = target_rgb.shape[:2]
    ratios = np.full((h, w), np.clip(guidance.unfitted_no_trigger_ratio, 0, 1), dtype=np.float32)
    if adaptive_enabled:
        unsupported = rgc_unsupported_region(source)
    elif source['non_geometry_mask'].sum() < guidance.min_region_pixels:
        return ratios

    n = max(1, int(guidance.grid_n))
    for by in range(n):
        y = slice(round(by * h / n), round((by + 1) * h / n))
        for bx in range(n):
            x = slice(round(bx * w / n), round((bx + 1) * w / n))
            block = ratios[y, x]
            if adaptive_enabled:
                mask = unsupported[y, x]
            else:
                # 普通模式按最大来源区域选取规则。几何区域由边缘和梯度控制。
                geometry = source['geometry_mask'][y, x]
                affine = source['affine_mask'][y, x]
                mask = source['affine_failed_mask'][y, x]
                counts = (geometry.sum(), affine.sum(), mask.sum())
                dominant = max(counts)
                if dominant == counts[0] or dominant / block.size < guidance.min_block_source_ratio:
                    continue
                if dominant == counts[1]:
                    block[affine] = np.clip(guidance.affine_ratio, 0, 1)
                    continue
            if mask.any():
                ratio = _block_sampling_ratio(
                    rendered_rgb[y, x], target_rgb[y, x], mask, guidance, adaptive_enabled,
                )
                block[mask] = np.clip(ratio, 0, 1)
    return ratios


__all__ = [
    "QuantityConfig",
    "extract_mask_boundary",
    "extract_fitted_mask_edges",
    "compute_color_gradient",
    "compute_inner_relative_gradient",
    "uniform_sparse_sample_mask",
    "random_sample_mask_exact",
    "select_pixels_for_gaussian_init",
    "pixels_to_camera_points",
    "build_gaussian_init_candidates",
    "RenderGuidanceConfig",
    "sample_unfitted_pixels_by_block_ratio",
    "make_quantity_config_for_frame",
    "rgc_unsupported_region",
    "block_sampling_probabilities",
]
