"""Sample geometry, affine and unsupported pixels for Gaussian initialization.

Masks follow the supervision order. Affine support uses current-frame camera
depths and excludes overlapping masks. Random draws use a local NumPy generator.
"""

from dataclasses import asdict, dataclass
from typing import Optional
import warnings

import numpy as np
import torch

import gaussian_sampling as sampling
import supervision as sv
import triangulation


@dataclass
class AdaptiveInitConfig:
    geometry_floor_probability: Optional[float] = None
    edge_core_probability: float = 0.995
    boundary_total_width: int = 3
    edge_tail_strength: float = 0.05
    edge_tail_sigma: float = 1.25
    gradient_transition_fraction: float = 0.03
    feature_sigma: float = 0.5
    feature_cutoff: float = 1.5
    affine_center: float = 0.18
    affine_halfwidth: float = 0.005
    affine_count_scale: float = 20.0
    affine_error_scale: float = 0.05
    min_depth: float = 0.1
    max_depth: float = 100.0
    relative_depth_epsilon: float = 1e-6
    warn_on_overlap: bool = True


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _shift(array, dy, dx):
    """Translate with zero padding, never wrap image boundaries."""
    h, w = array.shape
    out = np.zeros_like(array)
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    if y1 > y0 and x1 > x0:
        out[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = array[y0:y1, x0:x1]
    return out


def _max_dilate(array, kernel):
    """Match gaussian_sampling._max_pool_same, including its even-kernel alignment."""
    k = max(1, int(kernel))
    before, after = k // 2, k - 1 - k // 2
    h, w = array.shape
    padded = np.pad(array, ((before, after), (before, after)))
    out = np.zeros_like(array)
    for y in range(k):
        for x in range(k):
            np.maximum(out, padded[y:y + h, x:x + w], out=out)
    return out


def _distance_to_seed(seed, cutoff):
    """Exact Euclidean distance inside a small finite support."""
    distance2 = np.full(seed.shape, np.inf, dtype=np.float32)
    radius = max(0, int(np.ceil(cutoff)))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            d2 = dy * dy + dx * dx
            if d2 <= cutoff * cutoff + 1e-9:
                shifted = _shift(seed, dy, dx)
                np.minimum(distance2, np.where(shifted, d2, np.inf), out=distance2)
    return np.sqrt(distance2)


def _boundary_profile(core, region, edge_width, config, floor):
    profile = np.zeros(region.shape, dtype=np.float32)
    tail_width = max(int(config.boundary_total_width), int(edge_width)) - int(edge_width)
    if tail_width > 0 and core.any():
        distance = _distance_to_seed(core, tail_width)
        tail = region & ~core & np.isfinite(distance)
        profile[tail] = config.edge_tail_strength * np.exp(
            -0.5 * (distance[tail] / config.edge_tail_sigma) ** 2
        )
    # The boundary-only probability equals core_probability, before any
    # additional high-gradient/feature evidence raises it further.
    core_score = (config.edge_core_probability - floor) / max(1.0 - floor, 1e-12)
    profile[core & region] = np.clip(core_score, 0.0, 1.0)
    return profile


def _feature_seed(coords, shape, valid_depth):
    seed = np.zeros(shape, dtype=bool)
    if coords is None:
        return seed
    coords = _numpy(coords)
    if coords.size == 0:
        return seed
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    coords = coords[np.isfinite(coords).all(axis=1)]
    # Main already rounds feature observations; preserve that convention.
    coords = np.rint(coords).astype(np.int64)
    inside = (coords[:, 0] >= 0) & (coords[:, 0] < shape[0])
    inside &= (coords[:, 1] >= 0) & (coords[:, 1] < shape[1])
    coords = coords[inside]
    seed[coords[:, 0], coords[:, 1]] = True
    return seed & valid_depth


def _row_records(rows):
    if rows is None:
        return []
    required = {"mask_id", "point_id", "pixel_x", "pixel_y", "Z"}
    if hasattr(rows, "columns") and hasattr(rows, "to_dict"):
        if not required.issubset(set(rows.columns)):
            return []
        return rows.to_dict("records")
    records = list(rows)
    if any(not isinstance(row, dict) or not required.issubset(row) for row in records):
        return []
    return records


def _affine_probabilities(rows, masks, owner, coverage, source, depth, affine, config):
    records = _row_records(rows)
    samples = {}
    seen = set()
    for row in records:
        try:
            values = [float(row[key]) for key in ("mask_id", "point_id", "pixel_x", "pixel_y", "Z")]
        except (TypeError, ValueError, OverflowError):
            continue
        if not np.isfinite(values).all():
            continue
        mid, point_id = int(values[0]), int(values[1])
        # Match supervision's astype(int): truncate, rather than round pixels.
        x, y, z = int(values[2]), int(values[3]), values[4]
        if mid < 0 or mid >= len(masks) or not (0 <= y < depth.shape[0] and 0 <= x < depth.shape[1]):
            continue
        # Real cluster masks are disjoint. For anomalous overlaps there is no
        # trustworthy affine-depth owner; never infer it from overwrite order.
        if coverage[y, x] > 1:
            continue
        if owner[y, x] != mid:
            continue
        dr = float(depth[y, x])
        if source[y, x] != 2 or not affine[y, x] or z <= 0 or not np.isfinite(dr) or dr <= 0:
            continue
        key = (mid, point_id)
        if key in seen:
            continue
        seen.add(key)
        samples.setdefault(mid, []).append((dr - z) / max(z, config.relative_depth_epsilon))

    result = {}
    for mid in np.unique(owner[affine]):
        residuals = np.asarray(samples.get(int(mid), []), dtype=np.float64)
        n = len(residuals)
        e = float(np.sqrt(np.mean(residuals ** 2))) if n else None
        q = n / (n + config.affine_count_scale) * np.exp(
            -0.5 * (e / config.affine_error_scale) ** 2
        ) if n else 0.0
        rate = config.affine_center - config.affine_halfwidth + 2.0 * config.affine_halfwidth * q
        result[int(mid)] = float(rate)
    return result


def _validate_config(config):
    numeric = {key: value for key, value in asdict(config).items()
               if value is not None and not isinstance(value, bool)}
    if not all(np.isfinite(value) for value in numeric.values()):
        raise ValueError("AdaptiveInitConfig values must be finite")
    if not 0 <= config.edge_core_probability <= 1 or not 0 <= config.edge_tail_strength <= 1:
        raise ValueError("Boundary probabilities must be in [0, 1]")
    if not (0 <= config.affine_center - config.affine_halfwidth
            <= config.affine_center + config.affine_halfwidth <= 1):
        raise ValueError("Affine interval must be contained in [0, 1]")
    if config.affine_halfwidth < 0 or config.feature_cutoff < 0 or config.boundary_total_width < 1:
        raise ValueError("Widths/cutoffs must be nonnegative; total boundary width must be positive")
    if any(value <= 0 for value in (config.edge_tail_sigma, config.feature_sigma,
           config.gradient_transition_fraction, config.affine_count_scale,
           config.affine_error_scale, config.relative_depth_epsilon)):
        raise ValueError("Scale parameters must be positive")
    if config.gradient_transition_fraction >= 1:
        raise ValueError("gradient_transition_fraction must be smaller than one")
    if config.min_depth >= config.max_depth:
        raise ValueError("min_depth must be smaller than max_depth")


def select_adaptive_pixels(image, depth, masks, source_label_map, sfm_rows,
                           feature_coords_yx, quantity_config, config=None,
                           block_probability_map=None, selective=False):
    """Sample unique pixels, protecting valid feature points even in selective mode."""
    cfg = config or AdaptiveInitConfig()
    _validate_config(cfg)
    depth = _numpy(depth).astype(np.float64, copy=False)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError("depth must have shape [H,W] or [H,W,1]")
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > cfg.min_depth) & (depth < cfg.max_depth)
    if masks is None:
        masks = np.empty((0, h, w), dtype=bool)
    else:
        masks = _numpy(masks).astype(bool, copy=False)
        if masks.ndim == 2:
            masks = masks[None]
        if masks.ndim != 3 or masks.shape[1:] != (h, w):
            masks = np.empty((0, h, w), dtype=bool)
    owner = np.full((h, w), -1, dtype=np.int32)
    coverage = np.zeros((h, w), dtype=np.int32)
    for mid, mask in enumerate(masks):
        owner[mask] = mid
        coverage += mask
    if source_label_map is None or _numpy(source_label_map).shape != (h, w):
        source = np.zeros((h, w), dtype=np.int16)
    else:
        raw_source = _numpy(source_label_map)
        source = np.where(np.isfinite(raw_source), raw_source, 0).astype(np.int16)
    unowned = ((source == 1) | (source == 2)) & (owner < 0)
    source[unowned] = 0
    geo, affine, sky = valid & (source == 1), valid & (source == 2), source == 4
    third = valid & ~(geo | affine | sky)
    features = _feature_seed(feature_coords_yx, (h, w), valid)

    stride = max(1, int(getattr(quantity_config, "sparse_stride", 8)))
    floor = cfg.geometry_floor_probability
    if floor is None:
        sparse_random_ratio = getattr(quantity_config, "sparse_random_ratio", None)
        floor = 1.0 / (stride * stride) if sparse_random_ratio is None else float(sparse_random_ratio)
    else:
        floor = float(floor)
    if not np.isfinite(floor) or not 0 <= floor <= 1:
        raise ValueError("geometry_floor_probability must be in [0,1]")
    edge_width = max(1, int(getattr(quantity_config, "edge_width", 1)))
    edge_mode = getattr(quantity_config, "edge_mode", "inner")
    threshold = float(getattr(quantity_config, "rel_grad_threshold", 3.0))
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("relative-gradient threshold must be positive")
    block_size = max(1, int(getattr(quantity_config, "grad_block_size", 2)))
    geo_mask_valid = np.array([np.any(geo & (owner == mid)) for mid in range(len(masks))], dtype=bool)
    boundary = np.zeros((h, w), dtype=bool)
    interior = np.zeros((h, w), dtype=bool)
    relative = np.zeros((h, w), dtype=np.float32)
    if geo_mask_valid.any():
        edges = sampling.extract_fitted_mask_edges(masks, fitted_valid=geo_mask_valid,
            edge_width=edge_width, edge_mode=edge_mode, return_numpy=True)
        boundary = _numpy(edges["edge_union"]).astype(bool)
        interior = _numpy(edges["inner_union"]).astype(bool)
        gradient_info = sampling.compute_inner_relative_gradient(image, masks,
            fitted_valid=geo_mask_valid, edge_width=edge_width, edge_mode=edge_mode,
            block_size=block_size, method=getattr(quantity_config, "gradient_method", "mask_mean_ratio"),
            return_numpy=True)
        relative = _numpy(gradient_info["relative_gradient"]).astype(np.float32)

    boundary_score = _boundary_profile(boundary, geo, edge_width, cfg, floor)
    start = threshold * (1.0 - cfg.gradient_transition_fraction)
    gradient_score = np.clip((relative - start) / (threshold - start), 0.0, 1.0)
    gradient_score *= interior
    gradient_score = _max_dilate(gradient_score, block_size) * interior
    feature_distance = _distance_to_seed(features, cfg.feature_cutoff)
    feature_score = np.where(np.isfinite(feature_distance),
        np.exp(-0.5 * (feature_distance / cfg.feature_sigma) ** 2), 0.0).astype(np.float32)
    structure = 1.0 - (1.0 - boundary_score) * (1.0 - gradient_score) * (1.0 - feature_score)
    probability = np.zeros((h, w), dtype=np.float64)
    probability[geo] = floor + (1.0 - floor) * structure[geo]

    affine_rates = _affine_probabilities(sfm_rows, masks, owner, coverage, source, depth, affine, cfg)
    for mid, rate in affine_rates.items():
        probability[affine & (owner == mid)] = rate
    if block_probability_map is None:
        third_probability = float(getattr(quantity_config, "unfitted_random_ratio", 0.30))
        if not np.isfinite(third_probability) or not 0 <= third_probability <= 1:
            raise ValueError("unfitted_random_ratio must be in [0,1]")
        probability[third] = third_probability
    else:
        block_map = _numpy(block_probability_map).astype(np.float64, copy=False)
        if block_map.shape != (h, w):
            raise ValueError("block_probability_map must have full image shape [H,W]")
        probability[third] = np.clip(np.nan_to_num(block_map[third], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    if selective:
        # Limit new points to region boundaries and protected features.
        selective_probability = np.zeros_like(probability)
        for region in (geo, affine):
            if region.any():
                core = _numpy(sampling.extract_mask_boundary(region, edge_width=edge_width,
                    edge_mode=edge_mode, return_numpy=True)).astype(bool)
                b = _boundary_profile(core, region, edge_width, cfg, 0.0)
                selective_probability[region] = b[region]
        probability = selective_probability

    probability[~valid] = 0.0
    probability[features] = 1.0
    probability = np.clip(probability, 0.0, 1.0)
    seed = int(getattr(quantity_config, "random_seed", 0))
    selected = np.random.default_rng(seed).random((h, w)) < probability
    selected |= features
    coords = np.argwhere(selected).astype(np.int64, copy=False)

    if cfg.warn_on_overlap and np.any(coverage > 1):
        warnings.warn("Overlapping mask pixels excluded from affine sampling support.",
                      RuntimeWarning, stacklevel=2)
    print(
        f"  [RGC] geometry={int((selected & geo).sum())}, affine={int((selected & affine).sum())}, "
        f"other={int((selected & ~(geo | affine)).sum())}"
    )
    return coords


@dataclass(frozen=True)
class PointInitializationConfig:
    quantity: sampling.QuantityConfig
    adaptive: AdaptiveInitConfig
    quantity_control_enabled: bool
    adaptive_enabled: bool


def extract_new_points_with_quantity(image, depth, pose_w2c, camera_config, device,
                                     bitmaps=None, sv_log_df=None, quantity_config=None,
                                     sv_source_aux=None, sfm_rows=None, feature_coords_yx=None,
                                     *, initialization):
    """生成新增点。普通采样缺少掩膜或拟合记录时使用全部有效深度。"""
    if initialization.adaptive_enabled and initialization.quantity_control_enabled:
        return extract_new_points_with_adaptive_rgc(
            image, depth, pose_w2c, camera_config, device,
            bitmaps=bitmaps, sv_log_df=sv_log_df, quantity_config=quantity_config,
            sv_source_aux=sv_source_aux, sfm_rows=sfm_rows,
            feature_coords_yx=feature_coords_yx, block_probability_map=None,
            initialization=initialization,
        )
    if not initialization.quantity_control_enabled:
        return triangulation.extract_new_points_from_depth(
            image, depth, pose_w2c, camera_config, device, max_points=None
        )
    if bitmaps is None or sv_log_df is None:
        print("  [Quantity] Missing mask data. Using all valid depth pixels.")
        return triangulation.extract_new_points_from_depth(image, depth, pose_w2c, camera_config, device)

    try:
        device = torch.device(device)
        H, W = image.shape[:2]
        bitmaps_np = np.asarray(bitmaps).astype(bool)
        if bitmaps_np.ndim == 2:
            bitmaps_np = bitmaps_np[None, ...]
        if bitmaps_np.ndim != 3 or bitmaps_np.shape[1:] != (H, W):
            print(f"  [Quantity] Mask shape {bitmaps_np.shape} does not match {(H, W)}. Using all valid depth pixels.")
            return triangulation.extract_new_points_from_depth(image, depth, pose_w2c, camera_config, device)

        fitted_valid = sv.build_fitted_valid_from_supervision_log(sv_log_df, bitmaps_np.shape[0])
        cfg = quantity_config if quantity_config is not None else initialization.quantity
        candidates = sampling.build_gaussian_init_candidates(
            image=image,
            depth=depth,
            masks=bitmaps_np,
            fitted_valid=fitted_valid,
            config=cfg,
            return_numpy=True,
        )

        coords_yx = np.asarray(candidates['coords_yx'], dtype=np.int64)
        if coords_yx.size == 0:
            print("  [Quantity] No pixels selected. Using all valid depth pixels.")
            return triangulation.extract_new_points_from_depth(image, depth, pose_w2c, camera_config, device)

        y_np = coords_yx[:, 0]
        x_np = coords_yx[:, 1]
        image_t = torch.from_numpy(image).float().to(device) / 255.0
        depth_t = torch.from_numpy(depth).float().to(device)
        y = torch.from_numpy(y_np).long().to(device)
        x = torch.from_numpy(x_np).long().to(device)

        Z = depth_t[y, x]
        X = (x.float() - camera_config.cx) * Z / camera_config.fx
        Y = (y.float() - camera_config.cy) * Z / camera_config.fy
        points_cam = torch.stack([X, Y, Z], dim=-1)
        colors = image_t[y, x]

        R_w2c = torch.from_numpy(pose_w2c[:3, :3]).float().to(device)
        t_w2c = torch.from_numpy(pose_w2c[:3, 3]).float().to(device)
        R_c2w = R_w2c.T
        t_c2w = -R_c2w @ t_w2c
        points_world = (R_c2w @ points_cam.T).T + t_c2w

        valid = (Z > 0.1) & (Z < 100.0) & torch.isfinite(Z)
        points_world = points_world[valid]
        colors = colors[valid]
        return points_world.cpu().numpy(), colors.cpu().numpy()

    except Exception as e:
        print(f"  [Quantity] Sampling failed. Using all valid depth pixels. Error: {e}")
        return triangulation.extract_new_points_from_depth(image, depth, pose_w2c, camera_config, device)


def extract_new_points_with_adaptive_rgc(image, depth, pose_w2c, camera_config, device,
                                         bitmaps=None, sv_log_df=None, quantity_config=None,
                                         sv_source_aux=None, sfm_rows=None, feature_coords_yx=None,
                                         block_probability_map=None, selective=False, *, initialization):
    """三分支概率选择；所有入口共用，特征保护与像素去重只执行一次。"""
    if depth is None:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
    cfg = quantity_config if quantity_config is not None else initialization.quantity
    source_map = sv.get_depth_source_label_map(
        bitmaps, sv_log_df, sv_source_aux, image.shape, depth=depth
    )
    coords = select_adaptive_pixels(
        image=image, depth=depth, masks=bitmaps, source_label_map=source_map,
        sfm_rows=sfm_rows, feature_coords_yx=feature_coords_yx,
        quantity_config=cfg, config=initialization.adaptive,
        block_probability_map=block_probability_map, selective=selective,
    )
    return triangulation.backproject_pixels_to_world(
        image, depth, pose_w2c, camera_config, device, coords
    )


def extract_new_points_with_quantity_block_guided(image, depth, pose_w2c, camera_config, device,
                                                  bitmaps=None, sv_log_df=None, quantity_config=None,
                                                  block_ratio_map=None, grid_n=None, sv_source_aux=None,
                                                  sfm_rows=None, feature_coords_yx=None,
                                                  *, initialization, guidance):
    """按局部概率选择新增点。没有分块概率时使用基础采样配置。"""
    if initialization.adaptive_enabled and initialization.quantity_control_enabled:
        return extract_new_points_with_adaptive_rgc(
            image, depth, pose_w2c, camera_config, device,
            bitmaps=bitmaps, sv_log_df=sv_log_df, quantity_config=quantity_config,
            sv_source_aux=sv_source_aux, sfm_rows=sfm_rows,
            feature_coords_yx=feature_coords_yx, block_probability_map=block_ratio_map,
            initialization=initialization,
        )
    if block_ratio_map is None:
        return extract_new_points_with_quantity(
            image, depth, pose_w2c, camera_config, device,
            bitmaps=bitmaps,
            sv_log_df=sv_log_df,
            quantity_config=quantity_config,
            initialization=initialization,
        )

    if not initialization.quantity_control_enabled:
        return triangulation.extract_new_points_from_depth(
            image, depth, pose_w2c, camera_config, device, max_points=None
        )

    # 从渲染引导阶段开始，即使缺少 mask/log，也不能再退回整张图非几何采样；
    # 此时把整张有效深度区域视为非几何区域，并严格按照 block_ratio_map 分块采样。
    if bitmaps is None or sv_log_df is None:
        try:
            unfitted_mask, _, _ = sv.build_unfitted_region_mask(
                bitmaps, sv_log_df, image.shape, depth=depth, source_aux=sv_source_aux,
                valid_depth_only=guidance.valid_depth_only,
            )
            no_model_coords = sampling.sample_unfitted_pixels_by_block_ratio(
                unfitted_mask,
                block_ratio_map,
                grid_n=guidance.grid_n if grid_n is None else grid_n,
                random_seed=int(getattr(quantity_config if quantity_config is not None else initialization.quantity, 'random_seed', initialization.quantity.random_seed)),
            )
            if len(no_model_coords) == 0:
                return (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0, 3), dtype=np.float32),
                )
            return triangulation.backproject_pixels_to_world(image, depth, pose_w2c, camera_config, device, no_model_coords)
        except Exception as e:
            print(f"  [Quantity] Block sampling failed: {e}")
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32),
            )

    try:
        H, W = image.shape[:2]
        bitmaps_np = np.asarray(bitmaps).astype(bool)
        if bitmaps_np.ndim == 2:
            bitmaps_np = bitmaps_np[None, ...]
        if bitmaps_np.ndim != 3 or bitmaps_np.shape[1:] != (H, W):
            print(f"  [Quantity] Unexpected mask shape {bitmaps_np.shape}. Using block sampling only.")
            unfitted_mask, _, _ = sv.build_unfitted_region_mask(
                None, None, image.shape, depth=depth, source_aux=sv_source_aux,
                valid_depth_only=guidance.valid_depth_only,
            )
            no_model_coords = sampling.sample_unfitted_pixels_by_block_ratio(
                unfitted_mask,
                block_ratio_map,
                grid_n=guidance.grid_n if grid_n is None else grid_n,
                random_seed=int(getattr(quantity_config if quantity_config is not None else initialization.quantity, 'random_seed', initialization.quantity.random_seed)),
            )
            if len(no_model_coords) == 0:
                return (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0, 3), dtype=np.float32),
                )
            return triangulation.backproject_pixels_to_world(image, depth, pose_w2c, camera_config, device, no_model_coords)

        fitted_valid = sv.build_fitted_valid_from_supervision_log(sv_log_df, bitmaps_np.shape[0])
        base_cfg = quantity_config if quantity_config is not None else initialization.quantity

        # 1) 只处理几何区域，避免与下方分块采样重复。
        geom_cfg = sampling.make_quantity_config_for_frame(
            unfitted_random_ratio=0.0,
            random_seed=getattr(base_cfg, 'random_seed', initialization.quantity.random_seed),
            include_unfitted_region=False,
            max_points=None,
            base_quantity_config=initialization.quantity,
        )
        geom_candidates = sampling.build_gaussian_init_candidates(
            image=image,
            depth=depth,
            masks=bitmaps_np,
            fitted_valid=fitted_valid,
            config=geom_cfg,
            return_numpy=True,
        )
        geom_coords = np.asarray(geom_candidates.get('coords_yx', np.empty((0, 2))), dtype=np.int64)
        geom_reason = np.asarray(geom_candidates.get('reason', np.empty((0,))), dtype=np.int32)

        # 2) 非几何区域按局部块级 ratio_map 采样。
        unfitted_mask, _, _ = sv.build_unfitted_region_mask(
            bitmaps_np, sv_log_df, image.shape, depth=depth, source_aux=sv_source_aux,
            valid_depth_only=guidance.valid_depth_only,
        )
        no_model_coords = sampling.sample_unfitted_pixels_by_block_ratio(
            unfitted_mask,
            block_ratio_map,
            grid_n=guidance.grid_n if grid_n is None else grid_n,
            random_seed=int(getattr(base_cfg, 'random_seed', initialization.quantity.random_seed)),
        )
        no_model_reason = np.full((len(no_model_coords),), 2, dtype=np.int32)

        if len(geom_coords) > 0 and len(no_model_coords) > 0:
            coords_yx = np.concatenate([geom_coords, no_model_coords], axis=0)
            reason = np.concatenate([geom_reason, no_model_reason], axis=0)
        elif len(geom_coords) > 0:
            coords_yx = geom_coords
            reason = geom_reason
        else:
            coords_yx = no_model_coords
            reason = no_model_reason

        if coords_yx.size == 0:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32),
            )

        # 超出上限时按边缘、非几何、高纹理、低纹理的顺序保留。
        max_points = getattr(base_cfg, 'max_points', initialization.quantity.max_points)
        if max_points is not None and int(max_points) > 0 and len(coords_yx) > int(max_points):
            max_points = int(max_points)
            priority_order = [1, 2, 3, 4]
            selected_idx = []
            rng = np.random.default_rng(int(getattr(base_cfg, 'random_seed', initialization.quantity.random_seed)))
            for r in priority_order:
                idx = np.where(reason == r)[0]
                if idx.size == 0:
                    continue
                remaining = max_points - len(selected_idx)
                if remaining <= 0:
                    break
                if idx.size <= remaining:
                    selected_idx.extend(idx.tolist())
                else:
                    selected_idx.extend(rng.choice(idx, size=remaining, replace=False).tolist())
                    break
            selected_idx = np.asarray(selected_idx, dtype=np.int64)
            coords_yx = coords_yx[selected_idx]

        return triangulation.backproject_pixels_to_world(image, depth, pose_w2c, camera_config, device, coords_yx)

    except Exception as e:
        print(f"  [Quantity] Block sampling failed. Trying geometry only. Error: {e}")
        try:
            H, W = image.shape[:2]
            bitmaps_np = np.asarray(bitmaps).astype(bool)
            if bitmaps_np.ndim == 2:
                bitmaps_np = bitmaps_np[None, ...]
            if bitmaps_np.ndim == 3 and bitmaps_np.shape[1:] == (H, W) and sv_log_df is not None:
                fitted_valid = sv.build_fitted_valid_from_supervision_log(sv_log_df, bitmaps_np.shape[0])
                fallback_cfg = sampling.make_quantity_config_for_frame(
                    unfitted_random_ratio=0.0,
                    random_seed=getattr(quantity_config if quantity_config is not None else initialization.quantity, 'random_seed', initialization.quantity.random_seed),
                    include_unfitted_region=False,
                    max_points=None,
                    base_quantity_config=initialization.quantity,
                )
                geom_candidates = sampling.build_gaussian_init_candidates(
                    image=image,
                    depth=depth,
                    masks=bitmaps_np,
                    fitted_valid=fitted_valid,
                    config=fallback_cfg,
                    return_numpy=True,
                )
                geom_coords = np.asarray(geom_candidates.get('coords_yx', np.empty((0, 2))), dtype=np.int64)
                if len(geom_coords) > 0:
                    return triangulation.backproject_pixels_to_world(image, depth, pose_w2c, camera_config, device, geom_coords)
        except Exception as e2:
            print(f"  [Quantity] Geometry sampling failed: {e2}")
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
        )


def extract_geometry_affine_edge_points(image, depth, pose_w2c, camera_config, device,
                                        bitmaps=None, sv_log_df=None, quantity_config=None,
                                        sv_source_aux=None, sfm_rows=None, feature_coords_yx=None,
                                        *, initialization, valid_depth_only):
    """在几何和仿射区域的边缘补点。自适应模式同时保留有效特征点。"""
    if initialization.adaptive_enabled and initialization.quantity_control_enabled:
        return extract_new_points_with_adaptive_rgc(
            image, depth, pose_w2c, camera_config, device,
            bitmaps=bitmaps, sv_log_df=sv_log_df, quantity_config=quantity_config,
            sv_source_aux=sv_source_aux, sfm_rows=sfm_rows,
            feature_coords_yx=feature_coords_yx, block_probability_map=None, selective=True,
            initialization=initialization,
        )
    empty = (
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 3), dtype=np.float32),
    )
    if (not initialization.quantity_control_enabled) or depth is None:
        return empty

    try:
        source_masks = sv.build_depth_source_region_masks(
            bitmaps, sv_log_df, sv_source_aux, image.shape, depth=depth,
            valid_depth_only=valid_depth_only,
        )
        geometry_mask = np.asarray(source_masks["geometry_mask"], dtype=np.bool_)
        affine_mask = np.asarray(source_masks["affine_mask"], dtype=np.bool_)
        region_masks = np.stack([geometry_mask, affine_mask], axis=0)
        if not region_masks.any():
            return empty

        base_cfg = quantity_config if quantity_config is not None else initialization.quantity
        edge_cfg = sampling.make_quantity_config_for_frame(
            unfitted_random_ratio=0.0,
            random_seed=getattr(base_cfg, 'random_seed', initialization.quantity.random_seed),
            include_unfitted_region=False,
            max_points=None,
            base_quantity_config=initialization.quantity,
        )
        candidates = sampling.build_gaussian_init_candidates(
            image=image,
            depth=depth,
            masks=region_masks,
            fitted_valid=np.ones((2,), dtype=np.bool_),
            config=edge_cfg,
            return_numpy=True,
        )
        coords_yx = np.asarray(
            candidates.get('coords_yx', np.empty((0, 2))), dtype=np.int64
        )
        reason = np.asarray(
            candidates.get('reason', np.empty((0,))), dtype=np.int32
        )
        if len(coords_yx) != len(reason):
            raise RuntimeError(
                f"Candidate count does not match category count: {len(coords_yx)} != {len(reason)}"
            )
        coords_yx = coords_yx[reason == 1]

        max_points = getattr(base_cfg, 'max_points', initialization.quantity.max_points)
        if max_points is not None and int(max_points) > 0 and len(coords_yx) > int(max_points):
            rng = np.random.default_rng(
                int(getattr(base_cfg, 'random_seed', initialization.quantity.random_seed))
            )
            coords_yx = coords_yx[
                rng.choice(len(coords_yx), size=int(max_points), replace=False)
            ]

        if len(coords_yx) == 0:
            return empty

        return triangulation.backproject_pixels_to_world(
            image, depth, pose_w2c, camera_config, device, coords_yx
        )
    except Exception as e:
        print(f"  [Quantity] Edge sampling failed: {e}")
        return empty


def select_frame_points(image, depth, pose, camera, device, *, supervision, feature_coords_yx,
                        quantity_config, block_ratio_map, edges_only, initialization, guidance):
    """根据当前视角的旧高斯数量及初始化开关选择新增点，返回世界坐标与颜色。"""
    if not initialization.quantity_control_enabled:
        return triangulation.extract_new_points_from_depth(
            image, depth, pose, camera, device, max_points=None,
        )

    if edges_only:
        points, colors = extract_geometry_affine_edge_points(
            image, depth, pose, camera, device,
            bitmaps=supervision.bitmaps, sv_log_df=supervision.log,
            sv_source_aux=supervision.source_aux, sfm_rows=supervision.sfm_rows,
            feature_coords_yx=feature_coords_yx, quantity_config=quantity_config,
            initialization=initialization, valid_depth_only=guidance.valid_depth_only,
        )
    else:
        points, colors = extract_new_points_with_quantity_block_guided(
            image, depth, pose, camera, device,
            bitmaps=supervision.bitmaps, sv_log_df=supervision.log,
            sv_source_aux=supervision.source_aux, sfm_rows=supervision.sfm_rows,
            feature_coords_yx=feature_coords_yx, quantity_config=quantity_config,
            block_ratio_map=block_ratio_map, grid_n=guidance.grid_n,
            initialization=initialization, guidance=guidance,
        )

    # 自适应分支已将特征点纳入统一采样，传统分支需要在这里追加。
    if initialization.adaptive_enabled:
        return points, colors
    return triangulation.append_depth_feature_gaussians(
        points, colors, image, depth, pose, camera, device, feature_coords_yx,
    )
