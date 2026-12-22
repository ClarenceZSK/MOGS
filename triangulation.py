import csv
import os

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares


def load_poses(pose_path: str):
    """加载 KITTI 位姿文件，返回世界→相机的旋转列表和平移列表"""
    Rs, Ts = [], []
    with open(pose_path, 'r') as f:
        for line in f:
            data = list(map(float, line.strip().split()))
            mat = np.array(data, dtype=np.float64).reshape(3, 4)
            R_c2w = mat[:, :3]
            t_c2w = mat[:, 3]
            R_w2c = R_c2w.T
            t_w2c = -R_w2c @ t_c2w
            Rs.append(R_w2c)
            Ts.append(t_w2c)
    return Rs, Ts

def linear_triangulate(obs, Ps):
    """线性三角化（SVD）"""
    A = []
    for (u, v), P in zip(obs, Ps):
        A.append(u * P[2, :] - P[0, :])
        A.append(v * P[2, :] - P[1, :])
    A = np.stack(A)
    _, _, Vt = np.linalg.svd(A)
    X_h = Vt[-1]
    return X_h[:3] / X_h[3]

def reprojection_residuals_rt(X, obs, R_list, t_list, K):
    """重投影残差（用于非线性优化）"""
    X = np.asarray(X, dtype=np.float64).reshape(3)
    res = np.empty(2 * len(obs), dtype=np.float64)
    kx = 0
    for (u, v), R, t in zip(obs, R_list, t_list):
        Xc = R @ X + t
        xc, yc, zc = Xc
        if zc <= 1e-8:
            res[kx] = 1e3
            res[kx+1] = 1e3
        else:
            u_hat = K[0,0] * (xc / zc) + K[0,2]
            v_hat = K[1,1] * (yc / zc) + K[1,2]
            res[kx] = u_hat - u
            res[kx+1] = v_hat - v
        kx += 2
    return res

def optimise_point(X0, obs, Ps, K):
    """非线性优化 3D 点（最小化重投影误差）"""
    X0 = np.asarray(X0, dtype=np.float64).reshape(3)
    K_inv = np.linalg.inv(K)
    Rt_list = [K_inv @ P for P in Ps]
    R_list = [Rt[:, :3] for Rt in Rt_list]
    t_list = [Rt[:, 3] for Rt in Rt_list]

    def jac(X):
        X = np.asarray(X, dtype=np.float64).reshape(3)
        J = np.zeros((2 * len(obs), 3), dtype=np.float64)
        for i, (R, t) in enumerate(zip(R_list, t_list)):
            Xc = R @ X + t
            xc, yc, zc = Xc
            if zc <= 1e-8:
                continue
            r1, r2, r3 = R[0,:], R[1,:], R[2,:]
            Ju = (K[0,0] / (zc * zc)) * (r1 * zc - xc * r3)
            Jv = (K[1,1] / (zc * zc)) * (r2 * zc - yc * r3)
            J[2*i,   :] = Ju
            J[2*i+1, :] = Jv
        return J

    res = least_squares(
        lambda X: reprojection_residuals_rt(X, obs, R_list, t_list, K),
        X0, jac=jac, method='trf', loss='huber',
        f_scale=1.0, max_nfev=100, x_scale='jac', verbose=0
    )
    return res.x

def compute_confidence(obs_list, R_list, t_list, X_opt, K, tau=2.0, thr=3.0):
    """计算置信度 omega（基于内点比例和平均重投影误差）"""
    X = np.asarray(X_opt, dtype=float).reshape(3, 1)
    errs, inliers = [], 0
    for (u, v), R, t in zip(obs_list, R_list, t_list):
        Xc = R @ X + t.reshape(3, 1)
        zc = float(Xc[2, 0])
        if zc <= 1e-8 or not np.isfinite(zc):
            e = 1e3
        else:
            u_hat = K[0,0] * (Xc[0,0] / zc) + K[0,2]
            v_hat = K[1,1] * (Xc[1,0] / zc) + K[1,2]
            e = float(np.hypot(u_hat - u, v_hat - v))
        errs.append(e)
        if e <= thr:
            inliers += 1
    if not errs:
        return 0.0
    e_mean = float(np.mean(errs))
    inlier_ratio = inliers / len(errs)
    omega = inlier_ratio * np.exp(- (e_mean / tau) ** 2)
    return float(np.clip(omega, 0.0, 1.0))


def prepare_depth_map_for_image(depth, image_shape, source_name,
                                resize_if_needed=True):
    """转换为与图像对齐的二维 float32 深度。禁止缩放时严格检查输入尺寸。"""
    target_h, target_w = int(image_shape[0]), int(image_shape[1])
    depth_np = np.asarray(depth)
    depth_np = np.squeeze(depth_np)
    if depth_np.ndim != 2:
        raise ValueError(
            f"{source_name} must be a 2D depth map, got {depth_np.shape}"
        )
    try:
        depth_np = depth_np.astype(np.float32, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot convert {source_name} to float32: {exc}") from exc

    if depth_np.shape != (target_h, target_w):
        if not resize_if_needed:
            raise ValueError(
                f"{source_name} shape {depth_np.shape} does not match RGB shape {(target_h, target_w)}"
            )
        old_shape = tuple(depth_np.shape)
        depth_np = cv2.resize(
            depth_np,
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST,
        )
        print(
            f"  [DepthAlign] {source_name}: {old_shape} -> "
            f"{(target_h, target_w)}"
        )

    depth_np = np.ascontiguousarray(depth_np, dtype=np.float32)
    invalid = ~np.isfinite(depth_np)
    if np.any(invalid):
        print(f"  [Depth] Replacing {int(invalid.sum())} non-finite values in {source_name}.")
        depth_np[invalid] = 0.0
    return depth_np


def extract_new_points_from_depth(image, depth, pose_w2c, camera_config, device,
                                  max_points=100000):
    """把深度图有效像素反投影为高斯点；max_points=None 表示不限制数量。"""
    device = torch.device(device)
    H, W = image.shape[:2]
    depth = prepare_depth_map_for_image(
        depth,
        image.shape,
        source_name="Gaussian backprojection depth",
        resize_if_needed=False,
    )
    image_t = torch.from_numpy(image).float().to(device) / 255.0
    depth_t = torch.from_numpy(depth).float().to(device)
    
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    u = torch.from_numpy(u).float().to(device)
    v = torch.from_numpy(v).float().to(device)
    
    Z = depth_t
    X = (u - camera_config.cx) * Z / camera_config.fx
    Y = (v - camera_config.cy) * Z / camera_config.fy
    points_cam = torch.stack([X, Y, Z], dim=-1)
    
    R_w2c = torch.from_numpy(pose_w2c[:3, :3]).float().to(device)
    t_w2c = torch.from_numpy(pose_w2c[:3, 3]).float().to(device)
    R_c2w = R_w2c.T
    t_c2w = -R_c2w @ t_w2c
    
    valid_mask = (Z > 0.1) & (Z < 100.0) & torch.isfinite(Z)
    valid_points_cam = points_cam[valid_mask]
    valid_colors = image_t[valid_mask]
    
    valid_points_world = (R_c2w @ valid_points_cam.T).T + t_c2w
    
    target_num = None
    if max_points is not None and int(max_points) > 0:
        target_num = min(int(max_points), len(valid_points_world))
    if target_num is not None and len(valid_points_world) > target_num:
        indices = torch.randperm(len(valid_points_world))[:target_num]
        valid_points_world = valid_points_world[indices]
        valid_colors = valid_colors[indices]
    
    return valid_points_world.cpu().numpy(), valid_colors.cpu().numpy()


def backproject_pixels_to_world(image, depth, pose_w2c, camera_config, device, coords_yx):
    """把已选像素坐标 [y, x] 反投影为世界坐标点和 RGB 颜色。"""
    device = torch.device(device)
    depth = prepare_depth_map_for_image(
        depth,
        image.shape,
        source_name="selected pixel depth",
        resize_if_needed=False,
    )
    coords_yx = np.asarray(coords_yx, dtype=np.int64)
    if coords_yx.size == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    H, W = image.shape[:2]
    y_np = np.clip(coords_yx[:, 0], 0, H - 1)
    x_np = np.clip(coords_yx[:, 1], 0, W - 1)

    image_t = torch.from_numpy(image).float().to(device) / 255.0
    depth_t = torch.from_numpy(depth).float().to(device)
    y = torch.from_numpy(y_np).long().to(device)
    x = torch.from_numpy(x_np).long().to(device)

    Z = depth_t[y, x]
    X = (x.float() - camera_config.cx) * Z / camera_config.fx
    Y = (y.float() - camera_config.cy) * Z / camera_config.fy
    points_cam = torch.stack([X, Y, Z], dim=-1)
    colors = image_t[y, x]

    if pose_w2c.shape == (3, 4):
        pose_w2c = np.vstack([pose_w2c, [0, 0, 0, 1]])
    R_w2c = torch.from_numpy(pose_w2c[:3, :3]).float().to(device)
    t_w2c = torch.from_numpy(pose_w2c[:3, 3]).float().to(device)
    R_c2w = R_w2c.T
    t_c2w = -R_c2w @ t_w2c
    points_world = (R_c2w @ points_cam.T).T + t_c2w

    valid = (Z > 0.1) & (Z < 100.0) & torch.isfinite(Z)
    points_world = points_world[valid]
    colors = colors[valid]
    return points_world.cpu().numpy(), colors.cpu().numpy()


def pose_w2c_camera_center(pose_w2c):
    """从 world-to-camera 位姿中计算当前相机中心的世界坐标。"""
    if pose_w2c.shape == (3, 4):
        pose_w2c = np.vstack([pose_w2c, [0, 0, 0, 1]])
    R_w2c = pose_w2c[:3, :3]
    t_w2c = pose_w2c[:3, 3]
    return (-R_w2c.T @ t_w2c).astype(np.float32)


def append_depth_feature_gaussians(points, colors, image, depth, pose_w2c,
                                   camera_config, device, feature_coords_yx):
    """把当前帧所有具有有效前端深度的特征点强制加入新增高斯。"""
    if feature_coords_yx is None or len(feature_coords_yx) == 0:
        return points, colors
    feature_points, feature_colors = backproject_pixels_to_world(
        image, depth, pose_w2c, camera_config, device, feature_coords_yx
    )
    if len(feature_points) == 0:
        return points, colors
    if points is None or len(points) == 0:
        return feature_points, feature_colors
    return (
        np.concatenate([points, feature_points], axis=0),
        np.concatenate([colors, feature_colors], axis=0),
    )


def update_triangulated_points(point_ids, tracker, point_cache, projections, rotations,
                               translations, intrinsics):
    """用具有至少两帧有效观测的点更新跨帧缓存，缓存坐标位于世界坐标系。"""
    num_poses = len(rotations)
    for pid in set(point_ids):
        observations = tracker.get_feature_observations(pid)
        if len(observations) < 2:
            continue
        frames = [fid for fid in sorted(observations) if fid < num_poses]
        if len(frames) < 2:
            continue

        pixels = [observations[fid] for fid in frames]
        frame_projections = [projections[fid] for fid in frames]
        frame_rotations = [rotations[fid] for fid in frames]
        frame_translations = [translations[fid] for fid in frames]
        initial_point = linear_triangulate(pixels, frame_projections)
        world_point = optimise_point(initial_point, pixels, frame_projections, intrinsics)
        confidence = compute_confidence(
            pixels, frame_rotations, frame_translations, world_point, intrinsics
        )
        point_cache[pid] = (world_point, confidence)


def write_frame_points_csv(frame_csv_dir, frame_id, point_ids, observations,
                           point_cache, rotation, translation):
    """按当前帧的跟踪顺序写入像素坐标、相机坐标和置信度，返回 CSV 路径。"""
    csv_path = frame_csv_dir / f"triangulated_points_{frame_id:06d}.csv"
    with open(csv_path, 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame_id', 'point_id', 'pixel_x', 'pixel_y', 'X', 'Y', 'Z', 'omega'])
        for pid in point_ids:
            if pid not in point_cache:
                continue
            world_point, confidence = point_cache[pid]
            u, v = observations[pid][frame_id]
            x, y, z = rotation @ world_point + translation
            writer.writerow([
                f"{frame_id:06d}", pid, f"{u:.6f}", f"{v:.6f}",
                float(x), float(y), float(z), f"{confidence:.3f}",
            ])
    return csv_path


def load_frame_depth(frame_id, image_shape, *, supervision_success, supervision_dir, raw_depth):
    """优先使用本帧监督深度。降级只使用本轮推理的原始深度，避免读到同名旧缓存。"""
    depth = None
    if supervision_success:
        path = os.path.join(supervision_dir, "depth_npy", f"{frame_id:06d}_abs_depth.npy")
        try:
            depth = prepare_depth_map_for_image(
                np.load(path), image_shape, source_name="supervised depth",
                resize_if_needed=False,
            )
        except (OSError, ValueError) as exc:
            print(f"  [Depth] Could not read supervised depth: {exc}")

    if depth is None and raw_depth is not None:
        print("  [Depth] Using raw DA3 depth for this frame.")
        depth = prepare_depth_map_for_image(
            raw_depth, image_shape, source_name="raw DA3 depth", resize_if_needed=False,
        )
    if depth is not None:
        depth[(depth < 0.1) | (depth > 1000.0)] = 0
    return depth
