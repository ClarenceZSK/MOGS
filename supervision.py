"""以三角化点标定相对深度，按掩膜拟合几何模型并标注深度来源。

先拟合仿射深度，再依次尝试平面和曲面。仅在误差改善满足阈值时采用几何结果。
"""
import os
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
import cv2

# ======================== 模块级参数 ========================
D_MAX                = 100.0
TAU_SKY              = 0.01
PLANE_USE            = True
PLANE_ITERS          = 200
PLANE_THRESH         = 0.10
PLANE_IMPROVE_RATIO  = 0.15

# 圆柱和椭球的拟合参数
SHAPE_USE            = True
SHAPE_ITERS          = 200
SHAPE_THRESH         = 0.10
SHAPE_IMPROVE_RATIO  = 0.15
CYLINDER_MIN_PTS     = 6
ELLIPSOID_MIN_PTS    = 9
ELLIPSOID_AXIS_RATIO_MAX = 200.0
CYLINDER_RADIUS_MIN  = 1e-3

# 像素级深度来源。
DEPTH_SOURCE_UNKNOWN       = 0
DEPTH_SOURCE_GEOMETRY      = 1
DEPTH_SOURCE_AFFINE        = 2
DEPTH_SOURCE_AFFINE_FAILED = 3
DEPTH_SOURCE_SKY           = 4

DEPTH_SOURCE_LABELS = {
    "unknown": DEPTH_SOURCE_UNKNOWN,
    "geometry": DEPTH_SOURCE_GEOMETRY,
    "affine": DEPTH_SOURCE_AFFINE,
    "affine_failed": DEPTH_SOURCE_AFFINE_FAILED,
    "sky": DEPTH_SOURCE_SKY,
}
DEPTH_SOURCE_NAMES = {v: k for k, v in DEPTH_SOURCE_LABELS.items()}

# 细分几何类型的形状标签。
SHAPE_LABEL_UNKNOWN       = -1
SHAPE_LABEL_AFFINE        = 0
SHAPE_LABEL_PLANE         = 1
SHAPE_LABEL_CYLINDER      = 2
SHAPE_LABEL_ELLIPSOID     = 3
SHAPE_LABEL_SKY           = 4
SHAPE_LABEL_AFFINE_FAILED = 5

EPS = 1e-6

# 独立调用时的默认内参。主流程使用 GS_CAMERA。
K = np.array([[718.856,   0.   , 607.1928],
              [  0.   , 718.856, 185.2157],
              [  0.   ,   0.   ,   1.    ]], dtype=np.float64)
fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]


# ======================== 工具函数 ========================
def load_masks_npz(npz_path):
    """加载mask的npz文件"""
    data = np.load(npz_path)
    if 'arr_0' in data:
        m = data['arr_0']
    elif 'bitmaps' in data:
        m = data['bitmaps']
    else:
        key = list(data.keys())[0]
        m = data[key]
    return (m > 0).astype(np.bool_)


def make_mask_id_map(bitmaps):
    """生成像素→mask ID的映射矩阵"""
    K, H, W = bitmaps.shape
    mid = -np.ones((H, W), dtype=np.int32)
    for k in range(K):
        mid[bitmaps[k]] = k
    return mid


def sample_at_pixels(arr, xs, ys):
    """根据像素坐标采样数组值"""
    H, W = arr.shape[:2]
    xs = np.asarray(xs).astype(np.int32)
    ys = np.asarray(ys).astype(np.int32)
    ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    vals = np.zeros_like(xs, dtype=np.float32)
    vals[ok] = arr[ys[ok], xs[ok]]
    return vals, ok


def fit_affine_weighted(r, d, w):
    """加权拟合仿射模型 d = s*r + t"""
    r = np.asarray(r, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    ok = np.isfinite(r) & np.isfinite(d) & np.isfinite(w) & (w > 0)
    r, d, w = r[ok], d[ok], w[ok]
    if r.size < 2:
        return None, None, False
    A = np.stack([r, np.ones_like(r)], axis=1)
    W = np.diag(w)
    ATA = A.T @ W @ A
    if np.linalg.cond(ATA) > 1e12:
        return None, None, False
    ATd = A.T @ W @ d
    sol = np.linalg.solve(ATA, ATd)
    return float(sol[0]), float(sol[1]), True


def weighted_rmse(pred_at_pts, gt_z, w):
    """计算加权RMSE"""
    ok = np.isfinite(pred_at_pts) & np.isfinite(gt_z) & np.isfinite(w) & (w > 0)
    if ok.sum() == 0:
        return np.inf
    e2 = (pred_at_pts[ok] - gt_z[ok])**2
    ww = w[ok]
    ww = ww / (ww.sum() + EPS)
    return float(np.sqrt(np.sum(ww * e2)))


def geometric_confidence(inlier_mask, rmse, n_total, thresh):
    """几何模型置信度 C = inlier_ratio * exp(-rmse / Ts)。"""
    n_total = max(1, int(n_total))
    n_inl = int(np.sum(inlier_mask)) if inlier_mask is not None else 0
    ratio = n_inl / n_total
    rmse = float(rmse) if np.isfinite(rmse) else 1e6
    return float(np.clip(ratio * np.exp(-rmse / max(thresh, EPS)), 0.0, 1.0))


# ======================== 平面模型 ========================
def ransac_plane(points, n_iters=200, thresh=0.1, rng=None):
    """RANSAC拟合3D平面。返回 ((n,d), inlier_mask, rmse)。"""
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < 3:
        return None, None, None
    if rng is None:
        rng = np.random.default_rng(42)
    best = (None, None, None)
    for _ in range(n_iters):
        idx = rng.choice(pts.shape[0], 3, replace=False)
        p1, p2, p3 = pts[idx]
        n = np.cross(p2 - p1, p3 - p1)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n = n / nn
        d = -np.dot(n, p1)
        dist = np.abs(pts @ n + d)
        inl = dist < thresh
        if inl.sum() < 3:
            continue
        q = pts[inl]
        ctr = q.mean(axis=0)
        _, _, Vt = np.linalg.svd(q - ctr, full_matrices=False)
        n2 = Vt[-1]
        n2 = n2 / (np.linalg.norm(n2) + EPS)
        d2 = -np.dot(n2, ctr)
        dist2 = np.abs(pts @ n2 + d2)
        inl2 = dist2 < thresh
        if inl2.sum() == 0:
            continue
        rmse2 = float(np.sqrt(np.mean(dist2[inl2]**2)))
        if best[0] is None or (inl2.sum() > best[1].sum()) or \
           (inl2.sum() == best[1].sum() and rmse2 < best[2]):
            best = ((n2.astype(np.float64), float(d2)), inl2, rmse2)
    return best


def plane_depth_map(plane, fx, fy, cx, cy, H, W, d_max=100.0):
    """根据拟合的3D平面生成全图像深度图。"""
    n, d = plane
    us = np.arange(W, dtype=np.float32)[None, :].repeat(H, 0)
    vs = np.arange(H, dtype=np.float32)[:, None].repeat(W, 1)
    x = (us - cx) / (fx + EPS)
    y = (vs - cy) / (fy + EPS)
    dir_dot = n[0]*x + n[1]*y + n[2]*1.0
    z = -d / (dir_dot + EPS)
    z[(dir_dot > -1e-6) | (z <= 0)] = np.nan
    z[z > d_max] = d_max
    return z.astype(np.float32)


# ======================== 圆柱模型 ========================
def fit_cylinder_pca(points):
    """
    用PCA估计圆柱模型 S3=(p,u,r)。
    p: 轴上一点，这里取点云中心；u: 轴方向，取第一主方向；r: 点到轴距离的中位数。
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < CYLINDER_MIN_PTS:
        return None

    ctr = pts.mean(axis=0)
    X = pts - ctr
    if np.linalg.matrix_rank(X) < 2:
        return None

    try:
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    u = Vt[0]
    u = u / (np.linalg.norm(u) + EPS)
    q = pts - ctr
    axial = q @ u
    radial_vec = q - axial[:, None] * u[None, :]
    radial = np.linalg.norm(radial_vec, axis=1)
    r = float(np.median(radial))

    if (not np.isfinite(r)) or r < CYLINDER_RADIUS_MIN:
        return None
    if np.std(axial) < EPS:
        return None

    return (ctr.astype(np.float64), u.astype(np.float64), r)


def cylinder_residuals(points, cylinder):
    """
    计算点到圆柱面的近似几何距离。
    对隐式函数 f = ||q - (q·u)u||^2 - r^2，使用 |f| / ||grad f||。
    """
    pts = np.asarray(points, dtype=np.float64)
    p, u, r = cylinder
    u = u / (np.linalg.norm(u) + EPS)
    q = pts - p[None, :]
    axial = q @ u
    radial_vec = q - axial[:, None] * u[None, :]
    radial = np.linalg.norm(radial_vec, axis=1)
    f = radial**2 - r**2
    grad_norm = 2.0 * np.maximum(radial, EPS)
    return np.abs(f) / grad_norm


def ransac_cylinder(points, n_iters=200, thresh=0.1, rng=None):
    """RANSAC拟合圆柱模型。返回 ((p,u,r), inlier_mask, rmse)。"""
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < CYLINDER_MIN_PTS:
        return None, None, None
    if rng is None:
        rng = np.random.default_rng(42)

    best = (None, None, None)
    sample_n = min(max(CYLINDER_MIN_PTS, 6), pts.shape[0])

    for _ in range(n_iters):
        idx = rng.choice(pts.shape[0], sample_n, replace=False)
        cyl = fit_cylinder_pca(pts[idx])
        if cyl is None:
            continue

        dist = cylinder_residuals(pts, cyl)
        inl = dist < thresh
        if inl.sum() < CYLINDER_MIN_PTS:
            continue

        cyl2 = fit_cylinder_pca(pts[inl])
        if cyl2 is None:
            continue
        dist2 = cylinder_residuals(pts, cyl2)
        inl2 = dist2 < thresh
        if inl2.sum() < CYLINDER_MIN_PTS:
            continue

        rmse2 = float(np.sqrt(np.mean(dist2[inl2]**2)))
        if best[0] is None or (inl2.sum() > best[1].sum()) or \
           (inl2.sum() == best[1].sum() and rmse2 < best[2]):
            best = (cyl2, inl2, rmse2)

    return best


def cylinder_depth_map(cylinder, fx, fy, cx, cy, H, W, d_max=100.0):
    """将圆柱模型与每个像素相机射线求交，生成深度图。"""
    p, u, r = cylinder
    u = u / (np.linalg.norm(u) + EPS)

    us = np.arange(W, dtype=np.float64)[None, :].repeat(H, 0)
    vs = np.arange(H, dtype=np.float64)[:, None].repeat(W, 1)
    dx = (us - cx) / (fx + EPS)
    dy = (vs - cy) / (fy + EPS)
    dz = np.ones_like(dx)

    # d_perp = d - (d·u)u
    du = dx*u[0] + dy*u[1] + dz*u[2]
    dpx = dx - du*u[0]
    dpy = dy - du*u[1]
    dpz = dz - du*u[2]

    # p_perp = p - (p·u)u
    pu = float(np.dot(p, u))
    ppx = p[0] - pu*u[0]
    ppy = p[1] - pu*u[1]
    ppz = p[2] - pu*u[2]

    A = dpx*dpx + dpy*dpy + dpz*dpz
    B = -2.0 * (dpx*ppx + dpy*ppy + dpz*ppz)
    C = ppx*ppx + ppy*ppy + ppz*ppz - r*r

    disc = B*B - 4.0*A*C
    z = np.full((H, W), np.nan, dtype=np.float64)
    ok = (A > EPS) & (disc >= 0)
    sqrt_disc = np.zeros_like(disc)
    sqrt_disc[ok] = np.sqrt(disc[ok])
    z1 = np.full_like(z, np.nan)
    z2 = np.full_like(z, np.nan)
    z1[ok] = (-B[ok] - sqrt_disc[ok]) / (2.0*A[ok] + EPS)
    z2[ok] = (-B[ok] + sqrt_disc[ok]) / (2.0*A[ok] + EPS)

    cand = np.stack([z1, z2], axis=-1)
    return _safe_positive_depth_from_candidates(cand, d_max=d_max)


# ======================== 椭球模型 ========================
def _ellipsoid_from_quadratic(theta, mean, scale):
    """从归一化二次曲面参数恢复椭球 S2=(c,A)。"""
    Q = np.array([[theta[0], theta[3], theta[4]],
                  [theta[3], theta[1], theta[5]],
                  [theta[4], theta[5], theta[2]]], dtype=np.float64)
    g = np.array([theta[6], theta[7], theta[8]], dtype=np.float64)
    q0 = float(theta[9])

    # 尝试当前符号与反号，保证 A 为 SPD
    for sign in (1.0, -1.0):
        Qs = sign * Q
        gs = sign * g
        q0s = sign * q0
        try:
            c_norm = -np.linalg.solve(Qs, gs)
        except np.linalg.LinAlgError:
            continue

        denom = float(c_norm.T @ Qs @ c_norm - q0s)
        if (not np.isfinite(denom)) or abs(denom) < EPS:
            continue
        A_norm = Qs / denom
        A_norm = 0.5 * (A_norm + A_norm.T)

        evals = np.linalg.eigvalsh(A_norm)
        if np.all(np.isfinite(evals)) and np.all(evals > EPS):
            # x = mean + scale * y; A_x = A_y / scale^2
            c = mean + scale * c_norm
            A = A_norm / (scale * scale + EPS)
            A = 0.5 * (A + A.T)
            evals_x = np.linalg.eigvalsh(A)
            if not np.all(evals_x > EPS):
                continue
            radii = 1.0 / np.sqrt(evals_x)
            if np.any(~np.isfinite(radii)) or np.min(radii) <= EPS:
                continue
            if np.max(radii) / max(np.min(radii), EPS) > ELLIPSOID_AXIS_RATIO_MAX:
                continue
            return (c.astype(np.float64), A.astype(np.float64))
    return None


def fit_ellipsoid_algebraic(points):
    """
    代数最小二乘拟合椭球：
    f(x)=x^T Q x + 2g^T x + q0 = 0，恢复为 (x-c)^T A (x-c)-1=0。
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < ELLIPSOID_MIN_PTS:
        return None

    mean = pts.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((pts - mean)**2, axis=1))))
    if (not np.isfinite(scale)) or scale < EPS:
        return None
    y = (pts - mean[None, :]) / scale
    x, yy, z = y[:, 0], y[:, 1], y[:, 2]
    D = np.column_stack([
        x*x, yy*yy, z*z,
        2*x*yy, 2*x*z, 2*yy*z,
        2*x, 2*yy, 2*z,
        np.ones_like(x)
    ])
    if np.linalg.matrix_rank(D) < 9:
        return None
    try:
        _, _, Vt = np.linalg.svd(D, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    theta = Vt[-1]
    return _ellipsoid_from_quadratic(theta, mean, scale)


def fit_ellipsoid_pca(points):
    """代数拟合失败时的稳健回退：PCA主轴 + 分位数半径。"""
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < ELLIPSOID_MIN_PTS:
        return None

    c = pts.mean(axis=0)
    X = pts - c
    if np.linalg.matrix_rank(X) < 3:
        return None
    try:
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    axes = Vt.T
    proj = X @ axes
    radii = np.quantile(np.abs(proj), 0.90, axis=0)
    radii = np.maximum(radii, np.std(proj, axis=0))
    if np.any(~np.isfinite(radii)) or np.min(radii) < EPS:
        return None
    if np.max(radii) / max(np.min(radii), EPS) > ELLIPSOID_AXIS_RATIO_MAX:
        return None
    A = axes @ np.diag(1.0 / (radii*radii + EPS)) @ axes.T
    A = 0.5 * (A + A.T)
    if not np.all(np.linalg.eigvalsh(A) > EPS):
        return None
    return (c.astype(np.float64), A.astype(np.float64))


def fit_ellipsoid_model(points):
    """优先代数椭球拟合，失败则PCA回退。"""
    model = fit_ellipsoid_algebraic(points)
    if model is not None:
        return model
    return fit_ellipsoid_pca(points)


def ellipsoid_residuals(points, ellipsoid):
    """
    计算点到椭球面的近似几何距离。
    对隐式函数 f=(x-c)^T A (x-c)-1，使用 |f| / ||grad f||。
    """
    pts = np.asarray(points, dtype=np.float64)
    c, A = ellipsoid
    q = pts - c[None, :]
    Aq = q @ A.T
    f = np.sum(Aq * q, axis=1) - 1.0
    grad = 2.0 * Aq
    grad_norm = np.linalg.norm(grad, axis=1)
    return np.abs(f) / np.maximum(grad_norm, EPS)


def ransac_ellipsoid(points, n_iters=200, thresh=0.1, rng=None):
    """RANSAC拟合椭球模型。返回 ((c,A), inlier_mask, rmse)。"""
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] < ELLIPSOID_MIN_PTS:
        return None, None, None
    if rng is None:
        rng = np.random.default_rng(42)

    best = (None, None, None)
    sample_n = min(max(ELLIPSOID_MIN_PTS, 9), pts.shape[0])

    for _ in range(n_iters):
        idx = rng.choice(pts.shape[0], sample_n, replace=False)
        ell = fit_ellipsoid_model(pts[idx])
        if ell is None:
            continue

        dist = ellipsoid_residuals(pts, ell)
        inl = dist < thresh
        if inl.sum() < ELLIPSOID_MIN_PTS:
            continue

        ell2 = fit_ellipsoid_model(pts[inl])
        if ell2 is None:
            continue
        dist2 = ellipsoid_residuals(pts, ell2)
        inl2 = dist2 < thresh
        if inl2.sum() < ELLIPSOID_MIN_PTS:
            continue

        rmse2 = float(np.sqrt(np.mean(dist2[inl2]**2)))
        if best[0] is None or (inl2.sum() > best[1].sum()) or \
           (inl2.sum() == best[1].sum() and rmse2 < best[2]):
            best = (ell2, inl2, rmse2)

    return best


def _safe_positive_depth_from_candidates(cand, d_max=100.0):
    """从候选交点深度中取最小正深度，避免 All-NaN / all-inf 警告。"""
    cand = np.asarray(cand, dtype=np.float64)
    cand[(cand <= 0) | (~np.isfinite(cand))] = np.inf
    z = np.min(cand, axis=-1)
    z[~np.isfinite(z) | (z == np.inf) | (z <= 0)] = np.nan
    z[z > d_max] = d_max
    return z.astype(np.float32)


def ellipsoid_depth_map(ellipsoid, fx, fy, cx, cy, H, W, d_max=100.0):
    """将椭球模型与每个像素相机射线求交，生成深度图。"""
    c, A = ellipsoid
    A = 0.5 * (A + A.T)

    us = np.arange(W, dtype=np.float64)[None, :].repeat(H, 0)
    vs = np.arange(H, dtype=np.float64)[:, None].repeat(W, 1)
    dx = (us - cx) / (fx + EPS)
    dy = (vs - cy) / (fy + EPS)
    dz = np.ones_like(dx)

    # ray: X(z)=z*d，求 (z*d-c)^T A (z*d-c)-1=0
    Adx = A[0,0]*dx + A[0,1]*dy + A[0,2]*dz
    Ady = A[1,0]*dx + A[1,1]*dy + A[1,2]*dz
    Adz = A[2,0]*dx + A[2,1]*dy + A[2,2]*dz
    qa = dx*Adx + dy*Ady + dz*Adz

    Ac = A @ c
    qb = -2.0 * (dx*Ac[0] + dy*Ac[1] + dz*Ac[2])
    qc = float(c.T @ A @ c - 1.0)

    disc = qb*qb - 4.0*qa*qc
    z = np.full((H, W), np.nan, dtype=np.float64)
    ok = (qa > EPS) & (disc >= 0)
    sqrt_disc = np.zeros_like(disc)
    sqrt_disc[ok] = np.sqrt(disc[ok])

    z1 = np.full_like(z, np.nan)
    z2 = np.full_like(z, np.nan)
    z1[ok] = (-qb[ok] - sqrt_disc[ok]) / (2.0*qa[ok] + EPS)
    z2[ok] = (-qb[ok] + sqrt_disc[ok]) / (2.0*qa[ok] + EPS)

    cand = np.stack([z1, z2], axis=-1)
    return _safe_positive_depth_from_candidates(cand, d_max=d_max)


# ======================== 填充与输出 ========================
def per_mask_centers(bitmaps, valid_mids):
    """计算有效mask的中心坐标。"""
    centers = {}
    for mid in valid_mids:
        ys, xs = np.where(bitmaps[mid])
        if xs.size:
            centers[mid] = (float(xs.mean()), float(ys.mean()))
    return centers


def nearest_mask_param_fill(H, W, centers, s_dict, t_dict):
    """为缺失深度的像素按最近mask中心填充仿射参数。"""
    s_map = np.full((H, W), np.nan, dtype=np.float32)
    t_map = np.full((H, W), np.nan, dtype=np.float32)
    if not centers:
        return s_map, t_map
    mids = np.array(list(centers.keys()), dtype=np.int32)
    C = np.array([centers[m] for m in mids], dtype=np.float32)
    us = np.arange(W, dtype=np.float32)[None, :].repeat(H, 0)
    vs = np.arange(H, dtype=np.float32)[:, None].repeat(W, 1)
    du = us[..., None] - C[None, None, :, 0]
    dv = vs[..., None] - C[None, None, :, 1]
    nn = np.argmin(du*du + dv*dv, axis=2)
    s_arr = np.array([s_dict[m] for m in mids], dtype=np.float32)
    t_arr = np.array([t_dict[m] for m in mids], dtype=np.float32)
    s_map = s_arr[nn]
    t_map = t_arr[nn]
    return s_map, t_map


def write_depth_outputs(out_dir, frame, depth_m, d_max=100.0):
    """保存浮点绝对深度。"""
    npy_dir = os.path.join(out_dir, "depth_npy")
    os.makedirs(npy_dir, exist_ok=True)

    depth_m = np.clip(np.asarray(depth_m, dtype=np.float32), 0.0, d_max)
    np.save(os.path.join(npy_dir, f"{frame:06d}_abs_depth.npy"), depth_m)


def build_depth_source_aux(source_label_map, shape_label_map=None, mask_source_labels=None):
    """
    构造主函数可直接使用的深度来源接口。

    返回 dict 中最常用的三个区域：
    - geometry_mask：几何模型接管的像素；
    - affine_mask：affine 成功且未被几何模型接管的像素；
    - affine_failed_mask：affine 失败或 fallback 填充得到的像素。
    """
    source_label_map = np.asarray(source_label_map, dtype=np.uint8)
    aux = {
        "source_label_map": source_label_map,
        "source_labels": dict(DEPTH_SOURCE_LABELS),
        "source_names": dict(DEPTH_SOURCE_NAMES),
        "geometry_mask": source_label_map == DEPTH_SOURCE_GEOMETRY,
        "affine_mask": source_label_map == DEPTH_SOURCE_AFFINE,
        "affine_failed_mask": source_label_map == DEPTH_SOURCE_AFFINE_FAILED,
        "sky_mask": source_label_map == DEPTH_SOURCE_SKY,
        "unknown_mask": source_label_map == DEPTH_SOURCE_UNKNOWN,
    }
    aux["source_counts"] = {
        name: int(np.count_nonzero(source_label_map == label))
        for name, label in DEPTH_SOURCE_LABELS.items()
    }
    if shape_label_map is not None:
        aux["shape_label_map"] = np.asarray(shape_label_map, dtype=np.int16)
    if mask_source_labels is not None:
        aux["mask_source_labels"] = np.asarray(mask_source_labels, dtype=np.uint8)
    return aux


def write_depth_source_outputs(out_dir, frame, source_label_map,
                               shape_label_map=None, mask_source_labels=None):
    """
    输出深度来源标签，方便主函数或离线脚本读取。

    source_label_map 的值见 DEPTH_SOURCE_LABELS：
    1=geometry，2=affine，3=affine_failed，4=sky。
    """
    source_label_map = np.asarray(source_label_map, dtype=np.uint8)
    source_npy_dir = os.path.join(out_dir, "source_label_npy")
    source_npz_dir = os.path.join(out_dir, "source_masks_npz")
    os.makedirs(source_npy_dir, exist_ok=True)
    os.makedirs(source_npz_dir, exist_ok=True)

    stem = f"{frame:06d}"
    np.save(os.path.join(source_npy_dir, f"{stem}_depth_source_labels.npy"), source_label_map)

    aux = build_depth_source_aux(source_label_map, shape_label_map, mask_source_labels)
    payload = {
        "source_label_map": source_label_map,
        "geometry_mask": aux["geometry_mask"],
        "affine_mask": aux["affine_mask"],
        "affine_failed_mask": aux["affine_failed_mask"],
        "sky_mask": aux["sky_mask"],
        "unknown_mask": aux["unknown_mask"],
        "label_names": np.array(list(DEPTH_SOURCE_LABELS.keys())),
        "label_values": np.array(list(DEPTH_SOURCE_LABELS.values()), dtype=np.uint8),
    }
    if shape_label_map is not None:
        shape_label_map = np.asarray(shape_label_map, dtype=np.int16)
        payload["shape_label_map"] = shape_label_map
        shape_npy_dir = os.path.join(out_dir, "shape_label_npy")
        os.makedirs(shape_npy_dir, exist_ok=True)
        np.save(os.path.join(shape_npy_dir, f"{stem}_shape_labels.npy"), shape_label_map)
    if mask_source_labels is not None:
        payload["mask_source_labels"] = np.asarray(mask_source_labels, dtype=np.uint8)

    np.savez_compressed(
        os.path.join(source_npz_dir, f"{stem}_depth_source_masks.npz"),
        **payload
    )
    return aux


def load_depth_source_outputs(out_dir, frame):
    """读取 write_depth_source_outputs 写出的来源接口。"""
    stem = f"{frame:06d}"
    npz_path = os.path.join(out_dir, "source_masks_npz", f"{stem}_depth_source_masks.npz")
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        source_label_map = data["source_label_map"]
        shape_label_map = data["shape_label_map"] if "shape_label_map" in data else None
        mask_source_labels = data["mask_source_labels"] if "mask_source_labels" in data else None
        return build_depth_source_aux(source_label_map, shape_label_map, mask_source_labels)

    npy_path = os.path.join(out_dir, "source_label_npy", f"{stem}_depth_source_labels.npy")
    if not os.path.exists(npy_path):
        raise FileNotFoundError(f"Cannot find depth source labels for frame {frame}: {npy_path}")
    return build_depth_source_aux(np.load(npy_path))


def build_mask_source_from_supervision_log(sv_log_df, num_masks):
    """
    从 process_one_frame 返回的日志构造 mask 级来源标签。

    返回长度为 num_masks 的 uint8 数组，取值同 DEPTH_SOURCE_LABELS。
    """
    mask_source_labels = np.full(int(num_masks), DEPTH_SOURCE_UNKNOWN, dtype=np.uint8)
    if sv_log_df is None or num_masks <= 0:
        return mask_source_labels
    if not hasattr(sv_log_df, "columns") or "mask_id" not in sv_log_df.columns:
        return mask_source_labels

    geom_types = {"plane", "cylinder", "ellipsoid"}
    for _, row in sv_log_df.iterrows():
        try:
            mid = int(row["mask_id"])
        except Exception:
            continue
        if mid < 0 or mid >= num_masks:
            continue

        if "source_label" in sv_log_df.columns:
            try:
                label = int(row["source_label"])
                if label in DEPTH_SOURCE_NAMES:
                    mask_source_labels[mid] = label
                    continue
            except Exception:
                pass

        shape_type = str(row.get("shape_type", "")).lower()
        if shape_type in geom_types:
            mask_source_labels[mid] = DEPTH_SOURCE_GEOMETRY
        elif shape_type == "affine":
            mask_source_labels[mid] = DEPTH_SOURCE_AFFINE
        elif shape_type == "sky":
            mask_source_labels[mid] = DEPTH_SOURCE_SKY
        elif bool(row.get("affine_failed", 0)):
            mask_source_labels[mid] = DEPTH_SOURCE_AFFINE_FAILED
    return mask_source_labels


def rasterize_mask_source_labels(bitmaps, mask_source_labels, default=DEPTH_SOURCE_UNKNOWN):
    """把 mask 级来源标签投影成像素级标签图。"""
    bitmaps = np.asarray(bitmaps).astype(np.bool_)
    if bitmaps.ndim == 2:
        bitmaps = bitmaps[None, ...]
    K, H, W = bitmaps.shape
    labels = np.asarray(mask_source_labels, dtype=np.uint8)
    out = np.full((H, W), int(default), dtype=np.uint8)
    for mid in range(min(K, labels.size)):
        out[bitmaps[mid]] = labels[mid]
    return out


def _update_log(logs, frame, mid, **kwargs):
    """更新当前 mask 的日志字段。"""
    for rec in logs:
        if rec['frame'] == frame and rec['mask_id'] == mid:
            rec.update(**kwargs)
            return


def _frame_filter(df_all, frame):
    """兼容 frame_id 被 pandas 读成 int 或 '000001' 字符串两种情况。"""
    if 'frame_id' not in df_all.columns:
        return df_all.iloc[0:0].copy()
    col = df_all['frame_id']
    mask = col == frame
    if not bool(mask.any()):
        mask = col.astype(str).str.zfill(6) == f"{int(frame):06d}"
    return df_all[mask].copy()


# ======================== 核心单帧处理函数 ========================
def process_one_frame(frame, df_all, depth_rel_r, bitmaps, out_dir,
                      fx=None, fy=None, cx=None, cy=None,
                      d_max=None, tau_sky=None,
                      plane_iters=None, plane_thresh=None,
                      plane_improve_ratio=None, use_plane=None,
                      shape_use=None, shape_iters=None, shape_thresh=None,
                      shape_improve_ratio=None, save_source_masks=True, return_aux=False):
    """拟合仿射与几何模型，填充深度，按需返回每个掩膜的日志和像素级来源。"""
    fx = fx if fx is not None else globals()['fx']
    fy = fy if fy is not None else globals()['fy']
    cx = cx if cx is not None else globals()['cx']
    cy = cy if cy is not None else globals()['cy']
    d_max = d_max if d_max is not None else D_MAX
    tau_sky = tau_sky if tau_sky is not None else TAU_SKY
    plane_iters = plane_iters if plane_iters is not None else PLANE_ITERS
    plane_thresh = plane_thresh if plane_thresh is not None else PLANE_THRESH
    plane_improve_ratio = plane_improve_ratio if plane_improve_ratio is not None else PLANE_IMPROVE_RATIO
    use_plane = use_plane if use_plane is not None else PLANE_USE
    shape_use = shape_use if shape_use is not None else SHAPE_USE
    shape_iters = shape_iters if shape_iters is not None else SHAPE_ITERS
    shape_thresh = shape_thresh if shape_thresh is not None else SHAPE_THRESH
    shape_improve_ratio = shape_improve_ratio if shape_improve_ratio is not None else SHAPE_IMPROVE_RATIO
    r = depth_rel_r
    H, W = r.shape
    num_masks = bitmaps.shape[0]

    df = _frame_filter(df_all, frame)
    df = df[np.isfinite(df['Z']) & (df['Z'] > 0) & (df['Z'] <= d_max)]

    df['px'] = df['pixel_x'].astype(int)
    df['py'] = df['pixel_y'].astype(int)
    r_i, ok_pix = sample_at_pixels(r, df['px'].values, df['py'].values)
    df = df[ok_pix].copy()
    r_i = r_i[ok_pix]
    df['r'] = r_i

    depth_affine = np.full((H, W), np.nan, dtype=np.float32)
    depth_final  = np.full((H, W), np.nan, dtype=np.float32)

    s_dict, t_dict = {}, {}
    sky_masks = set()
    used_plane_masks = set()
    used_shape_masks = set()

    # 细分深度生成标签：-1 未定义, 0 affine, 1 plane, 2 cylinder,
    # 3 ellipsoid, 4 sky, 5 affine_failed/fallback。
    shape_label_map = np.full((H, W), SHAPE_LABEL_UNKNOWN, dtype=np.int16)
    depth_source_label_map = np.full((H, W), DEPTH_SOURCE_UNKNOWN, dtype=np.uint8)
    mask_source_labels = np.full(num_masks, DEPTH_SOURCE_UNKNOWN, dtype=np.uint8)

    logs = []

    # ---------- 初始化每个mask的日志与sky处理 ----------
    for mid in range(num_masks):
        area = int(bitmaps[mid].sum())
        base_log = dict(
            frame=frame, mask_id=mid, n_pts=0, sky=0,
            s=np.nan, t=np.nan, eps1=np.nan,
            plane_used=0, eps2=np.nan, inliers=0, plane_rmse=np.nan, plane_conf=np.nan,
            cylinder_used=0, cylinder_inliers=0, cylinder_rmse=np.nan, cylinder_conf=np.nan,
            ellipsoid_used=0, ellipsoid_inliers=0, ellipsoid_rmse=np.nan, ellipsoid_conf=np.nan,
            shape_type='none', shape_conf=np.nan, shape_rmse=np.nan, shape_inliers=0,
            final_eps=np.nan,
            affine_success=0, affine_failed=0, affine_fail_reason='',
            depth_source='unknown', source_label=DEPTH_SOURCE_UNKNOWN
        )
        if area == 0:
            logs.append(base_log)
            continue
        mean_r = float(r[bitmaps[mid]].mean())
        if mean_r < tau_sky:
            sky_masks.add(mid)
            depth_affine[bitmaps[mid]] = d_max
            depth_final[bitmaps[mid]]  = d_max
            shape_label_map[bitmaps[mid]] = SHAPE_LABEL_SKY
            depth_source_label_map[bitmaps[mid]] = DEPTH_SOURCE_SKY
            mask_source_labels[mid] = DEPTH_SOURCE_SKY
            base_log.update(sky=1, shape_type='sky',
                            depth_source='sky', source_label=DEPTH_SOURCE_SKY)
        logs.append(base_log)

    # ---------- 每个mask先拟合仿射深度 ----------
    for mid in range(num_masks):
        if mid in sky_masks:
            continue
        if int(bitmaps[mid].sum()) == 0:
            continue
        pts_m = df[df['mask_id'] == mid]
        _update_log(logs, frame, mid, n_pts=int(len(pts_m)))
        if len(pts_m) < 2:
            shape_label_map[bitmaps[mid]] = SHAPE_LABEL_AFFINE_FAILED
            depth_source_label_map[bitmaps[mid]] = DEPTH_SOURCE_AFFINE_FAILED
            mask_source_labels[mid] = DEPTH_SOURCE_AFFINE_FAILED
            _update_log(logs, frame, mid,
                        affine_failed=1, affine_fail_reason='not_enough_points',
                        shape_type='affine_failed',
                        depth_source='affine_failed',
                        source_label=DEPTH_SOURCE_AFFINE_FAILED)
            continue

        r_arr = pts_m['r'].values.astype(np.float32)
        z_arr = pts_m['Z'].values.astype(np.float32)
        w_arr = pts_m['omega'].values.astype(np.float32)
        ok = np.isfinite(r_arr) & np.isfinite(z_arr) & np.isfinite(w_arr) & (w_arr > 0)
        r_arr, z_arr, w_arr = r_arr[ok], z_arr[ok], w_arr[ok]
        if r_arr.size < 2:
            shape_label_map[bitmaps[mid]] = SHAPE_LABEL_AFFINE_FAILED
            depth_source_label_map[bitmaps[mid]] = DEPTH_SOURCE_AFFINE_FAILED
            mask_source_labels[mid] = DEPTH_SOURCE_AFFINE_FAILED
            _update_log(logs, frame, mid,
                        affine_failed=1, affine_fail_reason='not_enough_valid_points',
                        shape_type='affine_failed',
                        depth_source='affine_failed',
                        source_label=DEPTH_SOURCE_AFFINE_FAILED)
            continue

        s, t, ok_fit = fit_affine_weighted(r_arr, z_arr, w_arr)
        if not ok_fit or not np.isfinite(s) or not np.isfinite(t):
            shape_label_map[bitmaps[mid]] = SHAPE_LABEL_AFFINE_FAILED
            depth_source_label_map[bitmaps[mid]] = DEPTH_SOURCE_AFFINE_FAILED
            mask_source_labels[mid] = DEPTH_SOURCE_AFFINE_FAILED
            _update_log(logs, frame, mid,
                        affine_failed=1, affine_fail_reason='fit_failed',
                        shape_type='affine_failed',
                        depth_source='affine_failed',
                        source_label=DEPTH_SOURCE_AFFINE_FAILED)
            continue
        s_dict[mid], t_dict[mid] = float(s), float(t)

        pred_affine_pts = s * r_arr + t
        eps1 = weighted_rmse(pred_affine_pts, z_arr, w_arr)

        depth_affine[bitmaps[mid]] = (s * r[bitmaps[mid]] + t).astype(np.float32)
        shape_label_map[bitmaps[mid]] = SHAPE_LABEL_AFFINE
        depth_source_label_map[bitmaps[mid]] = DEPTH_SOURCE_AFFINE
        mask_source_labels[mid] = DEPTH_SOURCE_AFFINE

        _update_log(logs, frame, mid, s=float(s), t=float(t), eps1=float(eps1),
                    final_eps=float(eps1), shape_type='affine',
                    affine_success=1, affine_failed=0, affine_fail_reason='',
                    depth_source='affine', source_label=DEPTH_SOURCE_AFFINE)

    # ---------- 优先拟合平面 ----------
    if use_plane:
        for mid in list(s_dict.keys()):
            if mid in sky_masks:
                continue
            pts_m = df[df['mask_id'] == mid]
            if len(pts_m) < 3:
                continue
            pts3d = pts_m[['X', 'Y', 'Z']].values.astype(np.float32)
            plane, inlier_mask, rmse = ransac_plane(pts3d, n_iters=plane_iters, thresh=plane_thresh)
            if plane is None:
                continue

            n_inl = int(inlier_mask.sum())
            inlier_ratio = n_inl / max(1, len(pts3d))
            rmse = float(rmse) if rmse is not None else 1e6
            plane_conf = geometric_confidence(inlier_mask, rmse, len(pts3d), plane_thresh)

            w_plane = inlier_ratio * np.exp(-rmse / max(plane_thresh, 1e-6))
            w_plane = float(np.clip(w_plane, 0.0, 1.0))

            eps1 = np.inf
            for rec in logs:
                if rec['frame'] == frame and rec['mask_id'] == mid:
                    eps1 = rec['eps1']
                    break
            if not np.isfinite(eps1):
                continue

            s, t = s_dict[mid], t_dict[mid]
            pred_affine_pts = s * pts_m['r'].values.astype(np.float32) + t
            z_plane_map = plane_depth_map(plane, fx, fy, cx, cy, H, W, d_max=d_max)
            pred_plane_pts, _ = sample_at_pixels(z_plane_map, pts_m['px'].values, pts_m['py'].values)
            pred_mix_pts = (1.0 - w_plane) * pred_affine_pts + w_plane * pred_plane_pts
            eps2 = weighted_rmse(pred_mix_pts,
                                 pts_m['Z'].values.astype(np.float32),
                                 pts_m['omega'].values.astype(np.float32))

            improved = (np.isfinite(eps1) and np.isfinite(eps2) and
                        (eps2 < eps1 * (1.0 - plane_improve_ratio)))

            _update_log(logs, frame, mid,
                        plane_used=int(bool(improved)), eps2=float(eps2),
                        inliers=int(n_inl), plane_rmse=float(rmse), plane_conf=float(plane_conf))

            if improved:
                used_plane_masks.add(mid)
                d_aff = (s * r + t).astype(np.float32)
                d_mix = (1.0 - w_plane) * d_aff + w_plane * z_plane_map
                depth_final[bitmaps[mid]] = d_mix[bitmaps[mid]].astype(np.float32)
                shape_label_map[bitmaps[mid]] = SHAPE_LABEL_PLANE
                depth_source_label_map[bitmaps[mid]] = DEPTH_SOURCE_GEOMETRY
                mask_source_labels[mid] = DEPTH_SOURCE_GEOMETRY
                _update_log(logs, frame, mid,
                            shape_type='plane', shape_conf=float(plane_conf),
                            shape_rmse=float(rmse), shape_inliers=int(n_inl), final_eps=float(eps2),
                            depth_source='geometry', source_label=DEPTH_SOURCE_GEOMETRY)

    # ---------- 圆柱/椭球：仅对未被平面接管的mask进行几何竞争 ----------
    if shape_use:
        for mid in list(s_dict.keys()):
            if mid in sky_masks or mid in used_plane_masks:
                continue
            pts_m = df[df['mask_id'] == mid]
            if len(pts_m) < CYLINDER_MIN_PTS:
                continue

            pts3d = pts_m[['X', 'Y', 'Z']].values.astype(np.float32)
            eps1 = np.inf
            for rec in logs:
                if rec['frame'] == frame and rec['mask_id'] == mid:
                    eps1 = rec['eps1']
                    break
            if not np.isfinite(eps1):
                continue

            candidates = []

            # 1) 圆柱 RANSAC
            cyl, cyl_inl, cyl_rmse = ransac_cylinder(pts3d, n_iters=shape_iters, thresh=shape_thresh)
            if cyl is not None:
                cyl_conf = geometric_confidence(cyl_inl, cyl_rmse, len(pts3d), shape_thresh)
                _update_log(logs, frame, mid,
                            cylinder_inliers=int(cyl_inl.sum()),
                            cylinder_rmse=float(cyl_rmse),
                            cylinder_conf=float(cyl_conf))
                candidates.append(('cylinder', cyl, cyl_inl, float(cyl_rmse), float(cyl_conf)))

            # 2) 椭球 RANSAC
            if len(pts3d) >= ELLIPSOID_MIN_PTS:
                ell, ell_inl, ell_rmse = ransac_ellipsoid(pts3d, n_iters=shape_iters, thresh=shape_thresh)
                if ell is not None:
                    ell_conf = geometric_confidence(ell_inl, ell_rmse, len(pts3d), shape_thresh)
                    _update_log(logs, frame, mid,
                                ellipsoid_inliers=int(ell_inl.sum()),
                                ellipsoid_rmse=float(ell_rmse),
                                ellipsoid_conf=float(ell_conf))
                    candidates.append(('ellipsoid', ell, ell_inl, float(ell_rmse), float(ell_conf)))

            if not candidates:
                continue

            # S* = argmax C_k(S)，若置信度相同则选择rmse更小者
            candidates.sort(key=lambda x: (x[4], -x[3]), reverse=True)
            best_type, best_model, best_inl, best_rmse, best_conf = candidates[0]

            s, t = s_dict[mid], t_dict[mid]
            pred_affine_pts = s * pts_m['r'].values.astype(np.float32) + t
            if best_type == 'cylinder':
                z_shape_map = cylinder_depth_map(best_model, fx, fy, cx, cy, H, W, d_max=d_max)
            else:
                z_shape_map = ellipsoid_depth_map(best_model, fx, fy, cx, cy, H, W, d_max=d_max)

            pred_shape_pts, _ = sample_at_pixels(z_shape_map, pts_m['px'].values, pts_m['py'].values)
            w_shape = float(np.clip(best_conf, 0.0, 1.0))
            pred_mix_pts = (1.0 - w_shape) * pred_affine_pts + w_shape * pred_shape_pts
            eps_shape = weighted_rmse(pred_mix_pts,
                                      pts_m['Z'].values.astype(np.float32),
                                      pts_m['omega'].values.astype(np.float32))

            improved = (np.isfinite(eps1) and np.isfinite(eps_shape) and
                        (eps_shape < eps1 * (1.0 - shape_improve_ratio)))
            if not improved:
                _update_log(logs, frame, mid,
                            shape_conf=float(best_conf), shape_rmse=float(best_rmse),
                            shape_inliers=int(best_inl.sum()))
                continue

            used_shape_masks.add(mid)
            d_aff = (s * r + t).astype(np.float32)
            d_mix = (1.0 - w_shape) * d_aff + w_shape * z_shape_map
            depth_final[bitmaps[mid]] = d_mix[bitmaps[mid]].astype(np.float32)
            depth_source_label_map[bitmaps[mid]] = DEPTH_SOURCE_GEOMETRY
            mask_source_labels[mid] = DEPTH_SOURCE_GEOMETRY

            if best_type == 'cylinder':
                shape_label_map[bitmaps[mid]] = SHAPE_LABEL_CYLINDER
                _update_log(logs, frame, mid, cylinder_used=1)
            else:
                shape_label_map[bitmaps[mid]] = SHAPE_LABEL_ELLIPSOID
                _update_log(logs, frame, mid, ellipsoid_used=1)

            _update_log(logs, frame, mid,
                        shape_type=best_type, shape_conf=float(best_conf),
                        shape_rmse=float(best_rmse), shape_inliers=int(best_inl.sum()),
                        final_eps=float(eps_shape),
                        depth_source='geometry', source_label=DEPTH_SOURCE_GEOMETRY)

    # ---------- 对未被几何模型接管的mask，使用原仿射结果 ----------
    for mid in s_dict.keys():
        if mid in used_plane_masks or mid in used_shape_masks or mid in sky_masks:
            continue
        depth_final[bitmaps[mid]] = depth_affine[bitmaps[mid]]
        shape_label_map[bitmaps[mid]] = SHAPE_LABEL_AFFINE
        depth_source_label_map[bitmaps[mid]] = DEPTH_SOURCE_AFFINE
        mask_source_labels[mid] = DEPTH_SOURCE_AFFINE

    # ---------- 填充缺失深度 ----------
    nan_pix = ~np.isfinite(depth_final)
    if np.any(nan_pix):
        fallback_pix = nan_pix.copy()
        valid_mids = [m for m in s_dict.keys() if m not in sky_masks]
        centers = per_mask_centers(bitmaps, valid_mids)
        s_map, t_map = nearest_mask_param_fill(H, W, centers,
                                               {m: s_dict[m] for m in centers.keys()},
                                               {m: t_dict[m] for m in centers.keys()})
        if not np.any(np.isfinite(s_map)):
            if len(df) >= 2:
                s_g, t_g, ok_fit = fit_affine_weighted(df['r'].values.astype(np.float32),
                                                       df['Z'].values.astype(np.float32),
                                                       df['omega'].values.astype(np.float32))
                if ok_fit and np.isfinite(s_g) and np.isfinite(t_g):
                    depth_final[nan_pix] = (s_g * r[nan_pix] + t_g).astype(np.float32)
                else:
                    depth_final[nan_pix] = d_max
            else:
                depth_final[nan_pix] = d_max
        else:
            depth_final[nan_pix] = (s_map[nan_pix] * r[nan_pix] + t_map[nan_pix]).astype(np.float32)
        shape_label_map[fallback_pix] = SHAPE_LABEL_AFFINE_FAILED
        depth_source_label_map[fallback_pix] = DEPTH_SOURCE_AFFINE_FAILED

    depth_final[~np.isfinite(depth_final)] = d_max
    depth_final = np.clip(depth_final, 0.0, d_max).astype(np.float32)

    unknown_pix = depth_source_label_map == DEPTH_SOURCE_UNKNOWN
    if np.any(unknown_pix):
        depth_source_label_map[unknown_pix] = DEPTH_SOURCE_AFFINE_FAILED
        shape_label_map[unknown_pix] = SHAPE_LABEL_AFFINE_FAILED

    # ---------- 输出深度图与深度来源标签 ----------
    write_depth_outputs(out_dir, frame, depth_final, d_max=d_max)
    if save_source_masks:
        source_aux = write_depth_source_outputs(
            out_dir, frame,
            source_label_map=depth_source_label_map,
            shape_label_map=shape_label_map,
            mask_source_labels=mask_source_labels
        )
    else:
        source_aux = build_depth_source_aux(
            depth_source_label_map,
            shape_label_map=shape_label_map,
            mask_source_labels=mask_source_labels
        )

    log_df = pd.DataFrame(logs)

    if return_aux:
        return log_df, source_aux
    return log_df


class FrameSupervision(NamedTuple):
    bitmaps: Optional[np.ndarray]
    log: Optional[pd.DataFrame]
    source_aux: Optional[dict]
    sfm_rows: Optional[pd.DataFrame]
    success: bool


def run_frame_supervision(frame_id, cluster_csv_path, cluster_mask_path, depth_rel, *,
                          out_dir, camera, d_max, tau_sky, plane_iters, plane_thresh,
                          plane_improve_ratio, use_plane):
    """仅以本帧的有效观测拟合深度。无双帧观测时由调用方使用 DA3 原始深度。"""
    rows = None
    if cluster_csv_path is None or cluster_mask_path is None:
        print("  [Supervision] No clustering results available.")
        return FrameSupervision(None, None, None, None, False)
    try:
        frame_table = pd.read_csv(cluster_csv_path)
        columns = ['frame_id', 'mask_id', 'point_id', 'pixel_x', 'pixel_y', 'X', 'Y', 'Z', 'omega']
        numeric = frame_table[columns].apply(pd.to_numeric, errors='coerce')
        valid = np.isfinite(numeric.to_numpy(dtype=np.float64)).all(axis=1)
        if not valid.all():
            print(f"  [Supervision] Discarded {int((~valid).sum())} invalid triangulated points.")
        if not valid.any():
            print("  [Supervision] No valid multi-view observations. Skipping depth fitting.")
            return FrameSupervision(None, None, None, None, False)

        rows = numeric.loc[valid].astype(np.float64)
        for col in ('frame_id', 'mask_id', 'point_id'):
            rows[col] = rows[col].astype(np.int64)
        bitmaps = load_masks_npz(cluster_mask_path)
        log, source_aux = process_one_frame(
            frame=frame_id, df_all=rows, depth_rel_r=depth_rel, bitmaps=bitmaps, out_dir=out_dir,
            fx=camera.fx, fy=camera.fy, cx=camera.cx, cy=camera.cy,
            d_max=d_max, tau_sky=tau_sky, plane_iters=plane_iters,
            plane_thresh=plane_thresh, plane_improve_ratio=plane_improve_ratio,
            use_plane=use_plane, return_aux=True,
        )
        return FrameSupervision(bitmaps, log, source_aux, rows, True)
    except Exception as exc:
        print(f"  [Supervision] Depth fitting failed: {exc}")
        return FrameSupervision(None, None, None, rows, False)


def build_fitted_valid_from_supervision_log(sv_log_df, num_masks):
    """
    根据 supervision.process_one_frame 返回的日志判断哪些 mask 真正拟合成几何模型。

    只有 shape_type 为 plane / cylinder / ellipsoid 的 mask 记为 True；
    affine / sky / none 都表示没有被几何模型接管。
    """
    fitted_valid = np.zeros(int(num_masks), dtype=np.bool_)
    if sv_log_df is None or num_masks <= 0:
        return fitted_valid
    if not hasattr(sv_log_df, 'columns') or 'mask_id' not in sv_log_df.columns or 'shape_type' not in sv_log_df.columns:
        return fitted_valid

    geom_types = {'plane', 'cylinder', 'ellipsoid'}
    for _, row in sv_log_df.iterrows():
        shape_type = str(row.get('shape_type', '')).lower()
        if shape_type not in geom_types:
            continue
        try:
            mid = int(row['mask_id'])
        except Exception:
            continue
        if 0 <= mid < num_masks:
            fitted_valid[mid] = True
    return fitted_valid


def get_depth_source_label_map(bitmaps, sv_log_df, source_aux, image_shape, depth=None):
    """获取 supervision 输出的像素级深度来源标签图。

    优先级：
    1) process_one_frame(return_aux=True) 返回的 source_label_map；
    2) supervision 日志 + bitmaps 栅格化；
    3) 旧日志只知道 geometry/non-geometry 时，non-geometry 归入 affine_failed，保持旧策略。
    """
    H, W = image_shape[:2]

    if isinstance(source_aux, dict):
        src = source_aux.get("source_label_map", None)
        if src is not None:
            src = np.asarray(src, dtype=np.uint8)
            if src.shape == (H, W):
                return src
            if src.ndim == 2:
                return cv2.resize(src, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.uint8)

    bitmaps_np = None
    if bitmaps is not None:
        bitmaps_np = np.asarray(bitmaps).astype(bool)
        if bitmaps_np.ndim == 2:
            bitmaps_np = bitmaps_np[None, ...]
        if bitmaps_np.ndim != 3 or bitmaps_np.shape[1:] != (H, W):
            bitmaps_np = None

    if bitmaps_np is not None and sv_log_df is not None:
        try:
            mask_source_labels = build_mask_source_from_supervision_log(sv_log_df, bitmaps_np.shape[0])
            src = rasterize_mask_source_labels(bitmaps_np, mask_source_labels, default=DEPTH_SOURCE_UNKNOWN)
            if src.shape == (H, W):
                return src.astype(np.uint8)
        except Exception:
            pass

        fitted_valid = build_fitted_valid_from_supervision_log(sv_log_df, bitmaps_np.shape[0])
        src = np.full((H, W), DEPTH_SOURCE_AFFINE_FAILED, dtype=np.uint8)
        if fitted_valid.any():
            src[bitmaps_np[fitted_valid].any(axis=0)] = DEPTH_SOURCE_GEOMETRY
        return src

    src = np.full((H, W), DEPTH_SOURCE_AFFINE_FAILED, dtype=np.uint8)
    if depth is not None:
        d = np.asarray(depth)
        valid_depth = (d > 0.1) & (d < 100.0) & np.isfinite(d)
        if valid_depth.shape == (H, W):
            src[~valid_depth] = DEPTH_SOURCE_UNKNOWN
    return src


def build_depth_source_region_masks(bitmaps, sv_log_df, source_aux, image_shape, depth=None,
                                    *, valid_depth_only):
    """返回 geometry / affine / affine_failed 三类像素区域。"""
    H, W = image_shape[:2]
    src = get_depth_source_label_map(bitmaps, sv_log_df, source_aux, image_shape, depth=depth)

    valid_depth = np.ones((H, W), dtype=np.bool_)
    if valid_depth_only and depth is not None:
        d = np.asarray(depth)
        if d.shape == (H, W):
            valid_depth = (d > 0.1) & (d < 100.0) & np.isfinite(d)

    geometry_mask = (src == DEPTH_SOURCE_GEOMETRY) & valid_depth
    affine_mask = (src == DEPTH_SOURCE_AFFINE) & valid_depth
    affine_failed_mask = (src == DEPTH_SOURCE_AFFINE_FAILED) & valid_depth
    non_geometry_mask = (affine_mask | affine_failed_mask) & valid_depth
    return {
        "source_label_map": src,
        "valid_depth_mask": valid_depth,
        "geometry_mask": geometry_mask.astype(np.bool_),
        "affine_mask": affine_mask.astype(np.bool_),
        "affine_failed_mask": affine_failed_mask.astype(np.bool_),
        "non_geometry_mask": non_geometry_mask.astype(np.bool_),
    }


def build_unfitted_region_mask(bitmaps, sv_log_df, image_shape, depth=None, source_aux=None,
                               *, valid_depth_only):
    """构造“没有拟合成几何模型”的像素区域。

    逻辑与 gaussian_sampling.py 保持一致：已拟合 plane/cylinder/ellipsoid 的 mask 被认为由几何模型接管，
    其余区域属于 no-model/unfitted 区域。缺少 mask/log 时，保守地把整张有效深度图视为非几何区域。
    """
    H, W = image_shape[:2]
    valid_depth = np.ones((H, W), dtype=np.bool_)
    if valid_depth_only and depth is not None:
        d = np.asarray(depth)
        valid_depth = (d > 0.1) & (d < 100.0) & np.isfinite(d)

    if source_aux is not None:
        source_masks = build_depth_source_region_masks(bitmaps, sv_log_df, source_aux, image_shape, depth=depth,
            valid_depth_only=valid_depth_only)
        non_geometry = source_masks["non_geometry_mask"] & valid_depth
        bitmaps_np_for_count = np.asarray(bitmaps).astype(bool) if bitmaps is not None else np.empty((0, H, W), dtype=bool)
        if bitmaps_np_for_count.ndim == 2:
            bitmaps_np_for_count = bitmaps_np_for_count[None, ...]
        n_masks = int(bitmaps_np_for_count.shape[0]) if bitmaps_np_for_count.ndim == 3 else 0
        fitted_valid = build_fitted_valid_from_supervision_log(sv_log_df, n_masks) if n_masks > 0 else np.zeros(0, dtype=bool)
        geom_count = int(fitted_valid.sum())
        return non_geometry.astype(np.bool_), geom_count, n_masks

    if bitmaps is None or sv_log_df is None:
        return valid_depth, 0, 0

    bitmaps_np = np.asarray(bitmaps).astype(bool)
    if bitmaps_np.ndim == 2:
        bitmaps_np = bitmaps_np[None, ...]
    if bitmaps_np.ndim != 3 or bitmaps_np.shape[1:] != (H, W):
        return valid_depth, 0, int(bitmaps_np.shape[0]) if bitmaps_np.ndim == 3 else 0

    fitted_valid = build_fitted_valid_from_supervision_log(sv_log_df, bitmaps_np.shape[0])
    if fitted_valid.any():
        fitted_union = bitmaps_np[fitted_valid].any(axis=0)
    else:
        fitted_union = np.zeros((H, W), dtype=np.bool_)
    unfitted_region = (~fitted_union) & valid_depth
    return unfitted_region.astype(np.bool_), int(fitted_valid.sum()), int(len(fitted_valid))
