#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MOGS+：逐帧跟踪、深度估计、几何监督与高斯地图更新。
"""

import os
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["LC_ALL"] = "C.UTF-8"
os.environ["LANG"] = "C.UTF-8"

import gc
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

import gaussian_splatting as gs
import tracking
import triangulation
import model
import cluster
import supervision as sv
import gaussian_sampling as sampling
import rgc_adaptive_init as rgc_init
from gaussian_splatting import GaussianParams, CameraParams, StrategyParams

gs.configure_extension_hashing()


# ===================== 路径与参数配置 =====================
IMAGE_FOLDER = "/data/WYM/kitti/odometry/dataset/sequences/03/image_2"
POSE_PATH = "/data/WYM/kitti/odometry/poses/03.txt"
SUPERPOINT_WEIGHTS = "/data/WYM/models/SL/superpoint_v1.pth"

DA3_MODEL_DIR = "/data/WYM/models/DA3/giant_model_json"
SA2_CHECKPOINT = "/data/WYM/models/SA2/checkpoints/sam2.1_hiera_base_plus.pt"
SA2_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"

OUTPUT_ROOT_DIR = Path("/data/WYM/models/SL/run/output/")
FRAME_CSV_DIR = OUTPUT_ROOT_DIR / "point_images" / "per_frame_csvs"
DA3_OUTPUT_FOLDER = OUTPUT_ROOT_DIR / "da3_depth"
SA2_MASK_FOLDER = OUTPUT_ROOT_DIR / "sa2_mask" / "masks"
CLUSTER_MASK_DIR = OUTPUT_ROOT_DIR / "cluster" / "bitmaps_merged"
CLUSTER_CSV_DIR = OUTPUT_ROOT_DIR / "cluster" / "per_frame_csvs"
SUPERVISION_OUTPUT_DIR = OUTPUT_ROOT_DIR / "supervision"
GSPLAT_OUTPUT_DIR = OUTPUT_ROOT_DIR / "gsplat"

START_FRAME = 0

# ===================== 高斯初始化与区域控制 =====================
# 关闭数量控制时，从全部有效深度像素初始化高斯。
GS_INIT_QUANTITY_CONTROL_ENABLE = True
# 控制训练期增密的区域限制。合并由 GS_MERGE_ENABLE 单独控制。
GS_TRAIN_REGION_CONTROL_ENABLE = True

# 可见旧高斯达到阈值后，仅在几何和仿射区域边缘及有效特征点补充高斯。
VISIBLE_GAUSSIAN_TEMPORAL_FILTER_THRESHOLD = 100_000

MAX_KEYPOINTS = 1024


# ===================== Supervision 参数 =====================
SV_D_MAX = 100.0
SV_TAU_SKY = 0.01
SV_PLANE_USE = True
SV_PLANE_ITERS = 200
SV_PLANE_THRESH = 0.10
SV_PLANE_IMPROVE_RATIO = 0.15


# ===================== SAM2 分割参数 =====================
SA2_POINTS_PER_SIDE = 48
SA2_PRED_IOU_THRESH = 0.80
SA2_STABILITY_SCORE_THRESH = 0.80
SA2_BOX_NMS_THRESH = 0.40
SA2_CROP_N_LAYERS = 0
SA2_CROP_N_POINTS_DOWNSCALE_FACTOR = 0
SA2_MIN_MASK_REGION_AREA = 0


# ===================== GSplat 训练参数 =====================
GS_ITERS = 300
GS_EARLY_STOP_LOSS = 0.001
GS_MIN_ITERS_BEFORE_EARLY_STOP = 100
GS_MIN_ITERS_AFTER_DENSITY_EVENT = 20


# ===================== Quantity 像素采样 =====================
QUANTITY_EDGE_WIDTH = 1                    # 边缘宽度（像素）
QUANTITY_EDGE_MODE = "inner"               # inner / outer / both
QUANTITY_GRAD_BLOCK_SIZE = 2               # 高梯度区域扩张窗口
QUANTITY_REL_GRAD_THRESHOLD = 3.0
QUANTITY_SPARSE_STRIDE = 8                 # 低纹理区域采样步长
QUANTITY_SPARSE_RANDOM_RATIO = None        # 指定比例后覆盖步长
QUANTITY_GRADIENT_METHOD = "mask_mean_ratio"  # mask_mean_ratio / mask_zscore / local_mean_ratio
QUANTITY_INCLUDE_UNFITTED_REGION = True
QUANTITY_UNFITTED_RANDOM_RATIO = 0.30      # 分块引导前的非几何区域采样比例
QUANTITY_VALID_DEPTH_ONLY = True
QUANTITY_MAX_POINTS = None                 # 普通 Quantity 分支的每帧采样上限
QUANTITY_RANDOM_SEED = 0

QUANTITY_CONFIG = sampling.QuantityConfig(
    edge_width=QUANTITY_EDGE_WIDTH,
    edge_mode=QUANTITY_EDGE_MODE,
    grad_block_size=QUANTITY_GRAD_BLOCK_SIZE,
    rel_grad_threshold=QUANTITY_REL_GRAD_THRESHOLD,
    sparse_stride=QUANTITY_SPARSE_STRIDE,
    sparse_random_ratio=QUANTITY_SPARSE_RANDOM_RATIO,
    gradient_method=QUANTITY_GRADIENT_METHOD,
    include_unfitted_region=QUANTITY_INCLUDE_UNFITTED_REGION,
    unfitted_random_ratio=QUANTITY_UNFITTED_RANDOM_RATIO,
    valid_depth_only=QUANTITY_VALID_DEPTH_ONLY,
    max_points=QUANTITY_MAX_POINTS,
    random_seed=QUANTITY_RANDOM_SEED,
)


# ===================== 分块渲染引导采样 =====================
RENDER_GUIDED_DENSIFY_ENABLE = True
RENDER_GUIDED_START_FRAME_OFFSET = 3       # 相对 START_FRAME 的帧号偏移
RENDER_GUIDED_VALID_DEPTH_ONLY = True
RENDER_GUIDED_MIN_REGION_PIXELS = 200
RENDER_GUIDED_GRID_N = 8                   # 每行和每列的分块数
RENDER_GUIDED_MIN_BLOCK_SOURCE_RATIO = 0.07

# 局部残差决定采样概率，以下阈值仅用于初始化。
RENDER_GUIDED_MIN_PSNR = 18.0
RENDER_GUIDED_MIN_SSIM = 0.06
RENDER_GUIDED_MAX_MAE = 0.06
RENDER_GUIDED_SEVERE_MIN_PSNR = 9.0
RENDER_GUIDED_SEVERE_MIN_SSIM = 0.02
RENDER_GUIDED_SEVERE_MAX_MAE = 0.25

RENDER_GUIDED_AFFINE_RATIO = 0.18
RENDER_GUIDED_UNFITTED_MEDIUM_RATIO = 0.12
RENDER_GUIDED_UNFITTED_DENSE_RATIO = 0.18
RENDER_GUIDED_UNFITTED_NO_TRIGGER_RATIO = 0.05


# ===================== RGC 自适应初始化 =====================
RGC_ADAPTIVE_INIT_ENABLE = True
RGC_AFFINE_RATE_HALF_WIDTH = 0.005         # 仿射采样率在中心值上下浮动 0.5 个百分点
RGC_BOUNDARY_CORE_PROBABILITY = 0.995
RGC_BOUNDARY_TAIL_STRENGTH = 0.05
RGC_BOUNDARY_TAIL_SIGMA = 1.25
RGC_BOUNDARY_SUPPORT_WIDTH = max(3, int(QUANTITY_EDGE_WIDTH))
RGC_GRADIENT_TRANSITION_FRACTION = 0.03
RGC_FEATURE_SIGMA = 0.50
RGC_FEATURE_CUTOFF = 1.50
RGC_AFFINE_COUNT_SCALE = 20.0
RGC_AFFINE_REL_ERROR_SCALE = 0.05
RGC_QUALITY_TRANSITION_WIDTH = 0.05
RGC_QUALITY_MEDIUM_HALF_WIDTH = 0.005

RGC_ADAPTIVE_CONFIG = rgc_init.AdaptiveInitConfig(
    edge_core_probability=RGC_BOUNDARY_CORE_PROBABILITY,
    boundary_total_width=RGC_BOUNDARY_SUPPORT_WIDTH,
    edge_tail_strength=RGC_BOUNDARY_TAIL_STRENGTH,
    edge_tail_sigma=RGC_BOUNDARY_TAIL_SIGMA,
    gradient_transition_fraction=RGC_GRADIENT_TRANSITION_FRACTION,
    feature_sigma=RGC_FEATURE_SIGMA,
    feature_cutoff=RGC_FEATURE_CUTOFF,
    affine_center=RENDER_GUIDED_AFFINE_RATIO,
    affine_halfwidth=RGC_AFFINE_RATE_HALF_WIDTH,
    affine_count_scale=RGC_AFFINE_COUNT_SCALE,
    affine_error_scale=RGC_AFFINE_REL_ERROR_SCALE,
)


# ===================== 历史高斯可见性筛选 =====================
VISIBLE_GAUSSIAN_DISTANCE_FILTER_ENABLE = True
VISIBLE_GAUSSIAN_MAX_WORLD_DISTANCE = 90   # 到相机中心的最大距离（米）
VISIBLE_GAUSSIAN_FRUSTUM_MARGIN = 50       # 视锥边界余量（像素）
VISIBLE_GAUSSIAN_FILTER_CHUNKS = 3         # 当前视锥筛选实现要求分 3 批


# ===================== 相机内参与高斯优化 =====================
# 更换序列时同步核对图像尺寸、内参和位姿文件。
GS_CAMERA = CameraParams(
    width=1242,
    height=375,
    fx=721.5377,
    fy=721.5377,
    cx=609.5593,
    cy=172.8540,
)

GS_CONFIG = GaussianParams(
    sh_degree=3,
    init_opacity=0.1,
    init_scale=0.01,
    lr_means=1.6e-4,
    lr_quats=0.001,
    lr_scales=5e-3,
    lr_opacities=0.1,
    lr_sh=8e-3,
    loss_l1_weight=0.8,
    loss_ssim_weight=0.2,
    lr_decay_rate=1e-6,
    lr_decay_interval=3000,
    scale_clamp_min=0.001,
    scale_clamp_max=1.0,
    near_plane=0.01,
    far_plane=200.0,
    radius_clip=1.0,
)


# ===================== 训练期密度控制 =====================
# 调度以每帧的局部迭代次数为准。
GS_DENSITY_ENABLE = True
GS_DENSITY_VERBOSE = False
GS_DENSITY_START_ITER = 100
GS_DENSITY_STOP_ITER = 200
GS_DENSITY_INTERVAL = 100

# 几何、仿射和区域外像素分别使用对应的屏幕梯度倍率。
GS_DENSITY_GROW_GRAD2D = 0.0002
GS_DENSITY_GROW_SCALE3D = 0.05
GS_DENSITY_GEOMETRY_GRAD_SCALE = 2.0
GS_DENSITY_AFFINE_GRAD_SCALE = 2.0
GS_DENSITY_OUTSIDE_GRAD_SCALE = 5.0
GS_DENSITY_MIN_VISIBILITY_COUNT = 5

# 限制几何和仿射区域外的新增比例。
GS_DENSITY_OUTSIDE_GROW_RATIO = 0.05
GS_DENSITY_MIN_PRIORITY_HIT_RATIO = 0.50
GS_DENSITY_MASK_DILATION = 0  # 可靠区域的膨胀半径（像素）
GS_DENSITY_MASK_MISSING_POLICY = "skip"  # 无可靠区域时跳过增密或使用 whole_image

# 用绝对和相对容差检查投影深度与监督深度的一致性。
GS_DENSITY_REQUIRE_DEPTH_CONSISTENCY = True
GS_DENSITY_DEPTH_ABS_TOLERANCE = 0.15
GS_DENSITY_DEPTH_REL_TOLERANCE = 0.03

GS_DENSITY_MAX_GROW_PER_EVENT = 3000
GS_DENSITY_MAX_GROW_RATIO = 0.03
GS_DENSITY_SPLIT_SCALE_FACTOR = 1.6
GS_DENSITY_SPLIT_POSITION_STD = 0.5
GS_DENSITY_SPLIT_SHRINK_FACTOR = 0.5
GS_DENSITY_VALIDATE_SPLIT_CHILDREN = True
GS_DENSITY_SPLIT_VALIDATION_ATTEMPTS = 4
GS_DENSITY_PRESERVE_GROW_OPACITY = True

# 低不透明度剪枝
GS_DENSITY_PRUNE_OPACITY = 0.012
GS_DENSITY_MAX_PRUNE_RATIO = 0.10
GS_DENSITY_MIN_GAUSSIANS = 100


# ===================== 高斯合并 =====================
# 阈值只统计本帧参与训练的高斯。合并与增密、剪枝共用迭代调度。
GS_MERGE_ENABLE = True
GS_MERGE_TRIGGER_TRAIN_GAUSSIANS = 300_000

GS_MERGE_VOXEL_SIZE = 0.20                 # 候选配对体素边长（米）
GS_MERGE_DISTANCE_SCALE = 0.60             # 以两个高斯中较小的平均尺度为基准
GS_MERGE_SCALE_REL_TOLERANCE = 0.30        # 三轴尺度的最大相对差
GS_MERGE_QUAT_COSINE_MIN = 0.95            # 归一化四元数内积绝对值下限
GS_MERGE_DC_COLOR_L2_MAX = 0.10
GS_MERGE_SH_MAE_MAX = 0.10
GS_MERGE_OPACITY_DIFF_MAX = 0.12

GS_MERGE_MAX_PER_EVENT = 1_000_000         # 单次合并对数上限，同时受比例限制
GS_MERGE_MAX_RATIO = 0.20
GS_MERGE_MIN_VISIBILITY_COUNT = 2
GS_MERGE_COMPARE_CHUNK_SIZE = 65_536       # 分批比较候选对以限制显存占用

GS_STRATEGY = StrategyParams(
    enabled=GS_DENSITY_ENABLE,
    verbose=GS_DENSITY_VERBOSE,
    region_control_enabled=GS_TRAIN_REGION_CONTROL_ENABLE,
    densify_start_iter=GS_DENSITY_START_ITER,
    densify_stop_iter=GS_DENSITY_STOP_ITER,
    densify_interval=GS_DENSITY_INTERVAL,
    grow_grad2d=GS_DENSITY_GROW_GRAD2D,
    grow_scale3d=GS_DENSITY_GROW_SCALE3D,
    geometry_grad_scale=GS_DENSITY_GEOMETRY_GRAD_SCALE,
    affine_grad_scale=GS_DENSITY_AFFINE_GRAD_SCALE,
    outside_grad_scale=GS_DENSITY_OUTSIDE_GRAD_SCALE,
    min_visibility_count=GS_DENSITY_MIN_VISIBILITY_COUNT,
    outside_grow_ratio=GS_DENSITY_OUTSIDE_GROW_RATIO,
    min_priority_hit_ratio=GS_DENSITY_MIN_PRIORITY_HIT_RATIO,
    mask_dilation=GS_DENSITY_MASK_DILATION,
    mask_missing_policy=GS_DENSITY_MASK_MISSING_POLICY,
    require_depth_consistency=GS_DENSITY_REQUIRE_DEPTH_CONSISTENCY,
    depth_abs_tolerance=GS_DENSITY_DEPTH_ABS_TOLERANCE,
    depth_rel_tolerance=GS_DENSITY_DEPTH_REL_TOLERANCE,
    max_gaussians=None,  # 不设全局上限
    max_grow_per_event=GS_DENSITY_MAX_GROW_PER_EVENT,
    max_grow_ratio=GS_DENSITY_MAX_GROW_RATIO,
    split_scale_factor=GS_DENSITY_SPLIT_SCALE_FACTOR,
    split_position_std=GS_DENSITY_SPLIT_POSITION_STD,
    split_shrink_factor=GS_DENSITY_SPLIT_SHRINK_FACTOR,
    validate_split_children=GS_DENSITY_VALIDATE_SPLIT_CHILDREN,
    split_validation_attempts=GS_DENSITY_SPLIT_VALIDATION_ATTEMPTS,
    preserve_grow_opacity=GS_DENSITY_PRESERVE_GROW_OPACITY,
    prune_opa=GS_DENSITY_PRUNE_OPACITY,
    max_prune_ratio=GS_DENSITY_MAX_PRUNE_RATIO,
    min_gaussians=GS_DENSITY_MIN_GAUSSIANS,
    merge_enabled=GS_MERGE_ENABLE,
    merge_trigger_gaussians=GS_MERGE_TRIGGER_TRAIN_GAUSSIANS,
    merge_voxel_size=GS_MERGE_VOXEL_SIZE,
    merge_distance_scale=GS_MERGE_DISTANCE_SCALE,
    merge_scale_rel_tolerance=GS_MERGE_SCALE_REL_TOLERANCE,
    merge_quat_cosine_min=GS_MERGE_QUAT_COSINE_MIN,
    merge_dc_color_l2_max=GS_MERGE_DC_COLOR_L2_MAX,
    merge_sh_mae_max=GS_MERGE_SH_MAE_MAX,
    merge_opacity_diff_max=GS_MERGE_OPACITY_DIFF_MAX,
    merge_max_per_event=GS_MERGE_MAX_PER_EVENT,
    merge_max_ratio=GS_MERGE_MAX_RATIO,
    merge_min_visibility_count=GS_MERGE_MIN_VISIBILITY_COUNT,
    merge_compare_chunk_size=GS_MERGE_COMPARE_CHUNK_SIZE,
)


# ===================== 环境设置 =====================
os.environ["OPENCV_OPENCL_RUNTIME"] = ""
TEMP_DIR = "/data/WYM/tmp"
os.makedirs(TEMP_DIR, exist_ok=True)
tempfile.tempdir = TEMP_DIR
os.environ["TMPDIR"] = TEMP_DIR
os.environ["TEMP"] = TEMP_DIR
os.environ["TMP"] = TEMP_DIR
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"


def main():
    """逐帧更新高斯地图，返回最终 CPU 地图状态。未成功初始化时返回 None。"""

    # ===================== 运行准备 =====================
    initialization = rgc_init.PointInitializationConfig(
        quantity=QUANTITY_CONFIG,
        adaptive=RGC_ADAPTIVE_CONFIG,
        quantity_control_enabled=GS_INIT_QUANTITY_CONTROL_ENABLE,
        adaptive_enabled=RGC_ADAPTIVE_INIT_ENABLE,
    )
    guidance = sampling.RenderGuidanceConfig(
        densify_enable=RENDER_GUIDED_DENSIFY_ENABLE,
        start_frame_offset=RENDER_GUIDED_START_FRAME_OFFSET,
        valid_depth_only=RENDER_GUIDED_VALID_DEPTH_ONLY,
        min_region_pixels=RENDER_GUIDED_MIN_REGION_PIXELS,
        grid_n=RENDER_GUIDED_GRID_N,
        min_block_source_ratio=RENDER_GUIDED_MIN_BLOCK_SOURCE_RATIO,
        min_psnr=RENDER_GUIDED_MIN_PSNR,
        min_ssim=RENDER_GUIDED_MIN_SSIM,
        max_mae=RENDER_GUIDED_MAX_MAE,
        severe_min_psnr=RENDER_GUIDED_SEVERE_MIN_PSNR,
        severe_min_ssim=RENDER_GUIDED_SEVERE_MIN_SSIM,
        severe_max_mae=RENDER_GUIDED_SEVERE_MAX_MAE,
        affine_ratio=RENDER_GUIDED_AFFINE_RATIO,
        unfitted_medium_ratio=RENDER_GUIDED_UNFITTED_MEDIUM_RATIO,
        unfitted_dense_ratio=RENDER_GUIDED_UNFITTED_DENSE_RATIO,
        unfitted_no_trigger_ratio=RENDER_GUIDED_UNFITTED_NO_TRIGGER_RATIO,
        rgc_quality_transition_width=RGC_QUALITY_TRANSITION_WIDTH,
        rgc_quality_medium_half_width=RGC_QUALITY_MEDIUM_HALF_WIDTH,
    )
    rendering = gs.GaussianRenderConfig(
        camera=GS_CAMERA,
        gaussians=GS_CONFIG,
        strategy=GS_STRATEGY,
        distance_filter_enabled=VISIBLE_GAUSSIAN_DISTANCE_FILTER_ENABLE,
        max_world_distance=VISIBLE_GAUSSIAN_MAX_WORLD_DISTANCE,
        frustum_margin=VISIBLE_GAUSSIAN_FRUSTUM_MARGIN,
        visibility_chunks=VISIBLE_GAUSSIAN_FILTER_CHUNKS,
    )

    for directory in (FRAME_CSV_DIR, DA3_OUTPUT_FOLDER, SA2_MASK_FOLDER,
                      CLUSTER_MASK_DIR, CLUSTER_CSV_DIR, SUPERVISION_OUTPUT_DIR,
                      GSPLAT_OUTPUT_DIR):
        Path(directory).mkdir(parents=True, exist_ok=True)

    print("Loading camera poses...")
    R_list, t_list = triangulation.load_poses(POSE_PATH)
    num_poses = len(R_list)
    pipeline_K = np.array(
        [[GS_CAMERA.fx, 0.0, GS_CAMERA.cx],
         [0.0, GS_CAMERA.fy, GS_CAMERA.cy],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    Ps = [
        pipeline_K @ np.hstack((R_list[i], t_list[i].reshape(3, 1)))
        for i in range(num_poses)
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("[1/4] Initializing tracking...")
    tracker = tracking.TrackingSystem(device, SUPERPOINT_WEIGHTS, MAX_KEYPOINTS)
    print("[2/4] Loading DA3 and SAM2...")
    da3_model, mask_generator = model.initialize_models(
        device, SA2_CONFIG, SA2_CHECKPOINT, DA3_MODEL_DIR,
        points_per_side=SA2_POINTS_PER_SIDE,
        pred_iou_thresh=SA2_PRED_IOU_THRESH,
        stability_score_thresh=SA2_STABILITY_SCORE_THRESH,
        box_nms_thresh=SA2_BOX_NMS_THRESH,
        crop_n_layers=SA2_CROP_N_LAYERS,
        crop_n_points_downscale_factor=SA2_CROP_N_POINTS_DOWNSCALE_FACTOR,
        min_mask_region_area=SA2_MIN_MASK_REGION_AREA,
    )
    print("[3/4] GSplat ready.")
    print("[4/4] Supervision ready.")

    point_cache = {}
    tracker_initialized = False
    prev_gs_state = None
    sh_dim = (GS_CONFIG.sh_degree + 1) ** 2

    # ===================== 逐帧建图 =====================
    print("\nStarting frame-by-frame mapping.")
    for frame_id in range(START_FRAME, num_poses):
        img_path = os.path.join(IMAGE_FOLDER, f"{frame_id:06d}.png")
        if not os.path.isfile(img_path):
            print(f"[Frame {frame_id:06d} skipped] Missing image: {img_path}")
            continue
        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            print(f"[Frame {frame_id:06d} skipped] Cannot read image: {img_path}")
            continue
        print(f"\n[Frame {frame_id:06d}] {os.path.basename(img_path)}")
        print("-" * 55)
        expected_gs_shape = (int(GS_CAMERA.height), int(GS_CAMERA.width))
        if image_bgr.shape[:2] != expected_gs_shape:
            raise ValueError(
                f"Frame {frame_id:06d} has image shape {image_bgr.shape[:2]}, "
                f"but GS_CAMERA expects {expected_gs_shape}. Check the sequence and intrinsics."
            )

        # -------------------- 2. 特征提取与跨帧跟踪 --------------------
        # 首个有效帧只建立跟踪参考，下一帧才有双帧观测。
        if not tracker_initialized:
            id_map_curr = tracker.initialize_first_frame(image_bgr, frame_id)
            tracker_initialized = True
            print(f"  [Tracking] Reference frame set, keypoints={len(id_map_curr)}")
            print(f"[Frame {frame_id:06d} complete]")
            continue

        id_map_curr = tracker.process_frame(image_bgr, frame_id)
        print(f"  [Tracking] keypoints={len(id_map_curr)}")

        # -------------------- 3. 多视图三角化 --------------------
        triangulation.update_triangulated_points(
            id_map_curr.values(), tracker, point_cache, Ps, R_list, t_list, pipeline_K
        )

        csv_path = triangulation.write_frame_points_csv(
            FRAME_CSV_DIR, frame_id, id_map_curr.values(), tracker.feature_obs,
            point_cache, R_list[frame_id], t_list[frame_id],
        )

        # -------------------- 5. DA3 深度估计与 SAM2 分割 --------------------
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        current_pose = np.eye(4, dtype=np.float64)
        current_pose[:3, :3] = R_list[frame_id]
        current_pose[:3, 3] = t_list[frame_id]

        raw_depth, mask_path = model.process_frame_da3_sa2(
            frame_id, img_path, image_rgb, da3_model, mask_generator,
            device, DA3_OUTPUT_FOLDER, SA2_MASK_FOLDER,
        )
        if raw_depth is None:
            print(f"[Frame {frame_id:06d} skipped] No DA3 depth available.")
            continue

        # -------------------- 6. cluster --------------------
        depth_rel = model.relative_depth(raw_depth)
        cluster_mask_path = None
        cluster_csv_path = None
        if mask_path is not None:
            try:
                cluster_mask_path, cluster_csv_path = cluster.process_clustering_for_frame(
                    frame_id, depth_rel, mask_path, csv_path,
                    output_mask_dir=CLUSTER_MASK_DIR, output_csv_dir=CLUSTER_CSV_DIR,
                )
            except Exception as exc:
                print(f"  [Clustering] Failed to assign masks: {exc}")

        # -------------------- 7. supervision --------------------
        supervision = sv.run_frame_supervision(
            frame_id, cluster_csv_path, cluster_mask_path, depth_rel,
            out_dir=SUPERVISION_OUTPUT_DIR, camera=GS_CAMERA,
            d_max=SV_D_MAX, tau_sky=SV_TAU_SKY, plane_iters=SV_PLANE_ITERS,
            plane_thresh=SV_PLANE_THRESH, plane_improve_ratio=SV_PLANE_IMPROVE_RATIO,
            use_plane=SV_PLANE_USE,
        )
        # 初次建图必须有监督深度。已有地图时允许回退到当前帧 DA3 深度。
        depth = triangulation.load_frame_depth(
            frame_id, image_rgb.shape, supervision_success=supervision.success,
            supervision_dir=SUPERVISION_OUTPUT_DIR,
            raw_depth=raw_depth if prev_gs_state is not None else None,
        )
        if depth is None or (prev_gs_state is None and not np.any(depth > 0)):
            print(f"[Frame {frame_id:06d} skipped] Waiting for valid absolute depth.")
            continue

        # -------------------- 8. gsplat --------------------
        if GS_TRAIN_REGION_CONTROL_ENABLE:
            density_source_masks = sv.build_depth_source_region_masks(
                supervision.bitmaps,
                supervision.log,
                supervision.source_aux,
                image_rgb.shape,
                depth=depth,
                valid_depth_only=RENDER_GUIDED_VALID_DEPTH_ONLY,
            )
            density_geometry_mask = density_source_masks['geometry_mask']
            density_affine_mask = density_source_masks['affine_mask']
        else:
            density_geometry_mask = None
            density_affine_mask = None

        precomputed_visible_mask_old = None
        edges_only = False
        if prev_gs_state is not None and 'means' in prev_gs_state and len(prev_gs_state['means']) > 0:
            max_visible_distance = (
                VISIBLE_GAUSSIAN_MAX_WORLD_DISTANCE
                if VISIBLE_GAUSSIAN_DISTANCE_FILTER_ENABLE else None
            )
            precomputed_visible_mask_old = gs.compute_visible_mask(
                prev_gs_state['means'],
                current_pose,
                GS_CAMERA,
                device,
                margin=VISIBLE_GAUSSIAN_FRUSTUM_MARGIN,
                max_world_distance=max_visible_distance,
                num_chunks=VISIBLE_GAUSSIAN_FILTER_CHUNKS,
            )
            has_many_visible_old, _ = gs.has_excessive_visible_gaussians(
                precomputed_visible_mask_old, threshold=VISIBLE_GAUSSIAN_TEMPORAL_FILTER_THRESHOLD,
            )
            edges_only = (
                GS_INIT_QUANTITY_CONTROL_ENABLE and has_many_visible_old
            )

        frame_quantity_config = sampling.make_quantity_config_for_frame(
            random_seed=QUANTITY_RANDOM_SEED + frame_id, base_quantity_config=QUANTITY_CONFIG,
        )
        block_ratio_map = None
        if (GS_INIT_QUANTITY_CONTROL_ENABLE and not edges_only and guidance.densify_enable
                and frame_id >= START_FRAME + guidance.start_frame_offset):
            block_ratio_map = gs.sampling_probabilities_from_map(
                prev_gs_state, precomputed_visible_mask_old, image_rgb, depth, current_pose,
                supervision, device, rendering, guidance, RGC_ADAPTIVE_INIT_ENABLE,
            )

        visible_mask_old = None
        if prev_gs_state is not None:
            visible_mask_old = gs.filter_training_gaussians(
                prev_gs_state, precomputed_visible_mask_old, current_pose, device, rendering,
            )

        feature_coords_yx = []
        for pid in id_map_curr.values():
            obs = tracker.feature_obs.get(pid, {}).get(frame_id)
            if obs is not None:
                feature_coords_yx.append((int(round(float(obs[1]))), int(round(float(obs[0])))))

        new_points, new_colors = rgc_init.select_frame_points(
            image_rgb, depth, current_pose, GS_CAMERA, device,
            supervision=supervision, feature_coords_yx=feature_coords_yx,
            quantity_config=frame_quantity_config, block_ratio_map=block_ratio_map,
            edges_only=edges_only, initialization=initialization, guidance=guidance,
        )

        gs_trainer, frozen_state, train_gaussian_frame_ids, n_initial_new_current_frame = (
            gs.prepare_frame_trainer(
                prev_gs_state, visible_mask_old, new_points, new_colors, frame_id, device, rendering,
            )
        )
        if gs_trainer is None:
            if prev_gs_state is None:
                print(f"[Frame {frame_id:06d} skipped] No valid points for initialization.")
            else:
                print(f"[Frame {frame_id:06d} skipped] No trainable Gaussians.")
                prev_gs_state = dict(prev_gs_state, frame_count=frame_id, sh_dim=sh_dim)
        else:
            density_external_gaussians = (
                int(len(frozen_state['means']))
                if frozen_state is not None and 'means' in frozen_state else 0
            )
            gs_trainer.set_density_control_context(
                geometry_mask=density_geometry_mask,
                affine_mask=density_affine_mask,
                reference_depth=(depth if GS_TRAIN_REGION_CONTROL_ENABLE else None),
                external_gaussians=density_external_gaussians,
                gaussian_frame_ids=train_gaussian_frame_ids,
            )
            completed, _ = gs.train_gaussian_frame(
                gs_trainer, image_rgb, current_pose, iterations=GS_ITERS,
                early_stop_loss=GS_EARLY_STOP_LOSS,
                min_iters_before_early_stop=GS_MIN_ITERS_BEFORE_EARLY_STOP,
                min_iters_after_density_event=GS_MIN_ITERS_AFTER_DENSITY_EVENT,
            )

            if completed > 0:
                gs_trainer.save_frame_render(current_pose, GSPLAT_OUTPUT_DIR / f"{frame_id:06d}_rendering.png")

            train_gaussian_frame_ids, _ = gs.summarize_frame_densification(
                gs_trainer, train_gaussian_frame_ids, frame_id, n_initial_new_current_frame,
            )
            prev_gs_state = gs.collect_gaussian_map_state(
                gs_trainer, frozen_state, train_gaussian_frame_ids, frame_id,
                first_update=(prev_gs_state is None), sh_dim=sh_dim,
            )
            print(f"[Frame {frame_id:06d} complete]")

        # -------------------- 9. 释放本帧训练资源 --------------------
        del gs_trainer, frozen_state, image_bgr, image_rgb, raw_depth, depth_rel, depth
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nMapping finished.")
    return prev_gs_state


if __name__ == "__main__":
    main()
