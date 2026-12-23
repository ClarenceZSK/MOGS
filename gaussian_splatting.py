#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
流式 3D Gaussian Splatting 训练器
基于 gsplat 1.5.3，支持逐帧接收前端图像并实时训练
支持 sh_degree > 0（球谐函数）
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

import gaussian_sampling as sampling
import supervision as sv
import triangulation


def configure_extension_hashing():
    """在 gsplat 加载 CUDA 扩展前，以 UTF-8 读取编译缓存用到的源文件。"""
    try:
        import torch.utils._cpp_extension_versioner as versioner
    except ImportError:
        return

    def hash_source_files_utf8(hash_value, source_files):
        for source in source_files:
            try:
                with open(source, encoding="utf-8", errors="ignore") as stream:
                    hash_value = versioner.update_hash(hash_value, stream.read())
            except Exception:
                continue
        return hash_value

    versioner.hash_source_files = hash_source_files_utf8


@dataclass
class CameraParams:
    width: int = 1241
    height: int = 376
    fx: float = 718.856
    fy: float = 718.856
    cx: float = 607.1928
    cy: float = 185.2157
    
    def get_intrinsics_matrix(self, device="cuda"):
        K = torch.tensor([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=torch.float32, device=device)
        return K


@dataclass  
class GaussianParams:
    sh_degree: int = 0
    init_opacity: float = 0.1
    init_scale: float = 0.01
    
    lr_means: float = 1.6e-4
    lr_quats: float = 1.6e-3
    lr_scales: float = 5e-3
    lr_opacities: float = 5e-2
    lr_sh: float = 1.6e-3
    
    loss_l1_weight: float = 0.8
    loss_ssim_weight: float = 0.2
    
    lr_decay_rate: float = 0.97
    lr_decay_interval: int = 100
    
    scale_clamp_min: float = 0.001
    scale_clamp_max: float = 0.1
    
    near_plane: float = 0.01
    far_plane: float = 100.0
    radius_clip: float = 0.0


@dataclass
class StrategyParams:
    """密度控制使用正尺度和分组 Adam，与训练器的参数表示一致。"""

    enabled: bool = True
    verbose: bool = False

    # 按每帧的局部迭代次数调度。
    densify_start_iter: int = 100
    densify_stop_iter: int = 250
    densify_interval: int = 100

    # 屏幕空间梯度与直接 3D 尺度阈值。小尺度高梯度点 clone，大尺度点 split。
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.01
    geometry_grad_scale: float = 1.0
    affine_grad_scale: float = 1.0
    outside_grad_scale: float = 2.0
    min_visibility_count: int = 5

    # geometry/affine 区域优先；mask 外只允许占单次增长预算的一小部分。
    outside_grow_ratio: float = 0.10
    min_priority_hit_ratio: float = 0.50
    mask_dilation: int = 0
    mask_missing_policy: str = "skip"  # skip / whole_image
    require_depth_consistency: bool = True
    depth_abs_tolerance: float = 0.15
    depth_rel_tolerance: float = 0.03

    # 单次增密和剪枝限制。max_gaussians=None 表示无全局上限。
    max_gaussians: Optional[int] = 200000
    max_grow_per_event: int = 5000
    max_grow_ratio: float = 0.05
    split_scale_factor: float = 1.6
    split_position_std: float = 0.5
    split_shrink_factor: float = 0.5
    validate_split_children: bool = True
    split_validation_attempts: int = 4
    preserve_grow_opacity: bool = True
    prune_opa: float = 0.005
    max_prune_ratio: float = 0.10
    min_gaussians: int = 100
    region_control_enabled: bool = True

    # 合并与剪枝、克隆和分裂共用调度。
    merge_enabled: bool = False
    merge_trigger_gaussians: Optional[int] = 1000000
    merge_voxel_size: float = 0.02
    merge_distance_scale: float = 0.30
    merge_scale_rel_tolerance: float = 0.10
    merge_quat_cosine_min: float = 0.995
    merge_dc_color_l2_max: float = 0.03
    merge_sh_mae_max: float = 0.02
    merge_opacity_diff_max: float = 0.05
    merge_max_per_event: int = 100000
    merge_max_ratio: float = 0.10
    merge_min_visibility_count: int = 5
    merge_compare_chunk_size: int = 65536


class StreamingGaussianSplatting:
    def __init__(self, device="cuda", config: Optional[GaussianParams] = None,
                 strategy_config: Optional[StrategyParams] = None,
                 camera_config: Optional[CameraParams] = None):
        self.device = torch.device(device)
        self.config = config or GaussianParams()
        self.strategy_config = strategy_config or StrategyParams()
        self.camera = camera_config or CameraParams()
        
        # 球谐维度
        self.sh_dim = (self.config.sh_degree + 1) ** 2
        
        self.step = 0
        self.initialized = False
        
        self.means = nn.Parameter(torch.empty(0, 3, device=self.device))
        self.quats = nn.Parameter(torch.empty(0, 4, device=self.device))
        self.scales = nn.Parameter(torch.empty(0, 3, device=self.device))
        self.opacities = nn.Parameter(torch.empty(0, device=self.device))
        self.colors = nn.Parameter(torch.empty(0, self.sh_dim, 3, device=self.device))
        
        self.optimizer = None
        self._setup_optimizer()

        # 密度控制上下文由主函数按当前帧设置。统计量与当前高斯严格一一对应。
        self._density_geometry_mask = None
        self._density_affine_mask = None
        self._density_priority_validation_mask = None
        self._density_reference_depth = None
        self._density_context_has_priority = False
        self._density_external_gaussians = 0
        self._density_frame_ids = None
        self._density_grad_sum = None
        self._density_visible_count = None
        self._density_geometry_hits = None
        self._density_affine_hits = None
        self._density_priority_center_hits = None
        self._density_viewmat = None
        self._density_K = None
        self._density_warned_missing_means2d = False
        self._warned_ssim_loss = False
        self._density_totals = {
            'events': 0,
            'pruned': 0,
            'cloned': 0,
            'split': 0,
            'merged': 0,
        }
        # set_density_control_context() 在每帧训练开始时锁定本帧 merge 开关。
        # 这样即使第一次 merge 后数量降到阈值以下，本帧后续 200 轮事件仍可继续合并。
        self._density_merge_active = False
        self._density_merge_initial_count = 0
        self.last_density_stats = None
        
        self.background = torch.zeros(3, device=self.device)
        self.frame_count = 0
            
    def _setup_optimizer(self):
        self.optimizer = Adam([
            {'params': [self.means], 'lr': self.config.lr_means, 'name': 'means'},
            {'params': [self.quats], 'lr': self.config.lr_quats, 'name': 'quats'},
            {'params': [self.scales], 'lr': self.config.lr_scales, 'name': 'scales'},
            {'params': [self.opacities], 'lr': self.config.lr_opacities, 'name': 'opacities'},
            {'params': [self.colors], 'lr': self.config.lr_sh, 'name': 'colors'},
        ])
    
    def _build_viewmat(self, pose: np.ndarray) -> torch.Tensor:
        if pose.shape == (3, 4):
            pose = np.vstack([pose, [0, 0, 0, 1]])
        viewmat = torch.from_numpy(pose).float().to(self.device)
        return viewmat
    
    def initialize_from_depth(self, image: np.ndarray, depth: np.ndarray,
                              *, mask: Optional[np.ndarray] = None):
        """在相机坐标系内用有效深度像素初始化高斯。"""
        H, W = image.shape[:2]
        image_tensor = torch.from_numpy(image).float().to(self.device) / 255.0
        depth_tensor = torch.from_numpy(depth).float().to(self.device)
        
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        u = torch.from_numpy(u).float().to(self.device)
        v = torch.from_numpy(v).float().to(self.device)
        
        Z = depth_tensor
        X = (u - self.camera.cx) * Z / self.camera.fx
        Y = (v - self.camera.cy) * Z / self.camera.fy
        
        points_3d = torch.stack([X, Y, Z], dim=-1)
        
        valid_mask = (Z > 0.1) & (Z < 100.0) & torch.isfinite(Z)
        if mask is not None:
            mask_tensor = torch.from_numpy(mask).bool().to(self.device)
            valid_mask &= mask_tensor
        
        valid_points = points_3d[valid_mask]
        valid_colors = image_tensor[valid_mask]  # [N, 3]
        
        target_num = min(100000, len(valid_points))
        if len(valid_points) > target_num:
            indices = torch.randperm(len(valid_points))[:target_num]
            valid_points = valid_points[indices]
            valid_colors = valid_colors[indices]
        
        num_points = len(valid_points)
        
        # 构建球谐颜色: [N, sh_dim, 3]，只有 DC 分量有值
        colors_full = torch.zeros(num_points, self.sh_dim, 3, device=self.device)
        colors_full[:, 0, :] = valid_colors
        
        self.means = nn.Parameter(valid_points)
        self.quats = nn.Parameter(self._random_quats(num_points, device=self.device))
        self.scales = nn.Parameter(
            torch.ones(num_points, 3, device=self.device) * float(self.config.init_scale)
        )
        init_opacity = float(np.clip(self.config.init_opacity, 1e-6, 1.0 - 1e-6))
        self.opacities = nn.Parameter(
            torch.full(
                (num_points,),
                float(np.log(init_opacity / (1.0 - init_opacity))),
                device=self.device,
            )
        )
        self.colors = nn.Parameter(colors_full)
        
        self._setup_optimizer()
        self.initialized = True
        self.frame_count = 1
        
    
    def initialize_from_points(self, points: np.ndarray, colors: np.ndarray):
        
        num_points = len(points)
        points_t = torch.from_numpy(points).float().to(self.device)
        colors_t = torch.from_numpy(colors).float().to(self.device)  # [N, 3]
        
        # 扩展到球谐
        colors_full = torch.zeros(num_points, self.sh_dim, 3, device=self.device)
        colors_full[:, 0, :] = colors_t
        
        self.means = nn.Parameter(points_t)
        self.quats = nn.Parameter(self._random_quats(num_points, device=self.device))
        self.scales = nn.Parameter(
            torch.ones(num_points, 3, device=self.device) * float(self.config.init_scale)
        )
        init_opacity = float(np.clip(self.config.init_opacity, 1e-6, 1.0 - 1e-6))
        self.opacities = nn.Parameter(
            torch.full(
                (num_points,),
                float(np.log(init_opacity / (1.0 - init_opacity))),
                device=self.device,
            )
        )
        self.colors = nn.Parameter(colors_full)
        
        self._setup_optimizer()
        self.initialized = True
        self.frame_count = 1
    
    def _rasterize(self, viewmat: torch.Tensor, K: torch.Tensor):
        from gsplat import rasterization

        colors_reshaped = torch.sigmoid(self.colors)  # [N, sh_dim, 3]
        opacities = torch.sigmoid(self.opacities)

        H, W = self.camera.height, self.camera.width
        backgrounds = self.background[None, :]

        rendered, _, meta = rasterization(
            means=self.means,
            quats=self.quats,
            scales=self.scales.clamp(self.config.scale_clamp_min, self.config.scale_clamp_max),
            opacities=opacities,
            colors=colors_reshaped,
            viewmats=viewmat[None],
            Ks=K[None],
            width=W,
            height=H,
            sh_degree=self.config.sh_degree,
            backgrounds=backgrounds,
            near_plane=self.config.near_plane,
            far_plane=self.config.far_plane,
            radius_clip=self.config.radius_clip,
            render_mode='RGB',
            packed=False,
        )
        return rendered[0], meta

    @torch.no_grad()
    def save_frame_render(self, pose: np.ndarray, path: Path):
        """用本帧训练完成后的参数和训练视角渲染一次，保存为 PNG。"""
        viewmat = self._build_viewmat(pose)
        K = self.camera.get_intrinsics_matrix(self.device)
        rendered, _ = self._rasterize(viewmat, K)
        rgb = rendered.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
        if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Failed to save rendered frame to {path}")

    def on_new_frame(self, image: np.ndarray, pose: np.ndarray,
                     depth: Optional[np.ndarray] = None,
                     density_geometry_mask: Optional[np.ndarray] = None,
                     density_affine_mask: Optional[np.ndarray] = None,
                     density_reference_depth: Optional[np.ndarray] = None,
                     density_external_gaussians: Optional[int] = None,
                     gaussian_frame_ids: Optional[torch.Tensor] = None
                     ) -> float:
        if not self.initialized:
            if depth is not None:
                self.initialize_from_depth(image, depth)
            else:
                raise ValueError("A depth map is required for Gaussian initialization")

        image_gt = torch.from_numpy(image).float().to(self.device) / 255.0
        viewmat = self._build_viewmat(pose)
        K = self.camera.get_intrinsics_matrix(self.device)
        if self.strategy_config.enabled:
            # child split 验证会复用当前训练视角，不需要再次调用 rasterizer。
            self._density_viewmat = viewmat.detach()
            self._density_K = K.detach()

        rendered, meta = self._rasterize(viewmat, K)

        # gsplat 的屏幕空间均值必须在 backward 前 retain_grad；否则无法得到
        # 3DGS 密度控制所需的 image-plane 梯度。
        means2d = meta.get("means2d", None)
        if self.strategy_config.enabled and isinstance(means2d, torch.Tensor):
            means2d.retain_grad()

        loss = self._compute_loss(rendered, image_gt)
        # 对非 DC 球谐系数施加 L2 正则。
        if self.config.sh_degree > 0:
            high_freq = self.colors[:, 1:, :]  # [N, 15, 3]
            sh_reg = (high_freq ** 2).mean()
            loss = loss + 0.001 * sh_reg  # 高频惩罚
        loss.backward()

        self._configure_density_context(
            geometry_mask=density_geometry_mask,
            affine_mask=density_affine_mask,
            reference_depth=density_reference_depth,
            external_gaussians=density_external_gaussians,
            gaussian_frame_ids=gaussian_frame_ids,
        )
        self._accumulate_density_statistics(meta)

        # 先更新参数，再调整高斯数量并迁移 Adam 状态。
        self.optimizer.step()
        self.optimizer.zero_grad()
        self._update_learning_rate()

        if self._should_run_density_control():
            self.last_density_stats = self.density_control()
        
        self.step += 1
        self.frame_count += 1

        return loss.item()

    def _compute_loss(self, rendered, gt):
        """计算 L1、SSIM 和尺度正则化训练损失。"""
        l1_loss = torch.abs(rendered - gt).mean()
        
        # SSIM 损失
        ssim_loss = torch.tensor(0.0, device=rendered.device)
        if self.config.loss_ssim_weight > 0:
            try:
                from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
                ssim = SSIM(data_range=1.0).to(rendered.device)
                rendered_perm = rendered.permute(2, 0, 1).unsqueeze(0)
                gt_perm = gt.permute(2, 0, 1).unsqueeze(0)
                ssim_val = ssim(rendered_perm, gt_perm)
                ssim_loss = 1.0 - ssim_val
            except Exception as e:
                if not self._warned_ssim_loss:
                    print(f"  [GS] Could not compute the SSIM training loss: {e}")
                    self._warned_ssim_loss = True
        
        # 尺度正则化（防止高斯拉成细长条）
        scale_reg = torch.tensor(0.0, device=rendered.device)
        if len(self.scales) > 0:
            scales = self.scales.clamp(min=1e-4)
            max_s = scales.max(dim=-1)[0]
            min_s = scales.min(dim=-1)[0]
            ratio = max_s / (min_s + 1e-6)
            # 只惩罚比值 > 10 的，且用 soft 惩罚
            scale_reg = ((ratio - 10.0).clamp(min=0) ** 2).mean()
        
        # 组合
        loss = (self.config.loss_l1_weight * l1_loss +
                self.config.loss_ssim_weight * ssim_loss +
                0.001 * scale_reg)  # 尺度正则权重 0.001
        
        return loss

    def set_density_control_context(
        self,
        geometry_mask: Optional[np.ndarray],
        affine_mask: Optional[np.ndarray],
        reference_depth: Optional[np.ndarray],
        external_gaussians: int = 0,
        gaussian_frame_ids: Optional[torch.Tensor] = None,
    ):
        """设置当前训练帧的 mask、监督深度和全局数量上下文。

        ``external_gaussians`` 是当前 trainer 之外、冻结在 CPU 的高斯数量；它会
        用于全局统计，并在调用方显式设置 ``max_gaussians`` 时计入该可选上限。
        ``gaussian_frame_ids`` 会随 clone/split/prune 同步变换，主函数可用
        :meth:`get_density_frame_ids` 取回。
        """
        n = int(len(self.means))
        frame_ids = None
        if gaussian_frame_ids is not None:
            frame_ids = torch.as_tensor(
                gaussian_frame_ids, dtype=torch.long, device=self.device
            ).flatten()
            if len(frame_ids) != n:
                raise ValueError(
                    f"Expected {n} Gaussian frame IDs, got {len(frame_ids)}"
                )

        # 所有输入校验通过后再一次性提交上下文，避免异常留下半更新状态。
        H, W = int(self.camera.height), int(self.camera.width)
        region_control_enabled = bool(self.strategy_config.region_control_enabled)
        if region_control_enabled:
            geometry_raw = self._prepare_density_mask(geometry_mask, H, W)
            affine_raw = self._prepare_density_mask(affine_mask, H, W)

            if geometry_raw is None:
                geometry_raw = torch.zeros((H, W), dtype=torch.bool, device=self.device)
            if affine_raw is None:
                affine_raw = torch.zeros((H, W), dtype=torch.bool, device=self.device)
            affine_raw = affine_raw & ~geometry_raw

            has_priority = bool((geometry_raw | affine_raw).any().item())
            missing_policy = str(self.strategy_config.mask_missing_policy).strip().lower()
            if not has_priority and missing_policy == "whole_image":
                geometry_raw = torch.ones((H, W), dtype=torch.bool, device=self.device)
                has_priority = True
            elif not has_priority and missing_policy != "skip":
                raise ValueError(
                    "StrategyParams.mask_missing_policy must be 'skip' or 'whole_image'"
                )

            dilation = max(0, int(self.strategy_config.mask_dilation))
            geometry = self._dilate_density_mask(geometry_raw, dilation)
            affine = self._dilate_density_mask(affine_raw, dilation) & ~geometry
            reference_depth_tensor = self._prepare_density_depth(reference_depth, H, W)
        else:
            # 保留图像尺寸供 split 子点视锥校验使用，但完全不读取传入 mask/depth。
            geometry_raw = torch.zeros((H, W), dtype=torch.bool, device=self.device)
            affine_raw = torch.zeros((H, W), dtype=torch.bool, device=self.device)
            geometry = geometry_raw
            affine = affine_raw
            has_priority = False
            reference_depth_tensor = None

        self._density_geometry_mask = geometry
        self._density_affine_mask = affine
        # split child 始终用未膨胀的可靠来源区域复核，避免落入 affine_failed。
        self._density_priority_validation_mask = geometry_raw | affine_raw
        self._density_context_has_priority = has_priority
        self._density_reference_depth = reference_depth_tensor
        self._density_external_gaussians = max(0, int(external_gaussians))

        # merge 的触发依据是“当前视角真正进入 trainer 的高斯数”，不包含冻结在 CPU 的 external。
        # 每帧只在设置上下文时判定一次，随后和 clone/split/prune 一样按 densify_interval 执行。
        self._density_merge_initial_count = n
        merge_threshold = self.strategy_config.merge_trigger_gaussians
        self._density_merge_active = bool(
            self.strategy_config.merge_enabled
            and merge_threshold is not None
            and int(merge_threshold) > 0
            and n >= int(merge_threshold)
        )

        if frame_ids is not None:
            self._density_frame_ids = frame_ids.clone()
        elif self._density_frame_ids is not None and len(self._density_frame_ids) != n:
            self._density_frame_ids = None

        self._ensure_density_statistics(n, reset=True)

    def _configure_density_context(
        self,
        geometry_mask=None,
        affine_mask=None,
        reference_depth=None,
        external_gaussians=None,
        gaussian_frame_ids=None,
    ):
        """兼容直接从 :meth:`on_new_frame` 传入上下文；主流程通常只设置一次。"""
        supplied = any(
            value is not None
            for value in (
                geometry_mask,
                affine_mask,
                reference_depth,
                external_gaussians,
                gaussian_frame_ids,
            )
        )
        if not supplied:
            return
        self.set_density_control_context(
            geometry_mask=geometry_mask,
            affine_mask=affine_mask,
            reference_depth=reference_depth,
            external_gaussians=(
                self._density_external_gaussians
                if external_gaussians is None else external_gaussians
            ),
            gaussian_frame_ids=gaussian_frame_ids,
        )

    def get_density_frame_ids(self) -> Optional[torch.Tensor]:
        """返回与当前训练高斯严格对齐的 CPU frame-id。"""
        if self._density_frame_ids is None:
            return None
        return self._density_frame_ids.detach().long().cpu()

    def get_density_summary(self) -> dict:
        """返回当前 trainer 累计的密度控制增删统计。"""
        return dict(self._density_totals)

    def _prepare_density_mask(self, mask, height: int, width: int):
        if mask is None:
            return None
        tensor = torch.as_tensor(mask, device=self.device)
        tensor = tensor.squeeze()
        if tensor.ndim != 2:
            raise ValueError(f"Density mask must be 2D, got {tuple(tensor.shape)}")
        tensor = tensor.to(dtype=torch.float32)[None, None]
        if tensor.shape[-2:] != (height, width):
            tensor = F.interpolate(tensor, size=(height, width), mode="nearest")
        tensor = tensor[0, 0] > 0.5

        return tensor

    @staticmethod
    def _dilate_density_mask(mask: torch.Tensor, dilation: int):
        if dilation <= 0:
            return mask
        kernel = 2 * int(dilation) + 1
        return F.max_pool2d(
            mask.float()[None, None], kernel_size=kernel,
            stride=1, padding=int(dilation),
        )[0, 0] > 0.5

    def _prepare_density_depth(self, depth, height: int, width: int):
        if depth is None:
            return None
        tensor = torch.as_tensor(depth, dtype=torch.float32, device=self.device).squeeze()
        if tensor.ndim != 2:
            raise ValueError(f"Reference depth must be 2D, got {tuple(tensor.shape)}")
        tensor = tensor[None, None]
        if tensor.shape[-2:] != (height, width):
            tensor = F.interpolate(tensor, size=(height, width), mode="nearest")
        return tensor[0, 0]

    def _ensure_density_statistics(self, n: int, reset: bool = False):
        names = (
            "_density_grad_sum",
            "_density_visible_count",
            "_density_geometry_hits",
            "_density_affine_hits",
            "_density_priority_center_hits",
        )
        for name in names:
            value = getattr(self, name, None)
            if reset or value is None or len(value) != n:
                setattr(self, name, torch.zeros(n, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def _accumulate_density_statistics(self, meta: dict):
        """累计屏幕梯度/可见次数；启用区域控制时再累计 mask 命中次数。"""
        if not self.strategy_config.enabled or len(self.means) == 0:
            return

        means2d = meta.get("means2d", None)
        grad = getattr(means2d, "grad", None)
        radii = meta.get("radii", None)
        depths = meta.get("depths", None)
        if not isinstance(means2d, torch.Tensor) or grad is None or radii is None:
            if not self._density_warned_missing_means2d:
                print("  [GS] No means2d gradients available. Skipping density statistics for this iteration.")
                self._density_warned_missing_means2d = True
            return

        n = int(len(self.means))
        self._ensure_density_statistics(n)
        width = float(meta.get("width", self.camera.width))
        height = float(meta.get("height", self.camera.height))
        n_cameras = max(1, int(meta.get("n_cameras", 1)))

        grad = grad.detach().clone()
        grad[..., 0] *= width * 0.5 * n_cameras
        grad[..., 1] *= height * 0.5 * n_cameras

        if grad.ndim == 2:
            gaussian_ids = meta.get("gaussian_ids", None)
            if gaussian_ids is None:
                gaussian_ids = torch.arange(len(grad), device=self.device)
            self._accumulate_density_samples(
                gaussian_ids.long(), grad, means2d.detach(), radii, depths
            )
            return

        # 当前主流程 packed=False、单相机；这里仍兼容多个相机维度。
        grad = grad.reshape(-1, grad.shape[-2], 2)
        xy = means2d.detach().reshape(-1, means2d.shape[-2], 2)
        if isinstance(radii, torch.Tensor):
            if radii.ndim >= 3:
                visible = (radii > 0).all(dim=-1)
            else:
                visible = radii > 0
            visible = visible.reshape(-1, visible.shape[-1])
        else:
            visible = torch.ones(grad.shape[:2], dtype=torch.bool, device=self.device)
        if isinstance(depths, torch.Tensor):
            depth_values = depths.reshape(-1, depths.shape[-1])
        else:
            depth_values = None

        ids = torch.arange(n, device=self.device, dtype=torch.long)
        for camera_idx in range(grad.shape[0]):
            depth_one = None if depth_values is None else depth_values[camera_idx]
            self._accumulate_density_samples(
                ids, grad[camera_idx], xy[camera_idx], visible[camera_idx], depth_one
            )

    @torch.no_grad()
    def _accumulate_density_samples(self, gaussian_ids, grads, xy, radii_or_visible, depths):
        n = int(len(self.means))
        gaussian_ids = gaussian_ids.flatten()
        grads = grads.reshape(-1, 2)
        xy = xy.reshape(-1, 2)
        if isinstance(radii_or_visible, torch.Tensor):
            visibility = radii_or_visible
            if visibility.ndim > 1:
                visibility = (visibility > 0).all(dim=-1)
            elif visibility.dtype != torch.bool:
                visibility = visibility > 0
            visibility = visibility.flatten()
        else:
            visibility = torch.ones(len(gaussian_ids), dtype=torch.bool, device=self.device)

        valid = (
            visibility
            & (gaussian_ids >= 0)
            & (gaussian_ids < n)
            & torch.isfinite(grads).all(dim=-1)
            & torch.isfinite(xy).all(dim=-1)
        )
        if not bool(valid.any().item()):
            return

        ids = gaussian_ids[valid]
        grad_norm = grads[valid].norm(dim=-1)
        self._density_grad_sum.index_add_(0, ids, grad_norm)
        self._density_visible_count.index_add_(0, ids, torch.ones_like(grad_norm))

        if (
            not self.strategy_config.region_control_enabled
            or not self._density_context_has_priority
        ):
            return
        x = torch.round(xy[valid, 0]).long()
        y = torch.round(xy[valid, 1]).long()
        H, W = self._density_geometry_mask.shape
        on_image = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if not bool(on_image.any().item()):
            return

        ids = ids[on_image]
        x = x[on_image]
        y = y[on_image]
        geometry_hit = self._density_geometry_mask[y, x]
        affine_hit = self._density_affine_mask[y, x] & ~geometry_hit
        center_hit = geometry_hit | affine_hit
        if bool(center_hit.any().item()):
            self._density_priority_center_hits.index_add_(
                0, ids, center_hit.to(torch.float32)
            )

        depth_ok = torch.ones_like(center_hit)
        if self.strategy_config.require_depth_consistency:
            if self._density_reference_depth is None or depths is None:
                depth_ok = torch.zeros_like(center_hit)
            else:
                projected_depth = depths.reshape(-1)[valid][on_image]
                reference_depth = self._density_reference_depth[y, x]
                tolerance = torch.maximum(
                    torch.full_like(reference_depth, float(self.strategy_config.depth_abs_tolerance)),
                    reference_depth.abs() * float(self.strategy_config.depth_rel_tolerance),
                )
                depth_ok = (
                    torch.isfinite(projected_depth)
                    & torch.isfinite(reference_depth)
                    & (projected_depth > 0)
                    & (reference_depth > 0)
                    & ((projected_depth - reference_depth).abs() <= tolerance)
                )

        geometry_hit &= depth_ok
        affine_hit &= depth_ok
        if bool(geometry_hit.any().item()):
            self._density_geometry_hits.index_add_(
                0, ids, geometry_hit.to(torch.float32)
            )
        if bool(affine_hit.any().item()):
            self._density_affine_hits.index_add_(
                0, ids, affine_hit.to(torch.float32)
            )

    def _should_run_density_control(self) -> bool:
        cfg = self.strategy_config
        if not cfg.enabled or int(cfg.densify_interval) <= 0:
            return False
        completed_iter = int(self.step) + 1
        if completed_iter < max(1, int(cfg.densify_start_iter)):
            return False
        if int(cfg.densify_stop_iter) > 0 and completed_iter > int(cfg.densify_stop_iter):
            return False
        return completed_iter % int(cfg.densify_interval) == 0

    @staticmethod
    def _select_top_candidates(candidate_mask, scores, budget):
        budget = max(0, int(budget))
        indices = torch.nonzero(candidate_mask, as_tuple=False).flatten()
        if budget <= 0 or len(indices) == 0:
            return indices[:0]
        if len(indices) <= budget:
            return indices
        order = torch.topk(scores[indices], k=budget, largest=True).indices
        return indices[order]

    @torch.no_grad()
    def density_control(self) -> dict:
        """执行一次 prune/clone/split/merge，并返回结构化统计。

        区域控制开启时，增长候选优先来自 geometry/affine mask；关闭时，
        所有满足基础梯度阈值的可见高斯统一参与竞争。opacity prune 始终不受区域限制。
        merge 只在本帧初始训练高斯达到阈值时启用，并且不会占用已经决定的
        prune/clone/split 父高斯；因此原有 densify 决策保持不变。
        """
        cfg = self.strategy_config
        region_control_enabled = bool(cfg.region_control_enabled)
        n_before = int(len(self.means))
        external = max(0, int(self._density_external_gaussians))
        stats = {
            'triggered': True,
            'completed_iter': int(self.step) + 1,
            'before': n_before,
            'external': external,
            'pruned': 0,
            'cloned': 0,
            'split': 0,
            'merged': 0,
            'merge_active': bool(self._density_merge_active),
            'merge_initial_count': int(self._density_merge_initial_count),
            'merge_pair_candidates': 0,
            'mode': 'regional' if region_control_enabled else 'global',
            'global_candidates': 0,
            'global_selected': 0,
            'priority_candidates': 0,
            'outside_candidates': 0,
            'priority_selected': 0,
            'outside_selected': 0,
            'split_rejected': 0,
            'after': n_before,
            'global_after': external + n_before,
        }
        if n_before == 0:
            self.last_density_stats = stats
            return stats

        self._ensure_density_statistics(n_before)
        device = self.means.device
        indices = torch.arange(n_before, device=device)

        # 低 opacity 剪枝不受当前视图 mask 限制，但限制单次比例并至少保留一个训练点。
        actual_opacity = torch.sigmoid(self.opacities.detach().flatten())
        prune_candidates = actual_opacity < float(cfg.prune_opa)
        min_keep_current = max(1, int(cfg.min_gaussians) - external)
        max_prune = min(
            max(0, n_before - min_keep_current),
            max(0, int(np.floor(n_before * float(cfg.max_prune_ratio)))),
        )
        prune_indices = self._select_top_candidates(
            prune_candidates, -actual_opacity, max_prune
        )
        prune_mask = torch.zeros(n_before, dtype=torch.bool, device=device)
        prune_mask[prune_indices] = True
        n_prune = int(len(prune_indices))

        visible_count = self._density_visible_count.clamp_min(1.0)
        avg_grad = self._density_grad_sum / visible_count
        enough_observations = self._density_visible_count >= float(cfg.min_visibility_count)
        if region_control_enabled:
            hit_ratio_denom = self._density_visible_count.clamp_min(1.0)
            geometry_inside = (
                self._density_geometry_hits / hit_ratio_denom
                >= float(cfg.min_priority_hit_ratio)
            )
            affine_inside = (
                self._density_affine_hits / hit_ratio_denom
                >= float(cfg.min_priority_hit_ratio)
            ) & ~geometry_inside
            spatial_inside = (
                self._density_priority_center_hits / hit_ratio_denom
                >= float(cfg.min_priority_hit_ratio)
            )

            geometry_candidates = (
                enough_observations
                & geometry_inside
                & (avg_grad > float(cfg.grow_grad2d) * float(cfg.geometry_grad_scale))
            )
            affine_candidates = (
                enough_observations
                & affine_inside
                & (avg_grad > float(cfg.grow_grad2d) * float(cfg.affine_grad_scale))
            )
            priority_candidates = (geometry_candidates | affine_candidates) & ~prune_mask

            # 投影到 mask 内但深度不一致的高斯既不算 priority，也不能混入 outside。
            outside_candidates = (
                enough_observations
                & ~spatial_inside
                & (avg_grad > float(cfg.grow_grad2d) * float(cfg.outside_grad_scale))
                & ~prune_mask
            )
            if not self._density_context_has_priority:
                priority_candidates.zero_()
                outside_candidates.zero_()

            # score 使用“相对各区域阈值的超额量”，让 geometry/affine 可公平竞争。
            threshold = torch.full_like(
                avg_grad, float(cfg.grow_grad2d) * float(cfg.outside_grad_scale)
            )
            threshold[affine_inside] = float(cfg.grow_grad2d) * float(cfg.affine_grad_scale)
            threshold[geometry_inside] = float(cfg.grow_grad2d) * float(cfg.geometry_grad_scale)
        else:
            # 无区域模式只使用原始 grow 阈值，不读取 mask 命中、区域倍率或 outside 配额。
            priority_candidates = (
                enough_observations
                & (avg_grad > float(cfg.grow_grad2d))
                & ~prune_mask
            )
            outside_candidates = torch.zeros_like(priority_candidates)
            threshold = torch.full_like(avg_grad, float(cfg.grow_grad2d))

        n_after_prune = n_before - n_prune
        ratio_budget = max(0, int(np.floor(n_after_prune * float(cfg.max_grow_ratio))))
        if float(cfg.max_grow_ratio) > 0 and n_after_prune > 0:
            ratio_budget = max(1, ratio_budget)
        event_budget = min(
            max(0, int(cfg.max_grow_per_event)),
            ratio_budget,
        )
        if cfg.max_gaussians is not None:
            global_available = max(
                0, int(cfg.max_gaussians) - external - n_after_prune
            )
            event_budget = min(event_budget, global_available)

        scores = avg_grad / threshold.clamp_min(torch.finfo(avg_grad.dtype).eps)

        priority_indices = self._select_top_candidates(
            priority_candidates, scores, event_budget
        )
        effective_scale = self.scales.detach().clamp_min(
            float(self.config.scale_clamp_min)
        ).max(dim=-1).values
        priority_clone_indices = priority_indices[
            effective_scale[priority_indices] <= float(cfg.grow_scale3d)
        ]
        priority_split_requested = priority_indices[
            effective_scale[priority_indices] > float(cfg.grow_scale3d)
        ]
        priority_parent_mask = torch.zeros(n_before, dtype=torch.bool, device=device)
        if region_control_enabled:
            priority_parent_mask[priority_indices] = True
        priority_split_indices, priority_split_noise = self._sample_validated_split_noise(
            priority_split_requested, priority_parent_mask
        )
        priority_grow_count = int(
            len(priority_clone_indices) + len(priority_split_indices)
        )
        rejected_priority_splits = int(
            len(priority_split_requested) - len(priority_split_indices)
        )

        # outside 配额按“验证后实际成功的 priority grow”计算，确保拒绝 split 后
        # 仍严格满足 outside_grow_ratio，不会退化为主要在可靠 mask 外增长。
        remaining_budget = max(0, event_budget - priority_grow_count)
        if not region_control_enabled or priority_grow_count <= 0:
            outside_budget = 0
        else:
            outside_ratio = float(np.clip(cfg.outside_grow_ratio, 0.0, 1.0))
            if outside_ratio >= 1.0:
                outside_budget = remaining_budget
            elif outside_ratio > 0:
                outside_budget = int(
                    np.floor(priority_grow_count * outside_ratio / (1.0 - outside_ratio))
                )
                outside_budget = min(remaining_budget, outside_budget)
            else:
                outside_budget = 0
        outside_indices = self._select_top_candidates(
            outside_candidates, scores, outside_budget
        )
        outside_clone_indices = outside_indices[
            effective_scale[outside_indices] <= float(cfg.grow_scale3d)
        ]
        outside_split_requested = outside_indices[
            effective_scale[outside_indices] > float(cfg.grow_scale3d)
        ]
        outside_split_indices, outside_split_noise = self._sample_validated_split_noise(
            outside_split_requested, priority_parent_mask
        )
        rejected_outside_splits = int(
            len(outside_split_requested) - len(outside_split_indices)
        )
        clone_indices = torch.cat(
            [priority_clone_indices, outside_clone_indices], dim=0
        )
        split_indices = torch.cat(
            [priority_split_indices, outside_split_indices], dim=0
        )
        split_noise = torch.cat(
            [priority_split_noise, outside_split_noise], dim=0
        )
        rejected_splits = rejected_priority_splits + rejected_outside_splits
        actual_priority_selected = int(
            len(priority_clone_indices) + len(priority_split_indices)
        )
        actual_outside_selected = int(
            len(outside_clone_indices) + len(outside_split_indices)
        )

        # merge 与本轮 prune/clone/split 同事件执行，但不与它们争用父高斯。
        # prune_candidates（即使受 max_prune_ratio 限制暂未真正 prune）也不参与 merge，
        # 避免把本应清理的低透明度点融合进健康高斯。
        merge_pairs = torch.empty((0, 2), dtype=torch.long, device=device)
        merge_pair_candidates = 0
        if self._density_merge_active and bool(cfg.merge_enabled):
            reserved_for_density = prune_candidates | prune_mask
            if len(clone_indices) > 0:
                reserved_for_density[clone_indices] = True
            if len(split_indices) > 0:
                reserved_for_density[split_indices] = True

            merge_eligible = ~reserved_for_density
            min_merge_vis = max(0, int(cfg.merge_min_visibility_count))
            if min_merge_vis > 0:
                merge_eligible &= self._density_visible_count >= float(min_merge_vis)

            merge_ratio_budget = max(0, int(np.floor(n_after_prune * float(cfg.merge_max_ratio))))
            if float(cfg.merge_max_ratio) > 0 and n_after_prune > 1:
                merge_ratio_budget = max(1, merge_ratio_budget)
            # merge 每个 pair 净减少 1 个；把 clone/split 的净增长计入后，仍尊重 min_gaussians。
            n_before_merge = (
                n_after_prune + int(len(clone_indices)) + int(len(split_indices))
            )
            merge_min_keep_budget = max(0, n_before_merge - min_keep_current)
            merge_budget = min(
                max(0, int(cfg.merge_max_per_event)),
                merge_ratio_budget,
                max(0, int(merge_eligible.sum().item()) // 2),
                merge_min_keep_budget,
            )
            if merge_budget > 0:
                merge_pairs, merge_pair_candidates = self._find_high_similarity_merge_pairs(
                    merge_eligible, merge_budget
                )

        stats['pruned'] = n_prune
        stats['cloned'] = int(len(clone_indices))
        stats['split'] = int(len(split_indices))
        stats['merged'] = int(len(merge_pairs))
        stats['merge_pair_candidates'] = int(merge_pair_candidates)
        stats['split_rejected'] = rejected_splits
        if region_control_enabled:
            stats['priority_candidates'] = int(priority_candidates.sum().item())
            stats['outside_candidates'] = int(outside_candidates.sum().item())
            stats['priority_selected'] = actual_priority_selected
            stats['outside_selected'] = actual_outside_selected
        else:
            stats['global_candidates'] = int(priority_candidates.sum().item())
            stats['global_selected'] = actual_priority_selected

        split_mask = torch.zeros(n_before, dtype=torch.bool, device=device)
        split_mask[split_indices] = True
        merge_mask = torch.zeros(n_before, dtype=torch.bool, device=device)
        if len(merge_pairs) > 0:
            merge_mask[merge_pairs.reshape(-1)] = True
        keep_indices = indices[~prune_mask & ~split_mask & ~merge_mask]
        self._apply_density_transform(
            keep_indices=keep_indices,
            clone_indices=clone_indices,
            split_indices=split_indices,
            split_noise=split_noise,
            merge_pairs=merge_pairs,
        )
        self._ensure_density_statistics(len(self.means), reset=True)

        stats['after'] = int(len(self.means))
        stats['global_after'] = external + int(len(self.means))
        self._density_totals['events'] += 1
        self._density_totals['pruned'] += stats['pruned']
        self._density_totals['cloned'] += stats['cloned']
        self._density_totals['split'] += stats['split']
        self._density_totals['merged'] += stats['merged']
        self.last_density_stats = stats

        if cfg.verbose:
            global_limit = (
                "unlimited"
                if cfg.max_gaussians is None else str(int(cfg.max_gaussians))
            )
            grow_message = (
                f"grow priority/outside={actual_priority_selected}/{actual_outside_selected}"
                if region_control_enabled
                else f"grow global={actual_priority_selected}"
            )
            print(
                f"  [GS Density] iter={stats['completed_iter']} | "
                f"prune={n_prune}, clone={len(clone_indices)}, split={len(split_indices)}, "
                f"merge={len(merge_pairs)} | "
                f"split_rejected={rejected_splits}, merge_pair_candidates={merge_pair_candidates} | "
                f"{grow_message} | "
                f"train {n_before}->{len(self.means)}, "
                f"global={stats['global_after']}/{global_limit}"
            )
        return stats

    @torch.no_grad()
    def _find_high_similarity_merge_pairs(
        self, candidate_mask: torch.Tensor, budget: int
    ):
        """从候选高斯中用低内存 voxel 配对 + 严格属性复核寻找可合并对。

        这里刻意不做 O(N^2) KNN。先按空间 voxel 哈希，每个 voxel 内把相邻元素
        两两配成互不重叠的候选对，再分块检查位置/尺度/旋转/SH/opacity。
        哈希碰撞只会产生一个随后被距离检查拒绝的候选，不会导致错误合并。
        """
        cfg = self.strategy_config
        budget = max(0, int(budget))
        indices = torch.nonzero(candidate_mask, as_tuple=False).flatten()
        if budget <= 0 or len(indices) < 2:
            return indices.new_empty((0, 2)), 0

        voxel_size = float(cfg.merge_voxel_size)
        if not np.isfinite(voxel_size) or voxel_size <= 0:
            raise ValueError("merge_voxel_size must be positive")

        means = self.means.detach()[indices]
        # 用 round 让 voxel 以网格中心为基准，减少常见整数坐标恰落在边界导致的漏配。
        voxel = torch.round(means / voxel_size).to(torch.int64)
        # 三个大质数混合坐标。即使 int64 溢出/哈希碰撞，后续精确距离判断仍保证安全。
        keys = (
            voxel[:, 0] * 73856093
            ^ voxel[:, 1] * 19349663
            ^ voxel[:, 2] * 83492791
        )
        order = torch.argsort(keys)
        sorted_keys = keys[order]
        sorted_indices = indices[order]
        n_sorted = int(len(sorted_indices))
        if n_sorted < 2:
            return indices.new_empty((0, 2)), 0

        positions = torch.arange(n_sorted, device=self.device, dtype=torch.long)
        group_start = torch.ones(n_sorted, dtype=torch.bool, device=self.device)
        group_start[1:] = sorted_keys[1:] != sorted_keys[:-1]
        start_positions = torch.where(group_start, positions, torch.zeros_like(positions))
        start_positions = torch.cummax(start_positions, dim=0).values
        rank_in_group = positions - start_positions
        same_next = torch.zeros(n_sorted, dtype=torch.bool, device=self.device)
        same_next[:-1] = sorted_keys[:-1] == sorted_keys[1:]
        left_positions = positions[(rank_in_group % 2 == 0) & same_next]
        if len(left_positions) == 0:
            return indices.new_empty((0, 2)), 0

        pair_candidates = torch.stack([
            sorted_indices[left_positions],
            sorted_indices[left_positions + 1],
        ], dim=1)
        raw_candidate_count = int(len(pair_candidates))

        chunk_size = max(1, int(cfg.merge_compare_chunk_size))
        valid_pairs_chunks = []
        valid_scores_chunks = []
        eps = 1e-8
        distance_scale = max(0.0, float(cfg.merge_distance_scale))
        scale_tol = max(0.0, float(cfg.merge_scale_rel_tolerance))
        quat_min = float(np.clip(cfg.merge_quat_cosine_min, 0.0, 1.0))
        color_max = max(0.0, float(cfg.merge_dc_color_l2_max))
        sh_max = max(0.0, float(cfg.merge_sh_mae_max))
        opacity_max = max(0.0, float(cfg.merge_opacity_diff_max))

        for start in range(0, raw_candidate_count, chunk_size):
            pairs = pair_candidates[start:start + chunk_size]
            a, b = pairs[:, 0], pairs[:, 1]

            means_a = self.means.detach()[a]
            means_b = self.means.detach()[b]
            scales_a = self.scales.detach()[a].clamp(
                min=float(self.config.scale_clamp_min),
                max=float(self.config.scale_clamp_max),
            )
            scales_b = self.scales.detach()[b].clamp(
                min=float(self.config.scale_clamp_min),
                max=float(self.config.scale_clamp_max),
            )

            distance = torch.linalg.vector_norm(means_a - means_b, dim=-1)
            # 用两点较小的平均尺度作为位置容差基准，避免大 splat 吞并相邻不同表面。
            scale_reference = torch.minimum(scales_a.mean(dim=-1), scales_b.mean(dim=-1))
            distance_limit = (scale_reference * distance_scale).clamp_min(eps)
            distance_ok = distance <= distance_limit

            scale_rel = torch.max(
                torch.abs(scales_a - scales_b)
                / torch.minimum(scales_a, scales_b).clamp_min(eps),
                dim=-1,
            ).values
            scale_ok = scale_rel <= scale_tol

            qa = F.normalize(self.quats.detach()[a], dim=-1)
            qb = F.normalize(self.quats.detach()[b], dim=-1)
            quat_cos = torch.abs(torch.sum(qa * qb, dim=-1))
            quat_ok = quat_cos >= quat_min

            alpha_a = torch.sigmoid(self.opacities.detach()[a])
            alpha_b = torch.sigmoid(self.opacities.detach()[b])
            opacity_diff = torch.abs(alpha_a - alpha_b)
            opacity_ok = opacity_diff <= opacity_max

            dc_a = torch.sigmoid(self.colors.detach()[a, 0, :])
            dc_b = torch.sigmoid(self.colors.detach()[b, 0, :])
            dc_l2 = torch.linalg.vector_norm(dc_a - dc_b, dim=-1)
            color_ok = dc_l2 <= color_max

            if self.colors.shape[1] > 1 and sh_max > 0:
                sh_a = torch.sigmoid(self.colors.detach()[a])
                sh_b = torch.sigmoid(self.colors.detach()[b])
                sh_mae = torch.mean(torch.abs(sh_a - sh_b), dim=(1, 2))
                sh_ok = sh_mae <= sh_max
            else:
                sh_mae = torch.zeros_like(distance)
                sh_ok = torch.ones_like(distance_ok)

            valid = distance_ok & scale_ok & quat_ok & opacity_ok & color_ok & sh_ok
            if not bool(valid.any().item()):
                continue

            vpairs = pairs[valid]
            # 分数越小越相似。只用于预算不足时优先保留最相似的 pair。
            score = (
                distance[valid] / distance_limit[valid]
                + scale_rel[valid] / max(scale_tol, eps)
                + (1.0 - quat_cos[valid]) / max(1.0 - quat_min, eps)
                + dc_l2[valid] / max(color_max, eps)
                + opacity_diff[valid] / max(opacity_max, eps)
            )
            if sh_max > 0:
                score = score + sh_mae[valid] / max(sh_max, eps)
            valid_pairs_chunks.append(vpairs)
            valid_scores_chunks.append(score)

        if not valid_pairs_chunks:
            return indices.new_empty((0, 2)), raw_candidate_count

        valid_pairs = torch.cat(valid_pairs_chunks, dim=0)
        valid_scores = torch.cat(valid_scores_chunks, dim=0)
        if len(valid_pairs) > budget:
            best = torch.topk(valid_scores, k=budget, largest=False).indices
            valid_pairs = valid_pairs[best]
        return valid_pairs, raw_candidate_count

    @staticmethod
    def _quaternion_to_rotation_matrix(quats: torch.Tensor) -> torch.Tensor:
        """把 gsplat 使用的 wxyz 四元数转为旋转矩阵。"""
        q = F.normalize(quats, dim=-1)
        w, x, y, z = q.unbind(dim=-1)
        return torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).reshape(-1, 3, 3)

    @torch.no_grad()
    def _sample_validated_split_noise(
        self,
        split_indices: torch.Tensor,
        priority_parent_mask: torch.Tensor,
    ):
        """为 split 生成扰动，并验证两个 child 仍位于可信视图区域。

        priority parent 的两个 child 都必须落在原始 geometry|affine mask 内，且
        与 supervision 深度一致；少量 outside 配额只要求仍在当前视锥内。
        区域控制关闭时所有 parent 都按后一种规则处理，不读取 mask/depth。
        验证失败会重采样，最终仍失败的 parent 会取消 split 并保留原点。
        """
        if len(split_indices) == 0:
            return split_indices, self.means.detach().new_empty((0, 3))

        cfg = self.strategy_config
        parent_scales = self.scales.detach()[split_indices].clamp(
            min=float(self.config.scale_clamp_min),
            max=float(self.config.scale_clamp_max),
        )
        rotations = self._quaternion_to_rotation_matrix(
            self.quats.detach()[split_indices]
        )
        parent_means = self.means.detach()[split_indices]
        is_priority = priority_parent_mask[split_indices]
        attempts = max(1, int(cfg.split_validation_attempts))

        def sample_noise():
            local = (
                torch.randn_like(parent_scales)
                * parent_scales
                * float(cfg.split_position_std)
            )
            return torch.einsum("nij,nj->ni", rotations, local)

        if not cfg.validate_split_children:
            return split_indices, sample_noise()
        requires_priority_mask = bool(is_priority.any().item())
        if (
            self._density_viewmat is None
            or self._density_K is None
            or (
                requires_priority_mask
                and self._density_priority_validation_mask is None
            )
        ):
            # 验证已启用时宁可不增长，也不能因为上下文缺失而静默放行。
            return split_indices[:0], self.means.detach().new_empty((0, 3))

        accepted = torch.zeros(len(split_indices), dtype=torch.bool, device=self.device)
        accepted_noise = torch.zeros_like(parent_means)
        pending = torch.arange(len(split_indices), device=self.device)
        priority_mask = self._density_priority_validation_mask
        if priority_mask is None:
            H, W = int(self.camera.height), int(self.camera.width)
        else:
            H, W = priority_mask.shape
        R = self._density_viewmat[:3, :3]
        t = self._density_viewmat[:3, 3]
        K = self._density_K

        def validate_children(parents, noise, priority_flags):
            children = torch.stack([parents + noise, parents - noise], dim=1)
            cam = children.reshape(-1, 3) @ R.T + t
            z = cam[:, 2]
            safe_z = z.clamp_min(torch.finfo(z.dtype).eps)
            u = K[0, 0] * cam[:, 0] / safe_z + K[0, 2]
            v = K[1, 1] * cam[:, 1] / safe_z + K[1, 2]
            finite_uv = torch.isfinite(u) & torch.isfinite(v)
            safe_u = torch.where(finite_uv, u, torch.zeros_like(u))
            safe_v = torch.where(finite_uv, v, torch.zeros_like(v))
            x = torch.round(safe_u).long()
            y = torch.round(safe_v).long()
            valid = (
                torch.isfinite(cam).all(dim=-1)
                & finite_uv
                & (z > float(self.config.near_plane))
                & (z < float(self.config.far_plane))
                & (x >= 0) & (x < W) & (y >= 0) & (y < H)
            )
            priority_children = priority_flags.repeat_interleave(2)
            check_ids = torch.nonzero(
                valid & priority_children, as_tuple=False
            ).flatten()
            if len(check_ids) > 0:
                valid[check_ids] &= priority_mask[y[check_ids], x[check_ids]]
                if cfg.require_depth_consistency:
                    ref = self._density_reference_depth
                    if ref is None:
                        valid[check_ids] = False
                    else:
                        reference = ref[y[check_ids], x[check_ids]]
                        tolerance = torch.maximum(
                            torch.full_like(reference, float(cfg.depth_abs_tolerance)),
                            reference.abs() * float(cfg.depth_rel_tolerance),
                        )
                        valid[check_ids] &= (
                            torch.isfinite(reference)
                            & (reference > 0)
                            & ((z[check_ids] - reference).abs() <= tolerance)
                        )
            return valid.reshape(-1, 2).all(dim=1)

        for _ in range(attempts):
            if len(pending) == 0:
                break
            noise = sample_noise()[pending]
            pair_valid = validate_children(
                parent_means[pending], noise, is_priority[pending]
            )
            newly_valid = pending[pair_valid]
            accepted[newly_valid] = True
            accepted_noise[newly_valid] = noise[pair_valid]
            pending = pending[~pair_valid]

        # 随机重采样仍失败时，沿同一已采样方向逐步收缩扰动。parent 本身已由
        # 累计 mask/depth 命中筛选，收缩能显著减少可靠区域边界附近的误拒绝。
        shrink = float(np.clip(cfg.split_shrink_factor, 0.0, 1.0))
        if len(pending) > 0 and 0.0 < shrink < 1.0:
            noise = sample_noise()[pending]
            for _ in range(attempts):
                noise = noise * shrink
                pair_valid = validate_children(
                    parent_means[pending], noise, is_priority[pending]
                )
                newly_valid = pending[pair_valid]
                accepted[newly_valid] = True
                accepted_noise[newly_valid] = noise[pair_valid]
                pending = pending[~pair_valid]
                noise = noise[~pair_valid]
                if len(pending) == 0:
                    break

        return split_indices[accepted], accepted_noise[accepted]

    @torch.no_grad()
    def _apply_density_transform(
        self, keep_indices, clone_indices, split_indices, split_noise=None,
        merge_pairs=None,
    ):
        """一次性更新所有参数、Adam 状态和 frame-id，避免中途失去梯度/动量。

        merge_pairs 中的两个父高斯都会从原数组移除，并在末尾追加一个融合高斯。
        merge 新行的 Adam 动量清零；对于高度相似点，这比混合两套历史动量更稳定。
        """
        n_old = int(len(self.means))
        if merge_pairs is None:
            merge_pairs = torch.empty((0, 2), dtype=torch.long, device=self.device)
        else:
            merge_pairs = torch.as_tensor(
                merge_pairs, dtype=torch.long, device=self.device
            ).reshape(-1, 2)
        if (
            len(keep_indices) == n_old
            and len(clone_indices) == 0
            and len(split_indices) == 0
            and len(merge_pairs) == 0
        ):
            return

        if len(split_indices) > 0:
            if split_noise is None:
                parent_scales = self.scales.detach()[split_indices].clamp(
                    min=float(self.config.scale_clamp_min),
                    max=float(self.config.scale_clamp_max),
                )
                local_noise = (
                    torch.randn_like(parent_scales)
                    * parent_scales
                    * float(self.strategy_config.split_position_std)
                )
                rotation = self._quaternion_to_rotation_matrix(
                    self.quats.detach()[split_indices]
                )
                split_noise = torch.einsum("nij,nj->ni", rotation, local_noise)
            elif tuple(split_noise.shape) != (len(split_indices), 3):
                raise ValueError("split_noise does not match split_indices")

        adjusted_opacities = self.opacities.detach()
        if self.strategy_config.preserve_grow_opacity and (
            len(clone_indices) > 0 or len(split_indices) > 0
        ):
            adjusted_opacities = adjusted_opacities.clone()
            grow_parent_indices = torch.unique(
                torch.cat([clone_indices, split_indices], dim=0)
            )
            parent_alpha = torch.sigmoid(adjusted_opacities[grow_parent_indices])
            child_alpha = 1.0 - torch.sqrt((1.0 - parent_alpha).clamp_min(1e-8))
            adjusted_opacities[grow_parent_indices] = torch.logit(
                child_alpha.clamp(1e-6, 1.0 - 1e-6)
            )

        merge_weights = None
        if len(merge_pairs) > 0:
            merge_alpha = torch.sigmoid(self.opacities.detach()[merge_pairs])
            merge_weights = merge_alpha / merge_alpha.sum(dim=1, keepdim=True).clamp_min(1e-8)

        def merged_parameter_value(name, value):
            if len(merge_pairs) == 0:
                return None
            left = value[merge_pairs[:, 0]]
            right = value[merge_pairs[:, 1]]
            w_left = merge_weights[:, 0]
            w_right = merge_weights[:, 1]
            while w_left.ndim < left.ndim:
                w_left = w_left.unsqueeze(-1)
                w_right = w_right.unsqueeze(-1)

            if name == "quats":
                left_q = F.normalize(left, dim=-1)
                right_q = F.normalize(right, dim=-1)
                sign = torch.where(
                    torch.sum(left_q * right_q, dim=-1, keepdim=True) < 0,
                    -torch.ones_like(right_q[..., :1]),
                    torch.ones_like(right_q[..., :1]),
                )
                return F.normalize(w_left * left_q + w_right * right_q * sign, dim=-1)
            if name == "opacities":
                alpha_left = torch.sigmoid(left)
                alpha_right = torch.sigmoid(right)
                # 两个高度重叠的 splat 合成一个时保留近似的总遮挡能力。
                merged_alpha = 1.0 - (1.0 - alpha_left) * (1.0 - alpha_right)
                return torch.logit(merged_alpha.clamp(1e-6, 1.0 - 1e-6))
            return w_left * left + w_right * right

        def transform_parameter(name, value):
            chunks = [value[keep_indices]]
            if len(clone_indices) > 0:
                chunks.append(value[clone_indices])
            if len(split_indices) > 0:
                selected = value[split_indices]
                if name == "means":
                    chunks.extend([selected + split_noise, selected - split_noise])
                elif name == "scales":
                    child = (selected / float(self.strategy_config.split_scale_factor)).clamp(
                        min=float(self.config.scale_clamp_min),
                        max=float(self.config.scale_clamp_max),
                    )
                    chunks.extend([child, child])
                else:
                    chunks.extend([selected, selected])
            if len(merge_pairs) > 0:
                chunks.append(merged_parameter_value(name, value))
            return torch.cat(chunks, dim=0)

        def transform_optimizer_state(value, reset_clone_parents=False):
            kept = value[keep_indices].clone()
            if reset_clone_parents and len(clone_indices) > 0:
                reset_rows = torch.isin(keep_indices, clone_indices)
                kept[reset_rows] = 0
            chunks = [kept]
            if len(clone_indices) > 0:
                chunks.append(torch.zeros_like(value[clone_indices]))
            if len(split_indices) > 0:
                zeros = torch.zeros_like(value[split_indices])
                chunks.extend([zeros, zeros])
            if len(merge_pairs) > 0:
                merged_shape = (len(merge_pairs),) + tuple(value.shape[1:])
                chunks.append(torch.zeros(merged_shape, dtype=value.dtype, device=value.device))
            return torch.cat(chunks, dim=0)

        for name in ("means", "quats", "scales", "opacities", "colors"):
            old_param = getattr(self, name)
            parameter_value = (
                adjusted_opacities if name == "opacities" else old_param.detach()
            )
            new_param = nn.Parameter(transform_parameter(name, parameter_value))
            old_state = self.optimizer.state.pop(old_param, {})

            replaced = False
            for group in self.optimizer.param_groups:
                if any(param is old_param for param in group["params"]):
                    group["params"] = [new_param if param is old_param else param for param in group["params"]]
                    replaced = True
                    break
            if not replaced:
                raise RuntimeError(f"Missing optimizer parameter group: {name}")

            new_state = {}
            for key, value in old_state.items():
                is_pointwise_adam_state = (
                    key in {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}
                    and isinstance(value, torch.Tensor)
                    and value.shape == old_param.shape
                )
                if is_pointwise_adam_state:
                    new_state[key] = transform_optimizer_state(
                        value,
                        reset_clone_parents=(
                            name == "opacities"
                            and self.strategy_config.preserve_grow_opacity
                        ),
                    )
                else:
                    new_state[key] = value
            if new_state:
                self.optimizer.state[new_param] = new_state
            setattr(self, name, new_param)

        if self._density_frame_ids is not None:
            ids = self._density_frame_ids
            chunks = [ids[keep_indices]]
            if len(clone_indices) > 0:
                chunks.append(ids[clone_indices])
            if len(split_indices) > 0:
                chunks.extend([ids[split_indices], ids[split_indices]])
            if len(merge_pairs) > 0:
                # 合并跨帧重复点时沿用更早的来源帧，避免把历史几何重新记成当前帧新增。
                chunks.append(torch.minimum(
                    ids[merge_pairs[:, 0]], ids[merge_pairs[:, 1]]
                ))
            self._density_frame_ids = torch.cat(chunks, dim=0)

    @torch.no_grad()
    def _prune_points(self, mask: torch.Tensor):
        """兼容旧调用的安全剪枝：同步 Adam 状态及密度控制 lineage。"""
        mask = mask.to(device=self.device, dtype=torch.bool).flatten()
        if len(mask) != len(self.means):
            raise ValueError("Pruning mask length does not match the Gaussian count")
        if not bool(mask.any().item()):
            return
        if bool(mask.all().item()):
            # rasterizer/optimizer 不能可靠处理空地图，至少保留最高 opacity 点。
            keep = torch.argmax(torch.sigmoid(self.opacities.detach()))
            mask[keep] = False
        keep_indices = torch.nonzero(~mask, as_tuple=False).flatten()
        empty = keep_indices[:0]
        self._apply_density_transform(keep_indices, empty, empty)
        self._ensure_density_statistics(len(self.means), reset=True)
    
    def _update_learning_rate(self):
        for param_group in self.optimizer.param_groups:
            if param_group['name'] == 'means':
                param_group['lr'] = (self.config.lr_means * 
                    (self.config.lr_decay_rate ** (self.step / self.config.lr_decay_interval)))
    
    @staticmethod
    def _random_quats(n: int, device="cuda") -> torch.Tensor:
        u1, u2, u3 = torch.rand(3, n, device=device)
        quats = torch.stack([
            torch.sqrt(1 - u1) * torch.sin(2 * np.pi * u2),
            torch.sqrt(1 - u1) * torch.cos(2 * np.pi * u2),
            torch.sqrt(u1) * torch.sin(2 * np.pi * u3),
            torch.sqrt(u1) * torch.cos(2 * np.pi * u3),
        ], dim=-1)
        return quats
    
    def export_ply(self, path: str):
        from plyfile import PlyData, PlyElement
        
        means = self.means.detach().cpu().numpy()
        colors = torch.sigmoid(self.colors).detach().cpu().numpy()  # [N, sh_dim, 3]
        opacities = torch.sigmoid(self.opacities).detach().cpu().numpy()
        
        vertex = np.zeros(len(means), dtype=[
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
            ('opacity', 'f4'),
        ])
        vertex['x'] = means[:, 0]
        vertex['y'] = means[:, 1]
        vertex['z'] = means[:, 2]
        # 取 DC 分量（第一个球谐系数）
        vertex['red'] = (colors[:, 0, 0] * 255).clip(0, 255).astype(np.uint8)
        vertex['green'] = (colors[:, 0, 1] * 255).clip(0, 255).astype(np.uint8)
        vertex['blue'] = (colors[:, 0, 2] * 255).clip(0, 255).astype(np.uint8)
        vertex['opacity'] = opacities
        
        el = PlyElement.describe(vertex, 'vertex')
        PlyData([el]).write(path)
        print(f"[GSplat] Exported {len(means)} points to {path}")
    
    def get_state(self) -> dict:
        return {
            'means': self.means.detach().cpu(),
            'quats': self.quats.detach().cpu(),
            'scales': self.scales.detach().cpu(),
            'opacities': self.opacities.detach().cpu(),
            'colors': self.colors.detach().cpu(),
            'step': self.step,
            'frame_count': self.frame_count,
            'sh_dim': self.sh_dim,
        }
    
    def load_state(self, state: dict):
        self.means = nn.Parameter(state['means'].to(self.device))
        self.quats = nn.Parameter(state['quats'].to(self.device))
        self.scales = nn.Parameter(state['scales'].to(self.device))
        self.opacities = nn.Parameter(state['opacities'].to(self.device))
        self.colors = nn.Parameter(state['colors'].to(self.device))
        self.step = state['step']
        self.frame_count = state['frame_count']
        self.sh_dim = state.get('sh_dim', self.sh_dim)
        self._setup_optimizer()
        self.initialized = True


def collect_gaussian_map_state(trainer, frozen_state, train_gaussian_frame_ids,
                               frame_id, *, first_update, sh_dim):
    """保存完整 CPU 地图，训练高斯在前，冻结的历史高斯在后。"""
    trained_state = trainer.get_state()
    trained_count = len(trained_state['means'])
    if train_gaussian_frame_ids is not None and len(train_gaussian_frame_ids) == trained_count:
        trained_state['gaussian_frame_ids'] = train_gaussian_frame_ids.clone().cpu()
    else:
        if not first_update:
            print("  [GS] Frame ID count mismatch. Using the current frame ID.")
        trained_state['gaussian_frame_ids'] = torch.full(
            (trained_count,), int(frame_id), dtype=torch.long
        )
    if first_update:
        return trained_state

    full_state = {}
    for name in ('means', 'quats', 'scales', 'opacities', 'colors', 'gaussian_frame_ids'):
        updated = trained_state[name]
        if frozen_state is not None:
            updated = torch.cat([updated, frozen_state[name]], dim=0)
        full_state[name] = updated
    full_state['step'] = trained_state['step']
    full_state['frame_count'] = trained_state['frame_count']
    full_state['sh_dim'] = sh_dim
    return full_state


@dataclass(frozen=True)
class GaussianRenderConfig:
    camera: CameraParams
    gaussians: GaussianParams
    strategy: StrategyParams
    distance_filter_enabled: bool
    max_world_distance: float
    frustum_margin: int
    visibility_chunks: int


def ensure_rgb_uint8(rendered_tensor, target_shape=None):
    """将投影张量转换为采样算法使用的 H×W×3 RGB 数组。"""
    if isinstance(rendered_tensor, torch.Tensor):
        rendered = rendered_tensor.detach().cpu().numpy()
    else:
        rendered = np.array(rendered_tensor)

    # 兼容带批次维的 NHWC 和 NCHW 输出。
    while rendered.ndim >= 4 and rendered.shape[0] == 1:
        rendered = rendered[0]

    if rendered.ndim == 4:
        # 如果 batch 不止 1，取第一张；主流程每次只渲染当前一帧。
        rendered = rendered[0]

    if rendered.ndim == 3:
        if rendered.shape[0] == 3 and rendered.shape[1] > 3 and rendered.shape[2] > 3:
            rendered = np.transpose(rendered, (1, 2, 0))
        elif rendered.shape[-1] == 1:
            rendered = np.repeat(rendered, 3, axis=-1)
        elif rendered.shape[-1] == 3:
            pass
        elif rendered.shape[0] == 1 and rendered.shape[1] > 3 and rendered.shape[2] > 3:
            rendered = np.repeat(rendered[0][..., None], 3, axis=-1)
        else:
            rendered = rendered[..., :3]
    elif rendered.ndim == 2:
        print("  [GS] Converting 2D rasterizer output to RGB.")
        rendered = np.stack([rendered] * 3, axis=-1)
    else:
        raise ValueError(f"Unsupported render shape: {rendered.shape}")

    if rendered.size == 0:
        raise ValueError("Empty rasterizer output")

    if np.nanmax(rendered) > 1.5:
        rendered = np.clip(rendered, 0, 255) / 255.0
    else:
        rendered = np.clip(rendered, 0, 1)
    rendered = (rendered * 255).astype(np.uint8)

    if target_shape is not None and rendered.shape[:2] != target_shape[:2]:
        rendered = cv2.resize(rendered, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)

    if rendered.ndim != 3 or rendered.shape[-1] != 3:
        raise ValueError(f"Unexpected RGB shape: {rendered.shape}")

    return rendered


def build_gaussian_params_from_points(points, colors, sh_dim, device, *, gaussian_config):
    device = torch.device(device)
    n = len(points)
    if n == 0:
        return None
    
    means = torch.from_numpy(points).float().to(device)
    colors_t = torch.from_numpy(colors).float().to(device)
    
    colors_full = torch.zeros(n, sh_dim, 3, device=device)
    colors_full[:, 0, :] = colors_t
    
    quats = StreamingGaussianSplatting._random_quats(n, device=device)
    scales = torch.ones(n, 3, device=device) * float(gaussian_config.init_scale)
    initial_opacity = float(np.clip(gaussian_config.init_opacity, 1e-6, 1.0 - 1e-6))
    opacity_logit = float(np.log(initial_opacity / (1.0 - initial_opacity)))
    opacities = torch.ones(n, device=device) * opacity_logit
    
    return means, quats, scales, opacities, colors_full


def get_intrinsics_matrix_tensor(camera_config, device):
    """兼容 CameraParams.get_intrinsics_matrix 或普通 fx/fy/cx/cy 配置。"""
    device = torch.device(device)
    if hasattr(camera_config, 'get_intrinsics_matrix'):
        return camera_config.get_intrinsics_matrix(device)
    return torch.tensor(
        [[camera_config.fx, 0.0, camera_config.cx],
         [0.0, camera_config.fy, camera_config.cy],
         [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )


def subset_gs_state(gs_state, mask_cpu):
    """按 CPU bool mask 取出一部分高斯状态，返回仍在 CPU 上的 state。"""
    mask_cpu = mask_cpu.bool().cpu()
    state = {
        'means': gs_state['means'][mask_cpu],
        'quats': gs_state['quats'][mask_cpu],
        'scales': gs_state['scales'][mask_cpu],
        'opacities': gs_state['opacities'][mask_cpu],
        'colors': gs_state['colors'][mask_cpu],
        'step': gs_state.get('step', 0),
        'frame_count': gs_state.get('frame_count', 0),
        'sh_dim': gs_state.get('sh_dim'),
    }
    if 'gaussian_frame_ids' in gs_state:
        state['gaussian_frame_ids'] = gs_state['gaussian_frame_ids'][mask_cpu]
    return state


def has_excessive_visible_gaussians(visible_mask_cpu, *, threshold):
    """判断当前视角下的可见旧高斯是否达到“重复路段抑制模式”阈值。"""
    visible_mask_cpu = visible_mask_cpu.bool().cpu()
    n_visible = int(visible_mask_cpu.sum().item())
    return n_visible >= int(threshold), n_visible


def _extract_render_image_from_output(render_output):
    """从 StreamingGaussianSplatting 的渲染输出中取出 RGB 图像张量/数组。"""
    if render_output is None:
        return None

    if isinstance(render_output, dict):
        for key in ("render", "renders", "rendered", "rgb", "image", "color", "colors"):
            if key in render_output:
                extracted = _extract_render_image_from_output(render_output[key])
                if extracted is not None:
                    return extracted
        return None

    if isinstance(render_output, (tuple, list)):
        for item in render_output:
            extracted = _extract_render_image_from_output(item)
            if extracted is not None:
                return extracted
        return None

    if isinstance(render_output, (torch.Tensor, np.ndarray)):
        return render_output

    return None


@torch.no_grad()
def _rasterize_existing_state_rgb(gs_state, pose_w2c, camera_config, device, *, rendering):
    """只在初始化采样需要时，将可见的历史高斯投影到当前帧。"""
    from gsplat import rasterization

    means = gs_state['means'].float().to(device)
    quats = gs_state['quats'].float().to(device)
    scales = gs_state['scales'].float().to(device).clamp(
        rendering.gaussians.scale_clamp_min, rendering.gaussians.scale_clamp_max
    )
    opacities = torch.sigmoid(gs_state['opacities'].float().to(device))
    colors = torch.sigmoid(gs_state['colors'].float().to(device))

    if pose_w2c.shape == (3, 4):
        pose_w2c = np.vstack([pose_w2c, [0, 0, 0, 1]])
    viewmats = torch.from_numpy(pose_w2c).float().to(device)[None, ...]
    Ks = get_intrinsics_matrix_tensor(camera_config, device)[None, ...]

    sh_degree = None
    if colors.ndim == 3 and colors.shape[1] > 1:
        degree = int(round(np.sqrt(int(colors.shape[1])) - 1))
        if (degree + 1) ** 2 == int(colors.shape[1]):
            sh_degree = degree

    rast_out = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=int(camera_config.width),
        height=int(camera_config.height),
        sh_degree=sh_degree,
        render_mode="RGB",
        radius_clip=rendering.gaussians.radius_clip,
        packed=False,
    )

    render_img = _extract_render_image_from_output(rast_out)
    if render_img is None:
        return None
    return ensure_rgb_uint8(render_img, target_shape=(int(camera_config.height), int(camera_config.width), 3))


def sampling_probabilities_from_map(state, visible_mask, image, depth, pose, supervision,
                                    device, rendering, guidance, adaptive_enabled):
    """根据当前帧和已有地图的局部差异，生成初始化使用的像素采样概率。"""
    if state is None or visible_mask is None or not visible_mask.any():
        return np.full(image.shape[:2], guidance.unfitted_no_trigger_ratio, dtype=np.float32)

    source = sv.build_depth_source_region_masks(
        supervision.bitmaps, supervision.log, supervision.source_aux,
        image.shape, depth=depth, valid_depth_only=guidance.valid_depth_only,
    )
    # 无待补充的像素时，采样不会使用投影结果。
    if adaptive_enabled and not sampling.rgc_unsupported_region(source).any():
        return np.full(image.shape[:2], guidance.unfitted_no_trigger_ratio, dtype=np.float32)
    if not adaptive_enabled and source["non_geometry_mask"].sum() < guidance.min_region_pixels:
        return np.full(image.shape[:2], guidance.unfitted_no_trigger_ratio, dtype=np.float32)

    visible = subset_gs_state(state, visible_mask)
    prediction = _rasterize_existing_state_rgb(
        visible, pose, rendering.camera, device, rendering=rendering,
    )
    if prediction is None:
        raise RuntimeError("Could not compute sampling probabilities from the current map")
    return sampling.block_sampling_probabilities(
        prediction, image, source, guidance=guidance, adaptive_enabled=adaptive_enabled,
    )


@torch.no_grad()
def compute_visible_mask(means, pose_w2c, camera_config, device, margin=50, max_world_distance=None,
                         *, num_chunks):
    """分三批按视锥和可选的世界距离筛选高斯，返回 CPU 布尔掩膜。"""
    device = torch.device(device)
    means_source = torch.as_tensor(means).detach()
    if means_source.ndim != 2 or means_source.shape[1] != 3:
        raise ValueError(f"Expected means with shape [N, 3], got {tuple(means_source.shape)}")

    n_gaussians = int(means_source.shape[0])
    visible_cpu = torch.zeros(n_gaussians, dtype=torch.bool, device='cpu')
    if n_gaussians == 0:
        return visible_cpu

    if pose_w2c.shape == (3, 4):
        pose_w2c = np.vstack([pose_w2c, [0, 0, 0, 1]])
    R = torch.from_numpy(pose_w2c[:3, :3]).to(device=device, dtype=torch.float32)
    t = torch.from_numpy(pose_w2c[:3, 3]).to(device=device, dtype=torch.float32)
    K = get_intrinsics_matrix_tensor(camera_config, device).to(dtype=torch.float32)
    near = float(getattr(camera_config, 'near_plane', 0.01))
    far = float(getattr(camera_config, 'far_plane', 1000.0))
    H, W = int(camera_config.height), int(camera_config.width)

    use_distance_filter = (
        max_world_distance is not None and float(max_world_distance) > 0
    )
    camera_center = None
    if use_distance_filter:
        camera_center = torch.from_numpy(
            triangulation.pose_w2c_camera_center(pose_w2c)
        ).to(device=device, dtype=torch.float32)

    chunk_count = int(num_chunks)
    if chunk_count != 3:
        raise ValueError(
            f"VISIBLE_GAUSSIAN_FILTER_CHUNKS must be 3, got {chunk_count}"
        )
    base_size, remainder = divmod(n_gaussians, chunk_count)
    start = 0
    for chunk_index in range(chunk_count):
        chunk_size = base_size + (1 if chunk_index < remainder else 0)
        end = start + chunk_size
        if chunk_size == 0:
            start = end
            continue

        means_chunk = means_source[start:end].to(
            device=device, dtype=torch.float32
        )
        means_cam = means_chunk @ R.T + t
        z = means_cam[:, 2]
        valid = (z > near) & (z < far)

        means_proj = means_cam @ K.T
        u = means_proj[:, 0] / (means_proj[:, 2] + 1e-6)
        v = means_proj[:, 1] / (means_proj[:, 2] + 1e-6)
        valid &= (
            (u > -margin) & (u < W + margin)
            & (v > -margin) & (v < H + margin)
        )

        if use_distance_filter:
            distance = torch.linalg.norm(
                means_chunk - camera_center[None, :], dim=1
            )
            valid &= distance <= float(max_world_distance)

        visible_cpu[start:end].copy_(valid.cpu())
        if use_distance_filter:
            del distance
        del means_chunk, means_cam, means_proj, z, u, v, valid
        start = end

    return visible_cpu


@torch.no_grad()
def compute_projected_radius_mask(means, quats, scales, candidate_mask,
                                  pose_w2c, camera_config, gaussian_config,
                                  device, *, num_chunks):
    """分块计算历史高斯的真实二维投影半径，返回 [N] CPU bool mask。

    只处理 ``candidate_mask=True`` 的历史高斯；其他位置保持 False。投影直接
    使用 gsplat 1.5.3 ``fully_fused_projection`` 的 unpacked 路径。该接口的
    radii 是整数张量，radius_clip/视锥裁掉的元素会被置零，因此这里把配置的
    radius_clip 传给内核后，以 ``radii > 0`` 判断是否通过，而不修改 eps2d。
    """
    from gsplat import fully_fused_projection

    device = torch.device(device)
    means_source = torch.as_tensor(means).detach()
    quats_source = torch.as_tensor(quats).detach()
    scales_source = torch.as_tensor(scales).detach()

    if means_source.ndim != 2 or means_source.shape[1] != 3:
        raise ValueError(f"Expected means with shape [N, 3], got {tuple(means_source.shape)}")
    n_gaussians = int(means_source.shape[0])
    if quats_source.ndim != 2 or tuple(quats_source.shape) != (n_gaussians, 4):
        raise ValueError(
            f"Expected quats with shape [N, 4], got {tuple(quats_source.shape)}"
        )
    if scales_source.ndim != 2 or tuple(scales_source.shape) != (n_gaussians, 3):
        raise ValueError(
            f"Expected scales with shape [N, 3], got {tuple(scales_source.shape)}"
        )
    for name, source in (
        ("means", means_source),
        ("quats", quats_source),
        ("scales", scales_source),
    ):
        if source.device.type != "cpu":
            raise ValueError(
                f"Projected radius input {name} must be on the CPU, got {source.device}"
            )

    candidate_cpu = torch.as_tensor(
        candidate_mask, dtype=torch.bool, device="cpu"
    ).flatten()
    if len(candidate_cpu) != n_gaussians:
        raise ValueError(
            "Candidate mask length does not match the Gaussian count: "
            f"{len(candidate_cpu)} != {n_gaussians}"
        )

    radius_pass_cpu = torch.zeros(n_gaussians, dtype=torch.bool, device="cpu")
    candidate_indices = torch.nonzero(candidate_cpu, as_tuple=False).flatten()
    n_candidates = int(len(candidate_indices))
    if n_candidates == 0:
        return radius_pass_cpu

    radius_clip = float(gaussian_config.radius_clip)
    if radius_clip < 0:
        raise ValueError(f"GaussianParams.radius_clip must be nonnegative, got {radius_clip}")

    pose_np = np.asarray(pose_w2c, dtype=np.float32)
    if pose_np.shape == (3, 4):
        pose_np = np.vstack([pose_np, np.array([0, 0, 0, 1], dtype=np.float32)])
    if pose_np.shape != (4, 4):
        raise ValueError(f"Expected a 3x4 or 4x4 pose, got {pose_np.shape}")

    viewmats = torch.from_numpy(pose_np).to(
        device=device, dtype=torch.float32
    )[None, ...]
    Ks = get_intrinsics_matrix_tensor(camera_config, device).to(
        dtype=torch.float32
    )[None, ...]

    chunk_count = int(num_chunks)
    if chunk_count <= 0:
        raise ValueError(
            f"VISIBLE_GAUSSIAN_FILTER_CHUNKS must be positive, got {chunk_count}"
        )
    base_size, remainder = divmod(n_candidates, chunk_count)
    start = 0
    for chunk_index in range(chunk_count):
        chunk_size = base_size + (1 if chunk_index < remainder else 0)
        end = start + chunk_size
        if chunk_size == 0:
            start = end
            continue

        indices_chunk = candidate_indices[start:end]
        means_chunk = means_source.index_select(0, indices_chunk).to(
            device=device, dtype=torch.float32
        )
        quats_chunk = quats_source.index_select(0, indices_chunk).to(
            device=device, dtype=torch.float32
        )
        scales_chunk = scales_source.index_select(0, indices_chunk).to(
            device=device, dtype=torch.float32
        ).clamp(
            float(gaussian_config.scale_clamp_min),
            float(gaussian_config.scale_clamp_max),
        )

        # eps2d 刻意不传：保留 gsplat 默认 0.3；它与 radius_clip 是不同参数。
        # 不传 opacities，保持这里是纯几何 projected-radius 筛选；透明度仍由既有
        # 训练和 prune 逻辑处理。
        radii = fully_fused_projection(
            means=means_chunk,
            covars=None,
            quats=quats_chunk,
            scales=scales_chunk,
            viewmats=viewmats,
            Ks=Ks,
            width=int(camera_config.width),
            height=int(camera_config.height),
            near_plane=float(gaussian_config.near_plane),
            far_plane=float(gaussian_config.far_plane),
            radius_clip=radius_clip,
            packed=False,
        )[0]
        pass_chunk_cpu = (radii > 0).all(dim=-1).reshape(-1).cpu()
        if len(pass_chunk_cpu) != chunk_size:
            raise RuntimeError(
                "Unexpected number of radii from fully_fused_projection: "
                f"{len(pass_chunk_cpu)} != {chunk_size}"
            )
        radius_pass_cpu.index_copy_(0, indices_chunk, pass_chunk_cpu)

        del means_chunk, quats_chunk, scales_chunk
        del radii, pass_chunk_cpu
        if device.type == "cuda":
            torch.cuda.empty_cache()
        start = end

    del viewmats, Ks
    return radius_pass_cpu


def train_gaussian_frame(trainer, image, pose, *, iterations, early_stop_loss,
                         min_iters_before_early_stop, min_iters_after_density_event):
    """在同一帧迭代优化，密度控制后留足训练轮数再允许早停。"""
    completed = 0
    loss = float('nan')
    for round_idx in range(iterations):
        loss = trainer.on_new_frame(image=image, pose=pose, depth=None)
        completed = round_idx + 1
        stats = trainer.last_density_stats
        event_iter = -1
        if isinstance(stats, dict) and stats.get('triggered', False):
            event_iter = int(stats.get('completed_iter', -1))
        enough_post_density_iters = (
            event_iter < 0 or completed - event_iter >= int(min_iters_after_density_event)
        )
        if (early_stop_loss is not None
                and completed >= int(min_iters_before_early_stop)
                and enough_post_density_iters
                and loss < early_stop_loss):
            break

    return completed, loss


def summarize_frame_densification(trainer, frame_ids_before_training, frame_id, initial_new_count):
    """同步密度变更后的来源帧号，并按初始化与 clone/split 计算毛新增。"""
    frame_ids = trainer.get_density_frame_ids()
    if frame_ids is None:
        frame_ids = frame_ids_before_training
    if frame_ids is None or len(frame_ids) != len(trainer.means):
        raise RuntimeError("Frame ID count does not match the Gaussian count after density control")
    stats = trainer.get_density_summary()
    added = int(initial_new_count + stats['cloned'] + stats['split'])
    if trainer.strategy_config.verbose:
        retained = int((frame_ids == int(frame_id)).sum().item())
        print(f"  [GS Density] events={stats['events']}, added={added}, retained={retained}")
    return frame_ids, added


def filter_training_gaussians(state, coarse_mask, pose, device, rendering):
    """在历史高斯移入 GPU 前，按二维投影半径细筛本帧可训练的部分。"""
    if coarse_mask is None:
        coarse_mask = compute_visible_mask(
            state['means'], pose, rendering.camera, device,
            margin=rendering.frustum_margin,
            max_world_distance=rendering.max_world_distance if rendering.distance_filter_enabled else None,
            num_chunks=rendering.visibility_chunks,
        )
    coarse_mask = torch.as_tensor(coarse_mask, dtype=torch.bool, device="cpu").flatten()
    if len(coarse_mask) != len(state['means']):
        raise RuntimeError(
            f"Visibility mask length does not match the map: {len(coarse_mask)} != {len(state['means'])}"
        )
    radius_mask = compute_projected_radius_mask(
        state['means'], state['quats'], state['scales'], coarse_mask, pose,
        rendering.camera, rendering.gaussians, device, num_chunks=rendering.visibility_chunks,
    )
    return coarse_mask & radius_mask


def prepare_frame_trainer(previous, visible, points, colors, frame_id, device, rendering):
    """仅将可见旧高斯与当前帧新增高斯装入训练器，冻结部分留在 CPU。"""
    sh_dim = (rendering.gaussians.sh_degree + 1) ** 2
    names = ('means', 'quats', 'scales', 'opacities', 'colors')
    state = {}
    frozen = None
    train_ids = torch.empty(0, dtype=torch.long)
    if previous is not None:
        previous_ids = previous.get('gaussian_frame_ids')
        if previous_ids is None or len(previous_ids) != len(previous['means']):
            previous_ids = torch.full(
                (len(previous['means']),), int(previous.get('frame_count', frame_id - 1)),
                dtype=torch.long,
            )
        else:
            previous_ids = previous_ids.long().cpu()
        train_ids = previous_ids[visible]
        state = {name: previous[name][visible].to(device) for name in names}
        if not visible.all():
            hidden = ~visible
            frozen = {name: previous[name][hidden] for name in names}
            frozen['gaussian_frame_ids'] = previous_ids[hidden]

    params = build_gaussian_params_from_points(
        points, colors, sh_dim, device, gaussian_config=rendering.gaussians,
    )
    added = 0
    if params is not None:
        added = len(params[0])
        for name, value in zip(names, params):
            state[name] = torch.cat([state[name], value], dim=0) if previous is not None else value
        train_ids = torch.cat([train_ids, torch.full((added,), int(frame_id), dtype=torch.long)])

    if len(train_ids) == 0:
        return None, frozen, train_ids, added

    trainer = StreamingGaussianSplatting(
        device=device, config=rendering.gaussians,
        strategy_config=rendering.strategy, camera_config=rendering.camera,
    )
    state.update(step=0, frame_count=frame_id, sh_dim=sh_dim)
    trainer.load_state(state)
    return trainer, frozen, train_ids, added
