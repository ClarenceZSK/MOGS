import os
import gc
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import numpy as np
import torch
import cv2

from depth_anything_3.api import DepthAnything3
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


def _device_context(device):
    device = torch.device(device)
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def _empty_device_cache(device):
    device = torch.device(device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def initialize_models(device, sa2_config, sa2_checkpoint, da3_model_dir, 
                      points_per_side=42, pred_iou_thresh=0.82, stability_score_thresh=0.82,
                      box_nms_thresh=0.48, crop_n_layers=0, crop_n_points_downscale_factor=0,
                      min_mask_region_area=0, da3_device=None, sa2_device=None):
    """加载 DA3 深度模型和 SAM2 自动掩膜生成器。"""
    fallback_device = torch.device(device)
    da3_device = torch.device(da3_device) if da3_device is not None else fallback_device
    sa2_device = torch.device(sa2_device) if sa2_device is not None else fallback_device

    print(f"[Model] Loading DA3 on {da3_device}...")
    # 只过滤加载权重时的常规提示，保留推理日志及异常。
    startup = StringIO()
    try:
        with _device_context(da3_device), redirect_stdout(startup):
            da3_model = DepthAnything3.from_pretrained(da3_model_dir).to(da3_device).eval()
    finally:
        for line in startup.getvalue().splitlines():
            if not line.startswith(("[INFO ", "Loading weights from local directory")):
                print(line)
    
    print(f"[Model] Loading SAM2 on {sa2_device}...")
    torch.backends.cudnn.benchmark = True
    with _device_context(sa2_device):
        sam2_model = build_sam2(sa2_config, sa2_checkpoint, device=sa2_device)
        mask_generator = SAM2AutomaticMaskGenerator(
            model=sam2_model,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            box_nms_thresh=box_nms_thresh,
            crop_n_layers=crop_n_layers,
            crop_n_points_downscale_factor=crop_n_points_downscale_factor,
            min_mask_region_area=min_mask_region_area,
        )
    
    return da3_model, mask_generator


def relative_depth(depth):
    """将 DA3 深度映射到 [0, 1]，供聚类和仿射拟合共用。"""
    valid = np.isfinite(depth)
    relative = np.zeros_like(depth, dtype=np.float32)
    if valid.any():
        values = depth[valid]
        span = values.max() - values.min()
        if span > 0:
            relative[valid] = (values - values.min()) / span
    return relative


def process_frame_da3_sa2(frame_id, img_path, image_rgb, da3_model, mask_generator,
                          device, da3_output_folder, sa2_mask_folder,
                          da3_device=None, sa2_device=None):
    """保存原始浮点深度与二值掩膜，只返回本次成功生成的数据。"""
    da3_device = torch.device(da3_device if da3_device is not None else device)
    sa2_device = torch.device(sa2_device if sa2_device is not None else device)
    height, width = image_rgb.shape[:2]
    depth = None
    mask_path = None
    try:
        with _device_context(da3_device):
            prediction = da3_model.inference([img_path], export_format="")
        raw = np.asarray(prediction.depth[0], dtype=np.float32)
        if raw.shape != (height, width):
            raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST)
        if raw.shape != (height, width) or not np.isfinite(raw).any():
            raise ValueError("Invalid depth shape or no finite depth values")
        np.save(os.path.join(da3_output_folder, f"{frame_id:06d}.npy"), raw)
        depth = raw
        del prediction
    except Exception as exc:
        print(f"  [DA3] Depth estimation failed: {exc}")

    try:
        with _device_context(sa2_device):
            if hasattr(mask_generator.predictor, 'reset_state'):
                mask_generator.predictor.reset_state()
            anns = mask_generator.generate(image_rgb)
        if anns:
            masks = np.stack([ann['segmentation'].astype(np.uint8) for ann in anns])
        else:
            masks = np.empty((0, height, width), dtype=np.uint8)
        path = os.path.join(sa2_mask_folder, f"{frame_id:06d}_masks.npz")
        np.savez_compressed(path, bitmaps=masks)
        mask_path = path
        if depth is not None:
            print("  [Model] DA3 depth estimation and SAM2 segmentation complete.")
        del masks, anns
    except Exception as exc:
        print(f"  [SAM2] Segmentation failed: {exc}")

    gc.collect()
    _empty_device_cache(da3_device)
    if sa2_device != da3_device:
        _empty_device_cache(sa2_device)
    return depth, mask_path
