# MOGS+

**MOGS+: Monocular Object-Level Geometric Priors for Gaussian Splatting in Large-Scale Scene Reconstruction**

Shengkai Zhang, Yuming Wang, Mozi Chen<sup>*</sup>, Yuhe Liu, Jianhua He, Xuedou Xiao, and Kezhong Liu

<sup>*</sup> Corresponding author

MOGS+ extends [MOGS (ICRA 2026)](#citation) with region-aware Gaussian control during initialization and training. It uses the same environment and dataset workflow as MOGS. The entry point is now [`main_MOGS+.py`](main_MOGS+.py).

## Abstract

Large-scale scene reconstruction supports semantic reasoning and prediction in autonomous driving. For these environments, 3D Gaussian Splatting (3DGS) provides a scene representation that enables photorealistic novel-view rendering of scenes. Many state-of-the-art 3DGS systems rely on LiDAR for long-range depth measurements. The cost of high-channel-count sensors limits fleet-wide deployment, while processing dense point clouds increases memory and computational requirements during optimization. To address these limitations, we propose MOGS+, a framework that uses a low-cost monocular camera and an inertial sensor to reconstruct scenes at metric scale while maintaining a compact Gaussian representation. The key idea is to exploit image semantics to introduce per-object shape priors, to anchor these priors with sparse yet metrically accurate SfM points, and to propagate the resulting metric constraints within each object so as to recover dense depth. To address sparse SfM coverage within objects, geometric inconsistencies across objects, and the memory and computational costs of excessive Gaussian growth, MOGS+ introduces three modules: a multi-scale shape consensus module that merges adjacent masks with compatible depths when SfM support is insufficient and fits parametric shapes to the resulting regions with sufficient support; a cross-object depth refinement module that estimates a scale and shift for each supported mask using geometric consistency, prior anchoring, and edge-aware smoothness; and a region-aware Gaussian control module that regulates Gaussian growth during initialization and training using the refined depth and regional cues. On public datasets, MOGS+ achieves rendering quality comparable to a LiDAR-based baseline, supporting the feasibility of low-cost visual–inertial reconstruction of large-scale scenes.

## Getting started

### 1. Clone the repository

```bash
git clone --recursive https://github.com/ClarenceZSK/MOGS.git
cd MOGS
```

`main_MOGS+.py` is the entry point for MOGS+.

### 2. Set up the environment

We tested MOGS+ with the following configuration.

| Component | Tested configuration |
| --- | --- |
| OS | Ubuntu 22.04 (Linux x86_64) |
| Python | 3.10.20 |
| PyTorch | 2.5.1 with CUDA 12.1 |
| Torchvision | 0.20.1 |
| GPU | NVIDIA GeForce RTX 4090 |
| Build tools | CUDA Toolkit 12.3 and GCC 11.4 |

Install Git and the CUDA build tools, then create the Conda environment from [`MOGS_environment.yml`](MOGS_environment.yml).

```bash
conda env create -f MOGS_environment.yml
conda activate MOGS
python -m pip check
```

The environment includes the CUDA 12.1 runtime and cuDNN. If your GPU has a different compute capability, adjust `TORCH_CUDA_ARCH_LIST` in [`main_MOGS+.py`](main_MOGS+.py) before running.

### 3. Install dependencies and prepare checkpoints

The environment installs DA3, SAM2, LightGlue, and gsplat. Prepare the DA3 and SAM2 checkpoints locally. On first use, PyTorch Hub downloads any missing SuperPoint and LightGlue weights.

| Dependency | Purpose |
| --- | --- |
| [Depth Anything 3 (DA3)](https://github.com/ByteDance-Seed/Depth-Anything-3) | Monocular depth estimation |
| [Segment Anything 2 (SAM2)](https://github.com/facebookresearch/sam2) | Object segmentation |
| [SuperPoint](https://github.com/rpautrat/SuperPoint) | Keypoint detection and description |
| [LightGlue](https://github.com/cvg/LightGlue) | Feature matching across frames |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | Gaussian rasterization and optimization |

Keep the project directory free of local `lightglue/` and `gsplat/` packages so Python imports the pinned versions from the active environment.

```text
MOGS/
├── main_MOGS+.py
├── tracking.py
├── triangulation.py
├── model.py
├── cluster.py
├── supervision.py
├── gaussian_sampling.py
├── rgc_adaptive_init.py
├── gaussian_splatting.py
└── MOGS_environment.yml
```

## Run on a dataset

### 1. Prepare the dataset

- **Images** — Store sequential PNG frames in one directory, using six-digit filenames such as `000000.png`, `000001.png`, and `000002.png`.
- **Camera poses** — Provide a KITTI-format text file with one camera-to-world pose per frame. Each line contains 12 whitespace-separated numbers representing a 3 × 4 matrix in row-major order. The first line corresponds to `000000.png`.

### 2. Configure paths and camera parameters

Edit the following settings in [`main_MOGS+.py`](main_MOGS+.py) before running the pipeline.

| Setting | Value |
| --- | --- |
| `IMAGE_FOLDER` | Directory containing the input PNG frames |
| `POSE_PATH` | Pose file for the same sequence |
| `SUPERPOINT_WEIGHTS` | The pinned SuperPoint implementation uses the PyTorch Hub cache regardless of this path. |
| `DA3_MODEL_DIR` | Local DA3 model directory containing the configuration and weights |
| `SA2_CHECKPOINT` | Path to the SAM2 checkpoint |
| `SA2_CONFIG` | SAM2 configuration matching the checkpoint |
| `OUTPUT_ROOT_DIR` | Root directory for intermediate results and rendered images |
| `TEMP_DIR` | Writable directory for temporary files |
| `GS_CAMERA` | Image dimensions (`width`, `height`) and camera intrinsics (`fx`, `fy`, `cx`, `cy`) |

### 3. Run

Run MOGS+ from the project root.

```bash
python main_MOGS+.py
```

The first valid frame sets the tracking reference. Gaussian initialization starts once valid metric depth and 3D points are available.

#### Pipeline overview

Feature tracking → Triangulation → DA3 depth estimation → SAM2 segmentation → Mask clustering → Metric depth refinement → Region-aware Gaussian initialization → 3DGS optimization with region-aware density control

#### Outputs

MOGS+ creates the following directories under `OUTPUT_ROOT_DIR` as needed.

| Directory | Contents |
| --- | --- |
| `point_images/per_frame_csvs/` | Triangulated points for each frame |
| `da3_depth/` | Raw DA3 depth maps |
| `sa2_mask/masks/` | SAM2 segmentation masks |
| `cluster/` | Merged masks and corresponding point assignments |
| `supervision/depth_npy/` | Refined metric depth maps, such as `000001_abs_depth.npy` |
| `gsplat/` | Rendered image saved after training each frame, such as `000001_rendering.png` |

## Citation

The following citation and [demo video](https://www.youtube.com/watch?v=6MJs-XAyaKE) refer to the original MOGS paper presented at ICRA 2026.

```bibtex
@inproceedings{Zhang_2026_ICRA,
  author    = {Zhang, Shengkai and Liu, Yuhe and He, Jianhua and Xiao, Xuedou and Chen, Mozi and Liu, Kezhong},
  title     = {{MOGS}: Monocular Object-guided Gaussian Splatting in Large Scenes},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2026},
  doi       = {10.1109/ICRA57385.2026.11695900}
}
```

## Acknowledgments

We thank the authors and contributors of [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [SAM2](https://github.com/facebookresearch/sam2), [SuperPoint](https://github.com/rpautrat/SuperPoint), [LightGlue](https://github.com/cvg/LightGlue), and [gsplat](https://github.com/nerfstudio-project/gsplat) for making their code and models publicly available.
