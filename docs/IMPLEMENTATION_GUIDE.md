# Point Cloud Alignment Upgrade: Depth Anything v2 Metric + GICP

This guide details how to upgrade the recon-struct pipeline to use:
- **Depth Anything v2 Metric Outdoor** for metric depth estimation
- **GICP (Generalized ICP)** for improved point cloud alignment

Based on the paper "A Review of Point Cloud Alignment Methods and Their Applications" (Wu & Zhang, 2024).

---

## Overview

### Current Implementation
- Depth model: `LiheYoung/depth-anything-large-hf` (relative depth)
- Alignment: Custom ICP (point-to-point)
- Point cloud: No RGB colors, simplified depth projection

### Target Implementation
- Depth model: `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` (metric depth in meters)
- Alignment: Open3D GICP (point-to-plane, more accurate)
- Point cloud: RGB colors, proper camera intrinsics

---

## Step 1: Update Dependencies

**File: `requirements.txt`**

```txt
transformers>=4.35.0
Pillow
open3d>=0.18.0
av
numpy
torch
scipy
```

Install updated dependencies:
```bash
pip install -r requirements.txt --upgrade
```

---

## Step 2: Create Camera Intrinsics Module

**File: `model/camera.py`** (new file)

```python
"""Camera intrinsics utilities for depth to point cloud conversion."""

import numpy as np


class CameraIntrinsics:
    """Camera intrinsic parameters."""

    def __init__(self, fx: float, fy: float, cx: float, cy: float,
                 width: int, height: int):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height

    @classmethod
    def from_fov(cls, width: int, height: int, fov_degrees: float = 70.0):
        """
        Estimate intrinsics from image dimensions and field of view.

        Args:
            width: Image width in pixels
            height: Image height in pixels
            fov_degrees: Horizontal field of view in degrees (default 70 for typical cameras)

        Returns:
            CameraIntrinsics instance
        """
        fx = fy = width / (2 * np.tan(np.radians(fov_degrees / 2)))
        cx = width / 2
        cy = height / 2
        return cls(fx, fy, cx, cy, width, height)

    @classmethod
    def for_1080p(cls, fov_degrees: float = 70.0):
        """Preset for 1920x1080 video."""
        return cls.from_fov(1920, 1080, fov_degrees)

    def to_matrix(self) -> np.ndarray:
        """Return 3x3 intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])

    def to_open3d(self):
        """Convert to Open3D PinholeCameraIntrinsic."""
        import open3d as o3d
        return o3d.camera.PinholeCameraIntrinsic(
            self.width, self.height,
            self.fx, self.fy, self.cx, self.cy
        )
```

---

## Step 3: Create Metric Depth Estimator

**File: `model/depth.py`** (new file)

```python
"""Depth estimation using Depth Anything v2 Metric Outdoor."""

import numpy as np
import torch
from PIL import Image
from transformers import pipeline


class MetricDepthEstimator:
    """
    Depth estimator using Depth Anything v2 Metric Outdoor.
    Outputs depth in meters.
    """

    MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"

    def __init__(self, device: str = None):
        """
        Initialize the depth estimator.

        Args:
            device: Device to run inference on ('cuda', 'cpu', or None for auto)
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.pipe = pipeline(
            task="depth-estimation",
            model=self.MODEL_ID,
            device=device
        )
        print(f"Loaded {self.MODEL_ID} on {device}")

    def estimate(self, image: Image.Image) -> np.ndarray:
        """
        Estimate depth from RGB image.

        Args:
            image: PIL Image (RGB)

        Returns:
            depth: numpy array of shape (H, W) with depth in meters
        """
        result = self.pipe(image)
        depth = np.array(result["depth"])
        return depth

    def estimate_from_path(self, image_path: str) -> np.ndarray:
        """Estimate depth from image file path."""
        image = Image.open(image_path).convert("RGB")
        return self.estimate(image)
```

---

## Step 4: Update Point Cloud Generation

**File: `model/utils.py`** - Update the following functions:

### Replace `depth_to_pointcloud` function:

```python
def depth_to_pointcloud(rgb: np.ndarray, depth: np.ndarray,
                        intrinsics, max_depth: float = 100.0,
                        min_depth: float = 0.1) -> o3d.geometry.PointCloud:
    """
    Convert RGB image and metric depth to colored point cloud.

    Args:
        rgb: RGB image as numpy array (H, W, 3), values 0-255
        depth: Depth image as numpy array (H, W), values in meters
        intrinsics: CameraIntrinsics instance
        max_depth: Maximum depth to include (meters)
        min_depth: Minimum depth to include (meters)

    Returns:
        pcd: Open3D PointCloud with colors
    """
    h, w = depth.shape[:2]

    # Resize depth to match RGB if needed
    if depth.shape[:2] != rgb.shape[:2]:
        from PIL import Image
        depth = np.array(Image.fromarray(depth).resize((rgb.shape[1], rgb.shape[0])))

    # Create pixel coordinate grids
    u, v = np.meshgrid(np.arange(w), np.arange(h))

    # Backproject to 3D using pinhole camera model
    z = depth
    x = (u - intrinsics.cx) * z / intrinsics.fx
    y = (v - intrinsics.cy) * z / intrinsics.fy

    # Stack into points array
    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    colors = rgb.reshape(-1, 3) / 255.0

    # Filter invalid depths
    valid_mask = (points[:, 2] > min_depth) & (points[:, 2] < max_depth)

    # Also filter NaN/Inf
    valid_mask &= np.isfinite(points).all(axis=1)

    points = points[valid_mask]
    colors = colors[valid_mask]

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def depth_to_pointcloud_simple(depth: np.ndarray, intrinsics,
                                max_depth: float = 100.0,
                                min_depth: float = 0.1) -> o3d.geometry.PointCloud:
    """
    Convert metric depth to point cloud (no colors).

    Args:
        depth: Depth image as numpy array (H, W), values in meters
        intrinsics: CameraIntrinsics instance
        max_depth: Maximum depth to include (meters)
        min_depth: Minimum depth to include (meters)

    Returns:
        pcd: Open3D PointCloud
    """
    h, w = depth.shape[:2]

    u, v = np.meshgrid(np.arange(w), np.arange(h))

    z = depth
    x = (u - intrinsics.cx) * z / intrinsics.fx
    y = (v - intrinsics.cy) * z / intrinsics.fy

    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    valid_mask = (points[:, 2] > min_depth) & (points[:, 2] < max_depth)
    valid_mask &= np.isfinite(points).all(axis=1)
    points = points[valid_mask]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    return pcd
```

### Add new imports at top of `utils.py`:

```python
import av
import numpy as np
import open3d as o3d
from PIL import Image
from typing import Tuple, Optional

# Add after existing imports
from model.camera import CameraIntrinsics
from model.depth import MetricDepthEstimator
```

---

## Step 5: Implement GICP Alignment

**File: `model/alignment.py`** - Add GICP functions:

### Add at top of file:

```python
import numpy as np
import open3d as o3d
from typing import List, Tuple, Optional

from model import utils
```

### Add new GICP functions:

```python
def gicp_align(source: o3d.geometry.PointCloud,
               target: o3d.geometry.PointCloud,
               voxel_size: float = 0.05,
               max_correspondence_distance: float = None,
               init_transform: np.ndarray = None) -> Tuple[np.ndarray, float]:
    """
    Align source point cloud to target using Generalized ICP.

    GICP uses point-to-plane distances which provides better accuracy
    than point-to-point ICP, especially for planar surfaces.

    Args:
        source: Source point cloud to align
        target: Target/reference point cloud
        voxel_size: Voxel size for downsampling (meters)
        max_correspondence_distance: Max distance for point correspondences
                                     (default: 3x voxel_size)
        init_transform: Initial transformation estimate (4x4 matrix)

    Returns:
        transform: 4x4 transformation matrix
        fitness: Alignment quality score (0-1, higher is better)
    """
    if max_correspondence_distance is None:
        max_correspondence_distance = voxel_size * 3

    if init_transform is None:
        init_transform = np.eye(4)

    # Downsample for efficiency
    source_down = source.voxel_down_sample(voxel_size)
    target_down = target.voxel_down_sample(voxel_size)

    # Estimate normals (required for GICP point-to-plane)
    radius = voxel_size * 2
    source_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
    )
    target_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
    )

    # Run GICP
    result = o3d.pipelines.registration.registration_generalized_icp(
        source_down,
        target_down,
        max_correspondence_distance,
        init_transform,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            relative_fitness=1e-6,
            relative_rmse=1e-6,
            max_iteration=50
        )
    )

    return result.transformation, result.fitness


def gicp_align_sequence(point_clouds: List[o3d.geometry.PointCloud],
                        voxel_size: float = 0.05,
                        frame_to_model: bool = True) -> Tuple[List[o3d.geometry.PointCloud], np.ndarray]:
    """
    Align a sequence of point clouds using GICP.

    Args:
        point_clouds: List of Open3D point clouds
        voxel_size: Voxel size for alignment
        frame_to_model: If True, align each frame to accumulated model (less drift)
                       If False, align frame-to-frame (faster)

    Returns:
        aligned_clouds: List of aligned point clouds
        trajectory: Nx3 array of camera positions
    """
    num_frames = len(point_clouds)
    trajectory = np.zeros((num_frames, 3))

    aligned_clouds = [point_clouds[0]]
    global_transform = np.eye(4)

    # For frame-to-model, maintain accumulated model
    if frame_to_model:
        accumulated_model = o3d.geometry.PointCloud(point_clouds[0])

    for i in range(1, num_frames):
        if frame_to_model:
            # Align to accumulated model (reduces drift)
            target = accumulated_model
        else:
            # Align to previous frame
            target = aligned_clouds[i - 1]

        # Compute alignment
        transform, fitness = gicp_align(
            point_clouds[i],
            target,
            voxel_size=voxel_size
        )

        if fitness < 0.3:
            print(f"  Warning: Frame {i} has low fitness ({fitness:.3f}), may be misaligned")

        # Update global transform
        global_transform = global_transform @ transform

        # Transform the point cloud
        aligned_pcd = o3d.geometry.PointCloud(point_clouds[i])
        aligned_pcd.transform(global_transform)
        aligned_clouds.append(aligned_pcd)

        # Update trajectory
        trajectory[i] = global_transform[:3, 3]

        # Update accumulated model
        if frame_to_model:
            accumulated_model += aligned_pcd
            # Downsample to prevent memory explosion
            if i % 10 == 0:
                accumulated_model = accumulated_model.voxel_down_sample(voxel_size)

        print(f"  Aligned frame {i}/{num_frames-1} (fitness: {fitness:.3f})")

    return aligned_clouds, trajectory


def merge_aligned_clouds(aligned_clouds: List[o3d.geometry.PointCloud],
                         voxel_size: float = 0.02,
                         remove_outliers: bool = True) -> o3d.geometry.PointCloud:
    """
    Merge aligned point clouds into a single unified point cloud.

    Args:
        aligned_clouds: List of aligned Open3D point clouds
        voxel_size: Voxel size for final downsampling
        remove_outliers: Whether to remove statistical outliers

    Returns:
        merged: Merged point cloud
    """
    # Concatenate all point clouds
    merged = o3d.geometry.PointCloud()
    for pcd in aligned_clouds:
        merged += pcd

    # Voxel downsampling
    merged = merged.voxel_down_sample(voxel_size)

    # Remove outliers
    if remove_outliers:
        merged, _ = merged.remove_statistical_outlier(
            nb_neighbors=20,
            std_ratio=2.0
        )

    print(f"Merged {len(aligned_clouds)} clouds into {len(merged.points)} points")
    return merged
```

---

## Step 6: Create Updated Pipeline

**File: `model/pipeline.py`** (new file)

```python
"""
Main reconstruction pipeline using Depth Anything v2 Metric + GICP.
"""

import av
import numpy as np
import open3d as o3d
from PIL import Image
from pathlib import Path
from typing import List, Tuple, Optional

from model.camera import CameraIntrinsics
from model.depth import MetricDepthEstimator
from model import utils
from model import alignment


class ReconstructionPipeline:
    """
    Video to 3D point cloud reconstruction pipeline.

    Uses:
    - Depth Anything v2 Metric Outdoor for depth estimation
    - GICP for point cloud alignment
    """

    def __init__(self,
                 intrinsics: CameraIntrinsics = None,
                 voxel_size: float = 0.05,
                 skip_frames: int = 5,
                 device: str = None):
        """
        Initialize the pipeline.

        Args:
            intrinsics: Camera intrinsics (auto-detected if None)
            voxel_size: Voxel size for alignment/downsampling (meters)
            skip_frames: Process every Nth frame
            device: Device for depth estimation ('cuda', 'cpu', or None for auto)
        """
        self.intrinsics = intrinsics
        self.voxel_size = voxel_size
        self.skip_frames = skip_frames

        # Initialize depth estimator
        self.depth_estimator = MetricDepthEstimator(device=device)

        # Storage
        self.point_clouds: List[o3d.geometry.PointCloud] = []
        self.frames: List[np.ndarray] = []
        self.depths: List[np.ndarray] = []

    def process_video(self, video_path: str,
                      max_frames: int = None,
                      save_intermediates: bool = True,
                      output_dir: str = "data") -> o3d.geometry.PointCloud:
        """
        Process video file into fused point cloud.

        Args:
            video_path: Path to video file
            max_frames: Maximum frames to process (None for all)
            save_intermediates: Save individual frames/depths/clouds
            output_dir: Directory for output files

        Returns:
            Merged point cloud
        """
        output_path = Path(output_dir)

        # Create output directories
        if save_intermediates:
            (output_path / "frames").mkdir(parents=True, exist_ok=True)
            (output_path / "depths").mkdir(parents=True, exist_ok=True)
            (output_path / "clouds").mkdir(parents=True, exist_ok=True)

        # Open video
        container = av.open(video_path)
        stream = container.streams.video[0]

        # Auto-detect intrinsics from video resolution
        if self.intrinsics is None:
            self.intrinsics = CameraIntrinsics.from_fov(
                stream.width, stream.height, fov_degrees=70
            )
            print(f"Auto-detected intrinsics for {stream.width}x{stream.height}")

        print(f"Processing video: {video_path}")
        print(f"  Resolution: {stream.width}x{stream.height}")
        print(f"  Skip frames: {self.skip_frames}")
        print(f"  Voxel size: {self.voxel_size}m")

        frame_idx = 0
        processed_count = 0

        for frame in container.decode(video=0):
            # Skip frames
            if frame_idx % self.skip_frames != 0:
                frame_idx += 1
                continue

            # Check max frames
            if max_frames and processed_count >= max_frames:
                break

            # Convert to RGB
            rgb = np.array(frame.to_image())

            # Estimate depth
            depth = self.depth_estimator.estimate(frame.to_image())

            # Generate point cloud
            pcd = utils.depth_to_pointcloud(
                rgb, depth, self.intrinsics,
                max_depth=100.0, min_depth=0.1
            )

            # Downsample individual cloud
            pcd = pcd.voxel_down_sample(self.voxel_size)

            # Store
            self.point_clouds.append(pcd)
            self.frames.append(rgb)
            self.depths.append(depth)

            # Save intermediates
            if save_intermediates:
                Image.fromarray(rgb).save(
                    output_path / f"frames/frame-{processed_count:04d}.jpg"
                )
                # Save depth as 16-bit PNG for precision
                depth_uint16 = (depth * 1000).astype(np.uint16)  # mm
                Image.fromarray(depth_uint16).save(
                    output_path / f"depths/depth-{processed_count:04d}.png"
                )
                o3d.io.write_point_cloud(
                    str(output_path / f"clouds/cloud-{processed_count:04d}.ply"),
                    pcd
                )

            processed_count += 1
            frame_idx += 1
            print(f"  Processed frame {processed_count} (video frame {frame_idx})")

        container.close()
        print(f"Extracted {processed_count} point clouds")

        # Align point clouds
        print("Aligning point clouds with GICP...")
        aligned_clouds, trajectory = alignment.gicp_align_sequence(
            self.point_clouds,
            voxel_size=self.voxel_size,
            frame_to_model=True  # Better for video (reduces drift)
        )

        # Save trajectory
        if save_intermediates:
            np.save(output_path / "clouds/trajectory.npy", trajectory)

        # Merge
        print("Merging aligned point clouds...")
        merged = alignment.merge_aligned_clouds(
            aligned_clouds,
            voxel_size=self.voxel_size / 2,  # Finer resolution for final
            remove_outliers=True
        )

        # Save merged cloud
        output_file = output_path / "clouds/merged.ply"
        o3d.io.write_point_cloud(str(output_file), merged)
        print(f"Saved merged point cloud to {output_file}")

        return merged

    def process_frames_directory(self, frames_dir: str,
                                  output_dir: str = "data") -> o3d.geometry.PointCloud:
        """
        Process pre-extracted frames from directory.

        Args:
            frames_dir: Directory containing frame images
            output_dir: Directory for output files

        Returns:
            Merged point cloud
        """
        frames_path = Path(frames_dir)
        output_path = Path(output_dir)

        # Find frame files
        frame_files = sorted(frames_path.glob("*.jpg")) + sorted(frames_path.glob("*.png"))

        if not frame_files:
            raise ValueError(f"No frame images found in {frames_dir}")

        print(f"Found {len(frame_files)} frames")

        # Create output directories
        (output_path / "depths").mkdir(parents=True, exist_ok=True)
        (output_path / "clouds").mkdir(parents=True, exist_ok=True)

        # Process frames
        for i, frame_file in enumerate(frame_files):
            if i % self.skip_frames != 0:
                continue

            # Load frame
            rgb = np.array(Image.open(frame_file).convert("RGB"))

            # Auto-detect intrinsics from first frame
            if self.intrinsics is None:
                h, w = rgb.shape[:2]
                self.intrinsics = CameraIntrinsics.from_fov(w, h, fov_degrees=70)

            # Estimate depth
            depth = self.depth_estimator.estimate(Image.open(frame_file))

            # Generate point cloud
            pcd = utils.depth_to_pointcloud(
                rgb, depth, self.intrinsics,
                max_depth=100.0, min_depth=0.1
            )
            pcd = pcd.voxel_down_sample(self.voxel_size)

            self.point_clouds.append(pcd)
            self.frames.append(rgb)
            self.depths.append(depth)

            print(f"  Processed {i+1}/{len(frame_files)}: {frame_file.name}")

        # Align and merge
        print("Aligning point clouds with GICP...")
        aligned_clouds, trajectory = alignment.gicp_align_sequence(
            self.point_clouds,
            voxel_size=self.voxel_size,
            frame_to_model=True
        )

        print("Merging aligned point clouds...")
        merged = alignment.merge_aligned_clouds(
            aligned_clouds,
            voxel_size=self.voxel_size / 2,
            remove_outliers=True
        )

        output_file = output_path / "clouds/merged.ply"
        o3d.io.write_point_cloud(str(output_file), merged)
        print(f"Saved merged point cloud to {output_file}")

        return merged
```

---

## Step 7: Update Main Entry Point

**File: `main.py`** - Replace contents:

```python
"""
recon-struct: 3D Point Cloud Generation from Video

Uses Depth Anything v2 Metric Outdoor for depth estimation
and GICP for point cloud alignment.
"""

import open3d as o3d
from argparse import ArgumentParser

from model.pipeline import ReconstructionPipeline
from model.camera import CameraIntrinsics


def main(args):
    # Setup camera intrinsics
    if args.fov:
        intrinsics = CameraIntrinsics.from_fov(1920, 1080, args.fov)
    else:
        intrinsics = None  # Auto-detect

    # Create pipeline
    pipeline = ReconstructionPipeline(
        intrinsics=intrinsics,
        voxel_size=args.voxel_size,
        skip_frames=args.skip_frames,
        device=args.device
    )

    # Process video or frames
    if args.video:
        merged = pipeline.process_video(
            args.video,
            max_frames=args.max_frames,
            save_intermediates=not args.no_save,
            output_dir=args.output_dir
        )
    elif args.frames_dir:
        merged = pipeline.process_frames_directory(
            args.frames_dir,
            output_dir=args.output_dir
        )
    else:
        # Default: process existing video
        merged = pipeline.process_video(
            './data/video (1080p).mp4',
            save_intermediates=not args.no_save,
            output_dir=args.output_dir
        )

    # Visualize
    if args.visualize:
        print("Visualizing merged point cloud...")
        o3d.visualization.draw_geometries([merged])


if __name__ == "__main__":
    parser = ArgumentParser(description="3D reconstruction from video using Depth Anything v2")

    # Input options
    parser.add_argument('--video', type=str, help='Path to video file')
    parser.add_argument('--frames-dir', type=str, help='Directory containing frame images')

    # Processing options
    parser.add_argument('--skip-frames', type=int, default=5,
                        help='Process every Nth frame (default: 5)')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='Maximum frames to process')
    parser.add_argument('--voxel-size', type=float, default=0.05,
                        help='Voxel size in meters (default: 0.05)')
    parser.add_argument('--fov', type=float, default=None,
                        help='Camera field of view in degrees (auto-detect if not set)')

    # Output options
    parser.add_argument('--output-dir', type=str, default='data',
                        help='Output directory (default: data)')
    parser.add_argument('--no-save', action='store_true',
                        help='Do not save intermediate files')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize result after processing')

    # Device options
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'cpu'],
                        help='Device for depth estimation (auto-detect if not set)')

    args = parser.parse_args()
    main(args)
```

---

## Step 8: Update Package Init

**File: `model/__init__.py`**

```python
from model import utils
from model import alignment
from model.camera import CameraIntrinsics
from model.depth import MetricDepthEstimator
from model.pipeline import ReconstructionPipeline

__all__ = [
    'utils',
    'alignment',
    'CameraIntrinsics',
    'MetricDepthEstimator',
    'ReconstructionPipeline'
]
```

---

## Usage Examples

### Process video file:
```bash
python main.py --video ./data/video.mp4 --visualize
```

### Process with custom settings:
```bash
python main.py --video ./data/video.mp4 \
    --skip-frames 10 \
    --voxel-size 0.03 \
    --fov 70 \
    --visualize
```

### Process pre-extracted frames:
```bash
python main.py --frames-dir ./data/frames --visualize
```

### Quick test (fewer frames):
```bash
python main.py --video ./data/video.mp4 --max-frames 20 --visualize
```

---

## Tuning Guide

| Parameter | Description | Recommended Range |
|-----------|-------------|-------------------|
| `--skip-frames` | Frame interval (higher = faster, less detail) | 5-15 for 30fps video |
| `--voxel-size` | Point density (lower = more detail, more memory) | 0.02-0.1 meters |
| `--fov` | Camera field of view | 60-90 degrees (70 typical) |
| `--max-frames` | Limit processing for testing | 10-50 for quick tests |

---

## Troubleshooting

### Poor alignment / drift
- Reduce `--skip-frames` to get more frame overlap
- Ensure camera has enough texture in scene
- Try different `--voxel-size` values

### Out of memory
- Increase `--skip-frames`
- Increase `--voxel-size`
- Use `--max-frames` to limit processing

### Slow processing
- Use `--device cuda` if GPU available
- Increase `--skip-frames`
- Increase `--voxel-size`

### Noisy point cloud
- The pipeline includes outlier removal, but you can adjust in `merge_aligned_clouds()`
- Try post-processing with additional filtering

---

## File Structure After Implementation

```
tracker/
├── main.py                    # Updated entry point
├── requirements.txt           # Updated dependencies
├── model/
│   ├── __init__.py           # Updated exports
│   ├── utils.py              # Updated with new depth_to_pointcloud
│   ├── alignment.py          # Updated with GICP functions
│   ├── camera.py             # NEW: Camera intrinsics
│   ├── depth.py              # NEW: Metric depth estimator
│   └── pipeline.py           # NEW: Main pipeline class
├── data/
│   ├── frames/
│   ├── depths/
│   ├── clouds/
│   └── video.mp4
└── docs/
    └── IMPLEMENTATION_GUIDE.md
```

---

## References

- Wu, J., & Zhang, M. (2024). A Review of Point Cloud Alignment Methods and Their Applications. *Academic Journal of Science and Technology*, 11(2), 61-67.
- GICP: Segal, A., Haehnel, D., & Thrun, S. (2009). Generalized-ICP. *Robotics: Science and Systems*.
- Depth Anything v2: https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf
