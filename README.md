# recon-struct

3D Dataset Generation Tool for ML Training.

A tool for generating aligned 3D point cloud datasets from video or image sequences. Uses depth estimation and ICP (Iterative Closest Point) alignment to create unified 3D reconstructions suitable for machine learning training.

## Features

- Extract depth maps from video using state-of-the-art depth estimation models (Depth Anything)
- Generate point clouds from RGB-D data
- Align sequential point clouds using ICP algorithm
- Merge aligned point clouds into a single coherent 3D model
- Export point clouds in PLY format

## Installation

**Note:** Open3D requires Python 3.8-3.12. Python 3.13+ is not yet supported.

```bash
# Create virtual environment with Python 3.12 or earlier
python3.12 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### From Pre-extracted Frames

If you have pre-extracted frames and depth maps in the `data/` directory:

```bash
python main.py
```

### From Video File

To process a video file and extract frames automatically:

```bash
python main.py --parse_video
```

### Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--parse_video` | False | Parse video file instead of loading pre-extracted frames |
| `--voxel_size` | 0.05 | Voxel size for downsampling the merged point cloud |
| `--visualize` | False | Visualize the merged point cloud after processing |

## Data Structure

```
data/
├── frames/          # RGB frames (frame-XXXX.jpg)
├── depths/          # Depth maps (depth-XXXX.jpg)
├── clouds/          # Point clouds (cloud-XXXX.ply, aligned-XXXX.ply)
│   └── merged.ply   # Final merged point cloud
└── video.mp4        # Source video (optional)
```

## Pipeline

1. **Frame Extraction**: Extract RGB frames from video
2. **Depth Estimation**: Generate depth maps using Depth Anything model
3. **Point Cloud Generation**: Create 3D point clouds from RGB-D pairs
4. **ICP Alignment**: Align sequential point clouds using iterative closest point
5. **Merging**: Combine all aligned point clouds into a single model
6. **Post-processing**: Voxel downsampling and outlier removal

## Requirements

- Python 3.8+
- PyTorch
- Open3D
- Transformers (Hugging Face)
- NumPy
- Pillow
- PyAV
