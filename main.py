from transformers import pipeline
from PIL import Image

import open3d as o3d

from argparse import ArgumentParser
from model import utils
from model import alignment


def main(hparams):
    print("Loading point cloud data...")

    if hparams.parse_video:
        images, depths, pcds = utils.extract_frames(
            './data/video (1080p).mp4',
            "LiheYoung/depth-anything-large-hf"
        )
    else:
        images, depths, pcds = utils.fetch_frames()

    print(f"Loaded {len(pcds)} frames")

    # Align all point clouds using ICP
    print("Aligning point clouds...")
    aligned_pcds = alignment.icp(pcds)

    # Merge aligned point clouds into a single point cloud
    print("Merging point clouds...")
    merged_pc = alignment.merge_point_clouds(aligned_pcds, voxel_size=hparams.voxel_size)

    # Save the merged point cloud
    output_path = 'data/clouds/merged'
    utils.save_pc(merged_pc, output_path)
    print(f"Saved merged point cloud to {output_path}.ply")

    # Optionally visualize the result
    if hparams.visualize:
        print("Visualizing merged point cloud...")
        pc = utils.np_to_pc(merged_pc)
        o3d.visualization.draw_geometries([pc])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--accelerator', default='gpu')
    parser.add_argument('--devices', default=1)
    parser.add_argument('--parse_video', action='store_true', help='Parse video file instead of loading pre-extracted frames')
    parser.add_argument('--voxel_size', type=float, default=0.05, help='Voxel size for downsampling merged point cloud')
    parser.add_argument('--visualize', action='store_true', help='Visualize the merged point cloud')
    args = parser.parse_args()
    main(args)
