import numpy as np
import open3d as o3d

from model import utils


def icp(pcds):
    """
    Align all point clouds using ICP algorithm.
    Each point cloud is aligned to the previous one, accumulating transformations.

    Args:
        pcds: numpy array of shape (N, num_points, 3) containing N point clouds

    Returns:
        aligned_pcds: list of aligned point clouds as numpy arrays
    """
    num_frames = pcds.shape[0]
    trajectory = np.zeros((num_frames, 3))
    trajectory[0] = np.array([0, 0, 0])  # Starting position

    aligned_pcds = [pcds[0].copy()]  # First point cloud is the reference
    accumulated_transform = np.eye(4)

    for i in range(1, num_frames):
        # Align current frame to the previous aligned frame
        transform = icp_alg(aligned_pcds[i-1], pcds[i])

        # Apply transformation to current point cloud
        transformed = utils.pc_to_np(utils.np_to_pc(pcds[i]).transform(transform))
        aligned_pcds.append(transformed)

        # Track trajectory
        accumulated_transform = accumulated_transform @ transform
        trajectory[i] = accumulated_transform[:3, 3]

        utils.save_pc(transformed, f'data/clouds/aligned-{i:04d}')
        print(f"Aligned frame {i}/{num_frames-1}")

    print("Trajectory:", trajectory)
    utils.save_pc(trajectory, 'data/clouds/trajectory')

    return aligned_pcds


def merge_point_clouds(aligned_pcds, voxel_size=0.05):
    """
    Merge all aligned point clouds into a single point cloud.

    Args:
        aligned_pcds: list of aligned point clouds as numpy arrays
        voxel_size: voxel size for downsampling (set to None to skip)

    Returns:
        merged: merged point cloud as numpy array
    """
    # Concatenate all points
    all_points = np.vstack(aligned_pcds)

    # Convert to Open3D point cloud for processing
    merged_pc = utils.np_to_pc(all_points)

    # Downsample to remove redundant points
    if voxel_size is not None:
        merged_pc = merged_pc.voxel_down_sample(voxel_size)

    # Remove statistical outliers
    merged_pc, _ = merged_pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    merged = utils.pc_to_np(merged_pc)
    print(f"Merged {len(aligned_pcds)} point clouds into {len(merged)} points")

    return merged


def find_nearest_neighbors(src, tar, k=1):
    """
    Find nearest neighbors in src for each point in tar.

    Args:
        src: source point cloud (Open3D PointCloud)
        tar: target points (numpy array)
        k: number of neighbors

    Returns:
        points: nearest neighbor points from src
    """
    tar_pc = utils.np_to_pc(tar)
    pc_tree = o3d.geometry.KDTreeFlann(src)

    points = []
    for p in tar_pc.points:
        [_, idx, _] = pc_tree.search_knn_vector_3d(p, k)
        points.append(src.points[idx[0]])

    return np.asarray(points)


def icp_alg(src, tar, max_iterations=50):
    """
    Iterative Closest Point algorithm for point cloud alignment.

    Args:
        src: source point cloud (numpy array) - reference
        tar: target point cloud (numpy array) - to be aligned
        max_iterations: maximum number of iterations

    Returns:
        transform_matrix: 4x4 transformation matrix
    """
    src_pc = utils.np_to_pc(src)

    # Start with identity transform (no initial rotation/translation)
    transform_matrix = np.eye(4)

    prev_cost = float('inf')

    for iteration in range(max_iterations):
        points_new = find_nearest_neighbors(src_pc, tar)

        src_center = np.mean(points_new, axis=0)
        tar_center = np.mean(tar, axis=0)

        # Center the point clouds
        src_centered = points_new - src_center
        tar_centered = tar - tar_center

        # Compute covariance matrix
        cov_mat = tar_centered.T @ src_centered

        # SVD to find rotation
        U, _, Vt = np.linalg.svd(cov_mat)
        R = U @ Vt

        # Ensure proper rotation (det = 1, not -1)
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = U @ Vt

        # Compute translation
        t = tar_center - R @ src_center

        # Compute cost (alignment error)
        curr_cost = np.linalg.norm(tar_centered - (R @ src_centered.T).T)

        if abs(prev_cost - curr_cost) < 1e-6:
            break

        prev_cost = curr_cost

        # Build transformation matrix
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = R
        transform_matrix[:3, 3] = t

        # Update source point cloud
        src_pc = src_pc.transform(transform_matrix)

    print(f"ICP converged in {iteration+1} iterations, cost: {curr_cost:.6f}")
    return transform_matrix
