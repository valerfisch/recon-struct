import av

import numpy as np
import open3d as o3d

from transformers import pipeline
from PIL import Image

def extract_frames(path: str, model: str, frame_range=25, save_generated=True, pc_size=10000):
    container = av.open(path)
    pipe = pipeline(task="depth-estimation", model=model)
    
    images, depths, pcds = np.zeros((frame_range, 1080, 1920, 3)), np.zeros((frame_range, 1080, 1920)), np.zeros((frame_range, 20736, 3))
    
    for index, frame in enumerate(container.decode(video=0)):
        if index > frame_range: break
        
        image = frame.to_image()
        depth = pipe(f'./data/frames/frame-{index:04d}.jpg')['depth'] # type: ignore
        pcd = []
        
        # depth with camera awareness
        # ===========================
        # rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(image)), o3d.geometry.Image(np.ascontiguousarray(depth)), convert_rgb_to_intensity = False)
        # pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, o3d.camera.PinholeCameraIntrinsic( 1920, 1080, 302, 302, 1920 / 2, 1080 / 2))
        # # flip the orientation, so it looks upright, not upside-down
        # pcd.transform([[1,0,0,0],[0,-1,0,0],[0,0,-1,0],[0,0,0,1]])
        
        # pcd = pc_to_np(pcd)
        
        # TODO: DOWNSAMPLE DEPTH IMAGE instead of simply only using every tenth step
        
        d = np.ascontiguousarray(depth)
        
        for y in range(192):
            for x in range(108):
                if d[x*10][y*10] > 50:
                    pcd.append(np.array([y, x, d[x*10][y*10]]))
                    print(pcd[-1])
       
        pcd = np.array(pcd)         
        
        if save_generated: save(index, image, depth, pcd)
        
        images[index-1] = image
        depths[index-1] = depth
        
        points = min(pcds.shape[1], pcd.shape[0])
        pcds[index-1][:points] = pcd[:points]
        
    pcds = pcds[:, np.random.choice(pcd.shape[0], pc_size, replace=False)]
    return images, depths, pcds

def depth_to_pointcloud(depth, downsample_factor=10, brightness_threshold=0.3):
    """
    Convert a depth image to a point cloud with brightness masking.

    Args:
        depth: depth image as numpy array
        downsample_factor: factor to downsample the depth image
        brightness_threshold: minimum brightness (0-1) to include pixel (default 0.5 = 50%)

    Returns:
        pcd: point cloud as numpy array (N, 3)
    """
    d = np.ascontiguousarray(depth)
    h, w = d.shape[:2]

    # Calculate brightness threshold for 8-bit images (0-255)
    min_brightness = brightness_threshold * 255

    points = []
    for y in range(0, w, downsample_factor):
        for x in range(0, h, downsample_factor):
            if d[x][y] >= min_brightness:
                points.append(np.array([y, x, d[x][y]]))

    return np.array(points) if points else np.zeros((0, 3))


def fetch_frames(frame_range=25, pc_size=15000):
    """
    Load frames, depth maps, and point clouds from disk.
    If point cloud files don't exist, generate them from depth images.
    """
    images, depths, pcds = np.zeros((frame_range, 1080, 1920, 3)), np.zeros((frame_range, 1080, 1920)), np.zeros((frame_range, 2073600, 3))

    for frame_index in range(frame_range):
        image = np.asarray(Image.open(f'data/frames/frame-{frame_index:04d}.jpg'))
        depth = np.asarray(Image.open(f'data/depths/depth-{frame_index:04d}.jpg'))

        cloud_path = f'data/clouds/cloud-{frame_index:04d}.ply'
        pcd_o3d = o3d.io.read_point_cloud(cloud_path)
        pcd = pc_to_np(pcd_o3d)

        # If point cloud is empty (file didn't exist or was empty), generate from depth
        if len(pcd) == 0:
            print(f"Generating point cloud for frame {frame_index}...")
            pcd = depth_to_pointcloud(depth)
            if len(pcd) > 0:
                save_pc(pcd, f'data/clouds/cloud-{frame_index:04d}')

        images[frame_index] = image
        depths[frame_index] = depth

        if len(pcd) > 0:
            points = min(pcds.shape[1], pcd.shape[0])
            pcds[frame_index][:points] = pcd[:points]

    # Sample points from all point clouds
    valid_points = pcds[pcds.sum(axis=2) != 0].reshape(-1, 3)
    if len(valid_points) > pc_size:
        pcds = pcds[:, np.random.choice(pcds.shape[1], pc_size, replace=False)]
    else:
        pcds = pcds[:, :pc_size]

    return images, depths, pcds

def save(index, image, depth, pcd):
    if type(index) is str:
        index = int(index)
        
    image.save(f'data/frames/frame-{index:04d}.jpg')
    depth.save(f'data/depths/depth-{index:04d}.jpg')
    
    pcd = np_to_pc(pcd)
    o3d.io.write_point_cloud(f'data/clouds/cloud-{index:04d}.ply', pcd, format='auto', write_ascii=False, compressed=False, print_progress=True)

def pc_to_np(pc):
    return np.asarray(pc.points)

def np_to_pc(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    return pcd

def save_pc(pc, filename):
    pc = np_to_pc(pc)
    o3d.io.write_point_cloud(f'{filename}.ply', pc, format='auto', write_ascii=False, compressed=False, print_progress=True)