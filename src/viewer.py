import cv2
import numpy as np
import open3d as o3d
from pathlib import Path

from reconstruction import keypoint_xy

def colors_at(path: Path, xy):
    ''' RGB in 0..1 of the image pixels at each (x, y) '''
    img = cv2.imread(str(path))
    x, y = np.round(xy).astype(int).T
    return img[y, x, ::-1] / 255.0

def point_colors(features, origins):
    ''' each point takes the colour of the keypoint it was first triangulated from '''
    colors = np.zeros((len(origins), 3))
    for view in {v for v, _ in origins}:
        rows = [n for n, (v, _) in enumerate(origins) if v == view]
        kps = [origins[n][1] for n in rows]
        colors[rows] = colors_at(features[view].path, keypoint_xy(features[view], kps))
    return colors

def color_mesh(mesh, features, poses, K, dist):
    ''' each vertex takes its colour from the registered view that faces it most directly,
        ignoring occlusion '''
    verts, normals = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    views = sorted(poses)

    facing = []
    for v in views:
        R, t = poses[v]
        to_cam = (-R.T @ t) - verts
        facing.append(np.sum(normals * to_cam, 1) / np.linalg.norm(to_cam, axis=1))
    best = np.array(views)[np.argmax(facing, axis=0)]

    colors = np.zeros_like(verts)
    for v in set(best.tolist()):
        rows = best == v
        R, t = poses[v]
        uv, _ = cv2.projectPoints(verts[rows], cv2.Rodrigues(R)[0], t, K, dist)
        img = cv2.imread(str(features[v].path))
        x = np.clip(np.round(uv[:, 0, 0]).astype(int), 0, img.shape[1] - 1)
        y = np.clip(np.round(uv[:, 0, 1]).astype(int), 0, img.shape[0] - 1)
        colors[rows] = img[y, x, ::-1] / 255.0
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

def show_mesh(mesh, title='controller'):
    o3d.visualization.draw_geometries([mesh], window_name=title, mesh_show_back_face=True)

def show_cloud(points, colors, cameras=(), title='sparse cloud'):
    ''' the cloud, plus a red sphere at each camera centre '''
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.colors = o3d.utility.Vector3dVector(colors)

    # a few stray points far away would make the viewer zoom out until the cloud is a speck
    cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    radius = 0.01 * np.linalg.norm(np.ptp(np.asarray(cloud.points), axis=0))
    spheres = []
    for c in cameras:
        s = o3d.geometry.TriangleMesh.create_sphere(radius).translate(c)
        s.paint_uniform_color((1, 0, 0))
        spheres.append(s)

    o3d.visualization.draw_geometries([cloud, *spheres], window_name=title)
