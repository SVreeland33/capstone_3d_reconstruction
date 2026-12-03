import cv2
import numpy as np
import open3d as o3d
from skimage.measure import marching_cubes

from reconstruction import Reconstruction

# silhouettes are found on images shrunk to this width, full size only adds noise
SIL_WIDTH = 375
# grey levels above the floor's median that count as white plastic
BRIGHT = 45
# below this fraction of the floor's median counts as black plastic, the shadow is lighter
DARK = 0.45
# voxels along the longest side of the carving box
VOXELS = 128
# sparse points closer than this to the floor plane count as floor
FLOOR_DIST = 0.02

def silhouette(img):
    ''' controller mask at SIL_WIDTH, or None when it touches the image edge, which the
        controller never does, so the mask has leaked into floor glare '''
    small = cv2.resize(img, (SIL_WIDTH, SIL_WIDTH * img.shape[0] // img.shape[1]),
                       interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
    floor = np.median(g)
    m = ((g > floor + BRIGHT) | (g < DARK * floor)).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=3)

    # the controller is always near the middle of the photo, glare and clutter are not
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(m)
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.005 * m.size]
    if not big:
        return None
    middle = np.array(m.shape[::-1]) / 2
    best = min(big, key=lambda i: np.linalg.norm(centroids[i] - middle))
    m = (labels == best).astype(np.uint8) * 255

    if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any():
        return None

    # fill holes, such as the gap between the grips seen from above
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(m), contours, -1, 255, -1)

def floor_frame(points, cameras):
    ''' a point on the floor, and rows u, v, n where n is the floor normal toward the cameras '''
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    plane, _ = cloud.segment_plane(FLOOR_DIST, 3, 2000)
    n, d = np.array(plane[:3]), plane[3]
    s = np.linalg.norm(n)
    n, d = n / s, d / s
    if np.median(cameras @ n + d) < 0:
        n, d = -n, -d
    u = np.cross(n, [1, 0, 0])
    u /= np.linalg.norm(u)
    return -d * n, np.array([u, np.cross(n, u), n])

def project(world, pose, K, dist):
    ''' pixel positions, and which points are in front of the camera '''
    R, t = pose
    uv, _ = cv2.projectPoints(world, cv2.Rodrigues(R)[0], t, K, dist)
    return uv.reshape(-1, 2), (world @ R.T + t)[:, 2] > 0

def inside(mask, uv, front):
    ''' points that land on the mask, and points that land off the image or behind the camera '''
    h, w = mask.shape
    # points behind the camera can project to nan or infinity
    x, y = np.round(np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1).clip(-1, 1e6)).astype(int).T
    on_image = front & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hit = np.zeros(len(uv), bool)
    hit[on_image] = mask[y[on_image], x[on_image]] > 0
    return hit, ~on_image

def carve(rec: Reconstruction, silhouettes, K, dist, image_width):
    ''' visual hull of the controller as an Open3D mesh, its base on the floor plane '''
    views = [v for v in rec.poses if silhouettes.get(v) is not None]
    cameras = np.array([-R.T @ t for R, t in rec.poses.values()])
    origin, axes = floor_frame(rec.points, cameras)

    # K for the shrunken silhouette images, distortion works in normalised coordinates so it stays
    scale = SIL_WIDTH / image_width
    Ks = K * scale
    Ks[2, 2] = 1

    # the box around the sparse points that stand off the floor and land on at least 2 silhouettes
    local = (rec.points - origin) @ axes.T
    hits = np.zeros(len(local), int)
    for v in views:
        hit, _ = inside(silhouettes[v], *project(rec.points, rec.poses[v], Ks, dist))
        hits += hit
    on_object = (hits >= 2) & (local[:, 2] > FLOOR_DIST)
    lo, hi = local[on_object].min(0), local[on_object].max(0)
    pad = 0.1 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    lo[2] = 0

    def carve_box(lo, hi):
        ''' a voxel survives only if every view that sees it sees it on the silhouette '''
        step = (hi - lo).max() / VOXELS
        shape = np.ceil((hi - lo) / step).astype(int)
        idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing='ij'), -1).reshape(-1, 3)
        world = origin + (lo + (idx + 0.5) * step) @ axes

        keep = np.ones(len(world), bool)
        for v in views:
            hit, unseen = inside(silhouettes[v], *project(world, rec.poses[v], Ks, dist))
            keep &= hit | unseen
        return keep.reshape(shape), step

    # the sparse box is loose, so carve once to find the hull, then again in a box that fits it
    volume, step = carve_box(lo, hi)
    filled = np.argwhere(volume)
    lo, hi = lo + (filled.min(0) - 1) * step, lo + (filled.max(0) + 2) * step
    lo[2] = 0
    volume, step = carve_box(lo, hi)
    volume = volume.astype(np.float32)
    print(f'carved {len(views)} views, {list(volume.shape)} voxels, {int(volume.sum())} kept')

    # zero border so the surface closes where the hull meets the box
    verts, faces, _, _ = marching_cubes(np.pad(volume, 1), 0.5)
    verts = origin + (lo + (verts - 0.5) * step) @ axes

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts),
                                     o3d.utility.Vector3iVector(faces[:, ::-1]))
    mesh = mesh.filter_smooth_taubin(10)
    mesh.compute_vertex_normals()
    return mesh
