import cv2
import numpy as np
from typing import NamedTuple

from features import ImageFeatures
from matching import match_features

# a view needs this many matches to known 3D points before PnP is trusted
MIN_PNP = 30
# how far, in pixels, a 3D point may project from its keypoint and still count as a fit
MAX_REPROJ = 4.0
# smallest angle between the two viewing rays for a triangulated point to be kept
MIN_ANGLE_DEG = 2.0

class Reconstruction(NamedTuple):
    poses: dict         # view index -> (R, t), registered views only, view 0 is the world frame
    points: np.ndarray  # (N, 3) the sparse cloud
    origins: list       # (view index, keypoint index) each point was first triangulated from

def keypoint_xy(features: ImageFeatures, indices):
    return np.float64([features.keypoints[i].pt for i in indices]).reshape(-1, 2)

def undistort(pts, K, dist):
    ''' remove lens distortion, the result stays in pixels '''
    return cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)

def camera_center(R, t):
    return -R.T @ t

def two_view(x0, x1, K):
    ''' pose of the second camera relative to the first, and which matches fit it '''
    # RANSAC on the essential matrix is the only outlier rejection
    E, mask = cv2.findEssentialMat(x0, x1, K, cv2.RANSAC, 0.999, 1.0)
    _, R, t, mask = cv2.recoverPose(E, x0, x1, K, mask=mask)
    return R, t.ravel(), mask.ravel() > 0

def triangulate(K, pose_a, pose_b, xa, xb):
    ''' 3D points, and which of them are in front of both cameras, reproject within MAX_REPROJ,
        and are seen from directions at least MIN_ANGLE_DEG apart '''
    P = [K @ np.hstack([R, t.reshape(3, 1)]) for R, t in (pose_a, pose_b)]
    Xh = cv2.triangulatePoints(P[0], P[1], xa.T, xb.T)
    X = (Xh[:3] / Xh[3]).T

    good = np.ones(len(X), bool)
    for (R, t), x in ((pose_a, xa), (pose_b, xb)):
        p = X @ R.T + t
        uv = p[:, :2] / p[:, 2:3] @ K[:2, :2].T + K[:2, 2]
        good &= (p[:, 2] > 0) & (np.linalg.norm(uv - x, axis=1) < MAX_REPROJ)

    # rays that are nearly parallel leave the depth almost undetermined
    ra, rb = X - camera_center(*pose_a), X - camera_center(*pose_b)
    cos = np.sum(ra * rb, axis=1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1))
    good &= np.degrees(np.arccos(np.clip(cos, -1, 1))) >= MIN_ANGLE_DEG
    return X, good

def load_reconstruction(features, K, dist, cache):
    ''' the reconstruction from cache, registering the views only if cache doesn't exist yet '''
    if cache.exists():
        saved = np.load(cache)
        poses = {int(v): (R, t) for v, R, t in zip(saved['views'], saved['R'], saved['t'])}
        return Reconstruction(poses, saved['points'], [tuple(o) for o in saved['origins'].tolist()])

    rec = register_views(features, K, dist)
    views = sorted(rec.poses)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, views=views, R=[rec.poses[v][0] for v in views], t=[rec.poses[v][1] for v in views],
             points=rec.points, origins=np.array(rec.origins))
    return rec

def register_views(features, K, dist):
    ''' start from the first two views, then keep registering the view that sees the most
        known points, matched against every registered view '''
    xy = [undistort(keypoint_xy(f, range(len(f.keypoints))), K, dist) for f in features]
    point_of = [{} for _ in features]   # per view, keypoint index -> point index
    points, origins = [], []
    cache = {}

    def matches_between(a, b):
        if (a, b) not in cache:
            cache[a, b] = match_features(features[a], features[b])
        return cache[a, b]

    def add_points(a, b, matches):
        ''' triangulate the matches where neither keypoint has a point yet '''
        fresh = np.array([ka not in point_of[a] and kb not in point_of[b] for ka, kb in matches], bool)
        matches = matches[fresh.reshape(-1)]
        X, good = triangulate(K, poses[a], poses[b], xy[a][matches[:, 0]], xy[b][matches[:, 1]])
        for (ka, kb), p in zip(matches[good], X[good]):
            point_of[a][ka] = point_of[b][kb] = len(points)
            points.append(p)
            origins.append((a, ka))
        return int(good.sum())

    def known_points(v):
        ''' keypoint of v -> point index, through v's matches with every registered view '''
        found = {}
        for r in poses:
            for kr, kv in matches_between(r, v):
                if kr in point_of[r]:
                    found.setdefault(kv, point_of[r][kr])
        return found

    matches = matches_between(0, 1)
    R, t, inl = two_view(xy[0][matches[:, 0]], xy[1][matches[:, 1]], K)
    poses = {0: (np.eye(3), np.zeros(3)), 1: (R, t)}
    print(f'{features[0].path.name} + {features[1].path.name}: {len(matches)} matches, '
          f'{inl.sum()} inliers, {add_points(0, 1, matches[inl])} points')

    failed = set()
    while todo := [v for v in range(len(features)) if v not in poses and v not in failed]:
        found = {v: known_points(v) for v in todo}
        v = max(todo, key=lambda v: len(found[v]))
        name = features[v].path.name

        if len(found[v]) < MIN_PNP:
            print(f'stopping, best remaining view {name} sees only {len(found[v])} known points')
            break

        kv = np.array(list(found[v]))
        X = np.array([points[found[v][k]] for k in kv])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, xy[v][kv], K, None, iterationsCount=300,
                                                 reprojectionError=MAX_REPROJ, confidence=0.999)
        if not ok or inl is None or len(inl) < MIN_PNP:
            print(f'{name}: {len(kv)} known points, {0 if inl is None else len(inl)} PnP inliers, unregistered')
            failed.add(v)
            continue

        poses[v] = (cv2.Rodrigues(rvec)[0], tvec.ravel())
        for k in kv[inl.ravel()]:
            point_of[v][k] = found[v][k]

        # triangulate against the registered views it shares the most matches with first
        others = sorted((r for r in poses if r != v), key=lambda r: -len(matches_between(r, v)))
        new = sum(add_points(r, v, matches_between(r, v)) for r in others)
        print(f'{name}: {len(kv)} known points, {len(inl)} PnP inliers, {new} new points')

    unregistered = [features[v].path.name for v in range(len(features)) if v not in poses]
    if unregistered:
        print('unregistered:', ', '.join(unregistered))

    return Reconstruction(poses, np.array(points), origins)
