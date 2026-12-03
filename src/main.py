import cv2
import open3d as o3d
from pathlib import Path

from calibration import load_calibration
from carving import carve, silhouette
from features import detect_features
from reconstruction import load_reconstruction, camera_center
from viewer import color_mesh, point_colors, show_cloud, show_mesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"

# show the sparse cloud and cameras before the mesh, for checking the poses
SHOW_SPARSE = False

def main():
    calibration_path = PROJECT_ROOT / "images" / "calibration_images"
    object_path = PROJECT_ROOT / "images" / "controller"

    K, dist = load_calibration(calibration_path, RESULTS / "calibration.npz")

    features = detect_features(object_path)

    rec = load_reconstruction(features, K, dist, RESULTS / "reconstruction.npz")
    print(f'{len(rec.poses)} / {len(features)} views registered, {len(rec.points)} points')

    if SHOW_SPARSE:
        show_cloud(rec.points, point_colors(features, rec.origins),
                   [camera_center(*rec.poses[v]) for v in sorted(rec.poses)])

    images = {v: cv2.imread(str(features[v].path)) for v in rec.poses}
    silhouettes = {v: silhouette(img) for v, img in images.items()}
    skipped = [features[v].path.name for v, s in silhouettes.items() if s is None]
    if skipped:
        print('no usable silhouette:', ', '.join(skipped))

    mesh = carve(rec, silhouettes, K, dist, image_width=images[0].shape[1])
    color_mesh(mesh, features, rec.poses, K, dist)

    o3d.io.write_triangle_mesh(str(RESULTS / "controller.ply"), mesh)
    show_mesh(mesh)

if __name__ == "__main__":
    main()
