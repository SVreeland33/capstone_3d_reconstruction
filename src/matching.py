import cv2
import numpy as np

from features import ImageFeatures

# Lowe's ratio test, keep a match only if it is clearly better than the runner up
MATCH_RATIO = 0.75

def match_features(a: ImageFeatures, b: ImageFeatures, ratio=MATCH_RATIO):
    ''' (N, 2) keypoint indices, column 0 into a, column 1 into b '''
    pairs = cv2.BFMatcher().knnMatch(a.descriptors, b.descriptors, k=2)
    good = [(m.queryIdx, m.trainIdx) for m, n in (p for p in pairs if len(p) == 2)
            if m.distance < ratio * n.distance]
    return np.array(good, int).reshape(-1, 2)
