"""Estimate a reset camera displacement from the high-contrast tape intersections."""
import cv2
import numpy as np


def template(rgb):
    rgb = cv2.resize(np.asarray(rgb), (320, 240), interpolation=cv2.INTER_AREA)
    light = rgb.max(axis=2)
    low, high = np.percentile(light, [10, 80])
    return np.uint8(np.clip((light.astype(float)-low) * 255 / max(1., high-low), 0, 255))


def track_board(reference, rgb):
    current = template(rgb)
    mask = np.zeros_like(reference)
    # Sample the two horizontal tape strips in the nominal image. The cube is
    # randomized inside the center cell and must not serve as a camera landmark.
    mask[31:72, 16:312] = 255
    mask[146:175, 16:312] = 255
    corners = cv2.goodFeaturesToTrack(reference, 48, .02, 6, mask=mask)
    points, valid, _ = cv2.calcOpticalFlowPyrLK(reference, current, corners, None, winSize=(19,19), maxLevel=3)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, reference, points, None, winSize=(19,19), maxLevel=3)
    keep = valid.ravel().astype(bool) & back_ok.ravel().astype(bool)
    keep &= np.linalg.norm(back[:,0] - corners[:,0], axis=1) < 1.5
    if keep.sum() < 7:
        return np.eye(3)
    if np.median(np.linalg.norm(points[keep, 0] - corners[keep, 0], axis=1)) < .7:
        return np.eye(3)
    matrix, inliers = cv2.findHomography(points[keep], corners[keep], cv2.RANSAC, 2.)
    if matrix is None or inliers.sum() < 7 or not np.isfinite(matrix).all():
        return np.eye(3)
    return matrix


def correction_features(pixel_features, matrix):
    # The local motion of the plane includes translation, scale and rotation.
    # Predict the remaining parallax at the height of the upper cube.
    pixel = pixel_features[1:3] * 60 + [160., 120.]
    probes = np.array([pixel, [100.,60.], [225.,60.], [100.,155.], [225.,155.]])
    mapped = cv2.perspectiveTransform(probes.reshape(-1,1,2), matrix)[:,0]
    motion = np.clip((mapped - probes) / 20., -3., 3.)
    return (motion.ravel()[:,None] * pixel_features[None,:6]).ravel()
