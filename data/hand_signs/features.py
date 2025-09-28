from typing import List, Tuple
import math


def _bbox_size(points: List[Tuple[float, float, float]]) -> float:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def landmarks_to_features(landmarks: List[Tuple[float, float, float]]) -> List[float]:
    """Convert 21 hand landmarks to a compact, scale/translation-normalized feature vector.

    - Translate so wrist (0) is origin
    - Normalize by bounding box size
    - Return x,y for all points (z dropped for simplicity), plus simple distances
    """
    if not landmarks or len(landmarks) < 21:
        return []

    wrist = landmarks[0]
    size = _bbox_size(landmarks) or 1e-6

    feats: List[float] = []
    for (x, y, _z) in landmarks:
        feats.append((x - wrist[0]) / size)
        feats.append((y - wrist[1]) / size)

    # Add fingertip-to-wrist distances (normalized)
    tip_idxs = [4, 8, 12, 16, 20]
    for idx in tip_idxs:
        dx = landmarks[idx][0] - wrist[0]
        dy = landmarks[idx][1] - wrist[1]
        feats.append(math.hypot(dx, dy) / size)

    return feats