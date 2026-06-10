"""
Stage 4 – Image Segmentation into Depth Layers
================================================
Strategy: use the normalised depth map (float [0,1]) to divide
pixels into three semantic depth regions:
    • Foreground  (depth ≥ fg_thresh)
    • Midground   (mid_thresh ≤ depth < fg_thresh)
    • Background  (depth < mid_thresh)

Two methods are provided and compared:
  A) Threshold-based  – simple, fast, deterministic
  B) K-Means on depth + colour features – more natural boundaries

Returns
-------
seg_masks : dict  {'foreground': mask, 'midground': mask, 'background': mask}
            each mask is bool/uint8 (H, W)
seg_vis   : np.ndarray (H, W, 3) uint8 – false-colour visualisation
"""

import cv2
import numpy as np


# ── Layer thresholds (tweak for different scenes) ────────────────────
FG_THRESH  = 0.65   # depth ≥ this  → foreground
MID_THRESH = 0.35   # depth ≥ this  → midground  (else background)


def _threshold_segment(depth_map: np.ndarray) -> dict:
    """Simple depth-threshold segmentation."""
    fg_mask  = (depth_map >= FG_THRESH).astype(np.uint8)
    mid_mask = ((depth_map >= MID_THRESH) & (depth_map < FG_THRESH)).astype(np.uint8)
    bg_mask  = (depth_map < MID_THRESH).astype(np.uint8)
    return {"foreground": fg_mask, "midground": mid_mask, "background": bg_mask}


def _kmeans_segment(depth_map: np.ndarray,
                    img_bgr: np.ndarray,
                    k: int = 3) -> dict:
    """
    K-Means clustering on concatenated (depth, L, a, b) features.
    k=3 clusters → sorted by mean-depth → fg / mid / bg.
    """
    h, w = depth_map.shape

    # Colour feature in LAB (perceptually uniform)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / 255.0

    # Stack depth + colour into feature matrix  (H*W, 4)
    d = depth_map.reshape(-1, 1)
    c = img_lab.reshape(-1, 3)
    # Weight depth more heavily than colour
    features = np.concatenate([d * 3.0, c], axis=1).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centers = cv2.kmeans(
        features, k, None, criteria,
        attempts=5, flags=cv2.KMEANS_PP_CENTERS
    )
    labels = labels.reshape(h, w)

    # Sort cluster indices by their mean depth (ascending → bg first)
    mean_depths = [depth_map[labels == i].mean() for i in range(k)]
    sorted_ids  = np.argsort(mean_depths)   # bg, mid, fg

    bg_label  = sorted_ids[0]
    mid_label = sorted_ids[1]
    fg_label  = sorted_ids[2]

    masks = {
        "foreground": (labels == fg_label).astype(np.uint8),
        "midground":  (labels == mid_label).astype(np.uint8),
        "background": (labels == bg_label).astype(np.uint8),
    }
    return masks


def _morphological_clean(masks: dict) -> dict:
    """
    Remove small noise blobs and fill small holes in each mask
    using morphological open + close.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = {}
    for name, mask in masks.items():
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
        m = cv2.morphologyEx(m,    cv2.MORPH_CLOSE, kernel, iterations=2)
        cleaned[name] = m
    return cleaned


def _make_vis(masks: dict, img_bgr: np.ndarray) -> np.ndarray:
    """False-colour overlay: fg=red, mid=green, bg=blue."""
    vis = np.zeros_like(img_bgr)
    vis[masks["background"]  == 1] = (180, 80,  80)   # bluish
    vis[masks["midground"]   == 1] = (80,  180, 80)   # greenish
    vis[masks["foreground"]  == 1] = (80,  80,  220)  # reddish
    # Blend with original for context
    vis = cv2.addWeighted(img_bgr, 0.45, vis, 0.55, 0)
    return vis


def segment_layers(depth_map: np.ndarray,
                   img_bgr: np.ndarray = None,
                   method: str = "threshold") -> tuple:
    """
    Segment the scene into foreground / midground / background.

    Parameters
    ----------
    depth_map : (H, W) float32 [0, 1]
    img_bgr   : (H, W, 3) uint8  (required if method='kmeans')
    method    : 'threshold' | 'kmeans'

    Returns
    -------
    seg_masks : dict of (H, W) uint8 masks
    seg_vis   : (H, W, 3) uint8 false-colour visualisation
    """
    if method == "kmeans" and img_bgr is not None:
        masks = _kmeans_segment(depth_map, img_bgr, k=3)
        print("   Segmentation via K-Means (k=3 on depth+colour)")
    else:
        masks = _threshold_segment(depth_map)
        print(f"   Segmentation via depth thresholds "
              f"(fg≥{FG_THRESH}, mid≥{MID_THRESH})")

    # Clean up noisy boundaries
    masks = _morphological_clean(masks)

    # Visualisation overlay (use a dummy grey image if no original)
    dummy = (np.ones((*depth_map.shape, 3), dtype=np.uint8) * 128
             if img_bgr is None else img_bgr)
    seg_vis = _make_vis(masks, dummy)

    for name, m in masks.items():
        pct = 100 * m.sum() / m.size
        print(f"     {name:12s}: {pct:5.1f}% of pixels")

    return masks, seg_vis
