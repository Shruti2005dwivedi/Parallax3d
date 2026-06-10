"""
Stage 5 – Layer Extraction with Alpha Blending
================================================
Extracts three RGBA layers from the source image using the
segmentation masks.  Soft alpha feathering at mask boundaries
avoids hard seams during compositing.

Returns
-------
layers : dict
    'foreground' : np.ndarray (H, W, 4) uint8  RGBA
    'midground'  : np.ndarray (H, W, 4) uint8  RGBA
    'background' : np.ndarray (H, W, 4) uint8  RGBA
"""

import cv2
import numpy as np


# Feathering radius (pixels) – controls softness of layer edges
FEATHER_RADIUS = 15


def _feather_mask(mask_uint8: np.ndarray, radius: int) -> np.ndarray:
    """
    Convert a hard binary mask to a soft float alpha mask [0, 1]
    by applying a Gaussian blur (feathering).

    Parameters
    ----------
    mask_uint8 : (H, W) uint8  binary mask (0 or 1)
    radius     : int  kernel half-size (ksize = 2*radius+1)

    Returns
    -------
    alpha : (H, W) float32 in [0, 1]
    """
    ksize = 2 * radius + 1
    # Blur the mask itself to get smooth falloff at edges
    blurred = cv2.GaussianBlur(
        mask_uint8.astype(np.float32),
        (ksize, ksize),
        sigmaX=radius / 2.0
    )
    # Clip to valid range
    return np.clip(blurred, 0.0, 1.0)


def _create_rgba_layer(img_bgr: np.ndarray,
                       mask: np.ndarray,
                       feather_radius: int = FEATHER_RADIUS) -> np.ndarray:
    """
    Build an RGBA image for one depth layer.

    Parameters
    ----------
    img_bgr : (H, W, 3) uint8
    mask    : (H, W) uint8

    Returns
    -------
    rgba : (H, W, 4) uint8  (BGR channels + alpha)
    """
    alpha_soft = _feather_mask(mask, feather_radius)   # float [0,1]
    alpha_uint8 = (alpha_soft * 255).astype(np.uint8)

    rgba = np.zeros((*img_bgr.shape[:2], 4), dtype=np.uint8)
    rgba[:, :, :3] = img_bgr           # copy colour channels
    rgba[:, :, 3]  = alpha_uint8       # attach soft alpha
    return rgba


def extract_layers(img_bgr: np.ndarray, seg_masks: dict) -> dict:
    """
    Extract foreground, midground, and background RGBA layers.

    Parameters
    ----------
    img_bgr   : (H, W, 3) uint8
    seg_masks : dict with keys 'foreground', 'midground', 'background'

    Returns
    -------
    layers : dict mapping layer name → (H, W, 4) uint8 RGBA
    """
    layers = {}
    for name, mask in seg_masks.items():
        layers[name] = _create_rgba_layer(img_bgr, mask)
        px_count = int(mask.sum())
        print(f"   Layer '{name}': {px_count:,} pixels extracted (with feathering)")

    return layers
