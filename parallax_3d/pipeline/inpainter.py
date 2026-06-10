"""
Stage 6 – Background Inpainting
=================================
When foreground / midground layers are shifted during the parallax
animation, they expose "holes" in the background layer.  OpenCV's
inpainting algorithms are used to fill those gaps so the
background looks complete even when it's visible around shifted
foreground objects.

Two algorithms are available (set INPAINT_METHOD):
  cv2.INPAINT_TELEA  – fast marching method (default)
  cv2.INPAINT_NS     – Navier-Stokes fluid-based (smoother but slower)

Returns
-------
bg_inpainted : np.ndarray (H, W, 3) uint8 – clean background plate
"""

import cv2
import numpy as np

INPAINT_METHOD = cv2.INPAINT_TELEA   # or cv2.INPAINT_NS
INPAINT_RADIUS = 5                   # neighbourhood radius for inpainting


def inpaint_background(layers: dict) -> np.ndarray:
    """
    Inpaint the background layer to fill regions occupied by
    foreground or midground objects.

    Parameters
    ----------
    layers : dict  – must contain 'background' key with (H,W,4) RGBA

    Returns
    -------
    bg_inpainted : (H, W, 3) uint8 BGR
    """
    bg_rgba = layers["background"]          # (H, W, 4)
    bg_bgr  = bg_rgba[:, :, :3].copy()      # colour channels
    bg_alpha = bg_rgba[:, :, 3]             # soft alpha mask

    # ── Build inpainting mask ───────────────────────────────────
    # Pixels where background alpha is low (i.e. covered by fg/mg)
    # are marked as "holes" to fill.
    hole_mask = (bg_alpha < 128).astype(np.uint8) * 255   # uint8 0/255

    # Dilate slightly to avoid thin leftover seams at borders
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hole_mask = cv2.dilate(hole_mask, kernel, iterations=1)

    hole_px = int(hole_mask.astype(bool).sum())
    total_px = hole_mask.size
    print(f"   Inpainting {hole_px:,} / {total_px:,} background holes "
          f"({100*hole_px/total_px:.1f}%) with Telea …")

    if hole_px == 0:
        print("   No holes to inpaint – background is complete.")
        return bg_bgr

    # ── Run inpainting ──────────────────────────────────────────
    bg_inpainted = cv2.inpaint(
        bg_bgr, hole_mask,
        inpaintRadius=INPAINT_RADIUS,
        flags=INPAINT_METHOD,
    )

    return bg_inpainted
