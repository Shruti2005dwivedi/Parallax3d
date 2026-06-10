"""
Stage 2 – Edge Detection
=========================
Implements three classic edge detectors for comparison:
  • Canny   – multi-stage detector (primary)
  • Sobel   – gradient magnitude  (horizontal + vertical)
  • Laplacian of Gaussian (LoG) – second-derivative detector

Returns a dict of edge maps (uint8, single-channel).
"""

import cv2
import numpy as np


def detect_edges(img_bgr: np.ndarray) -> dict:
    """
    Run multiple edge detectors and return edge maps.

    Parameters
    ----------
    img_bgr : np.ndarray  (H, W, 3) uint8

    Returns
    -------
    edge_maps : dict with keys 'canny', 'sobel', 'laplacian'
                each value is np.ndarray (H, W) uint8
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # ── 2.1  Canny Edge Detection ────────────────────────────────
    # Step 1: Smooth with Gaussian to reduce noise sensitivity
    # Step 2: Gradient magnitude & direction (Sobel internally)
    # Step 3: Non-maximum suppression → thin edges
    # Step 4: Double thresholding + hysteresis → binary edge map
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    canny = cv2.Canny(blurred, threshold1=50, threshold2=150)

    # ── 2.2  Sobel Gradient Magnitude ────────────────────────────
    # Compute x and y gradients separately, then combine.
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobelx**2 + sobely**2)
    # Normalise to 0-255 for display
    sobel_norm = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX)
    sobel = sobel_norm.astype(np.uint8)

    # ── 2.3  Laplacian of Gaussian (LoG) ─────────────────────────
    # Pre-smooth → apply Laplacian → take absolute value → normalise
    blurred_log = cv2.GaussianBlur(gray, (5, 5), 1.0)
    lap = cv2.Laplacian(blurred_log, cv2.CV_64F, ksize=3)
    lap_abs = np.abs(lap)
    laplacian = cv2.normalize(lap_abs, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    edge_maps = {
        "canny":     canny,
        "sobel":     sobel,
        "laplacian": laplacian,
    }

    print("   Edge maps computed  →  Canny | Sobel | Laplacian")
    return edge_maps
