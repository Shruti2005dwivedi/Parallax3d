"""
Stage 1 – Image Preprocessing
==============================
Responsibilities:
  • Resize the image to a manageable working resolution
  • Reduce noise via Gaussian blur (or median filter)
  • Perform histogram equalization for better contrast
  • Convert colour spaces as needed

Returns:
  img_original      – uint8 BGR, original-resolution crop
  img_preprocessed  – uint8 BGR, noise-reduced & contrast-enhanced
"""

import cv2
import numpy as np


# ── Public target resolution (width × height) ──────────────────────
TARGET_SIZE = (640, 384)   # Width x Height  (MiDaS-friendly)


def preprocess_image(image_path: str):
    """
    Load and preprocess a single image.

    Parameters
    ----------
    image_path : str  – path to the input image file

    Returns
    -------
    img_original     : np.ndarray  (H, W, 3) uint8 BGR
    img_preprocessed : np.ndarray  (H, W, 3) uint8 BGR
    """
    # ── 1.1  Load ─────────────────────────────────────────────────
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    # ── 1.2  Resize ───────────────────────────────────────────────
    # INTER_AREA is best for downscaling (less moiré).
    img_resized = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    img_original = img_resized.copy()

    # ── 1.3  Noise Reduction ─────────────────────────────────────
    # Gaussian blur with a 3×3 kernel; small σ to preserve edges.
    img_denoised = cv2.GaussianBlur(img_resized, ksize=(3, 3), sigmaX=1.0)

    # Alternative (uncomment to compare):
    # img_denoised = cv2.medianBlur(img_resized, ksize=3)

    # ── 1.4  Histogram Equalization (per-channel via CLAHE) ──────
    # CLAHE (Contrast-Limited Adaptive HE) in LAB colour space
    # to avoid over-saturation artefacts.
    lab = cv2.cvtColor(img_denoised, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])   # equalize L channel only
    img_preprocessed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    print(f"   Image loaded & preprocessed  →  {TARGET_SIZE[0]}×{TARGET_SIZE[1]}")
    return img_original, img_preprocessed
