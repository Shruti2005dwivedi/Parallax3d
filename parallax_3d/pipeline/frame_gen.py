"""
Stage 8 – Frame Generation
============================
For each animation frame:
  1. Transform each RGBA layer using its per-frame affine matrix
  2. Composite layers back-to-front (bg → mid → fg) using alpha blending
  3. Append the resulting BGR frame to the frames list

Compositing formula (Porter-Duff "over" operator):
  out_rgb = fg_alpha × fg_rgb + (1 − fg_alpha) × bg_rgb
"""

import cv2
import numpy as np

from pipeline.motion_sim import compute_frame_transforms


def _apply_affine(layer_rgba: np.ndarray,
                  tx: float, ty: float,
                  scale: float,
                  canvas_shape: tuple) -> np.ndarray:
    """
    Apply a 2-D affine (translate + scale-around-centre) to an RGBA layer.

    Parameters
    ----------
    layer_rgba    : (H, W, 4) uint8
    tx, ty        : translation in pixels
    scale         : uniform scale (zoom); 1.0 = no zoom
    canvas_shape  : (H, W) target output size

    Returns
    -------
    warped : (H, W, 4) uint8
    """
    h, w = canvas_shape
    cx, cy = w / 2.0, h / 2.0   # centre of image

    # Construct 2×3 affine matrix:
    #   [ scale   0     cx*(1-scale) + tx ]
    #   [ 0       scale cy*(1-scale) + ty ]
    M = np.array([
        [scale, 0.0,   cx * (1 - scale) + tx],
        [0.0,   scale, cy * (1 - scale) + ty],
    ], dtype=np.float32)

    # Warp all 4 channels
    warped = cv2.warpAffine(
        layer_rgba, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,   # clamp edges instead of black
    )
    return warped


def _alpha_composite(base_bgr: np.ndarray,
                     overlay_rgba: np.ndarray) -> np.ndarray:
    """
    Blend an RGBA overlay on top of a BGR base image.

    Parameters
    ----------
    base_bgr     : (H, W, 3) float32  – accumulator canvas
    overlay_rgba : (H, W, 4) uint8   – layer to blend on top

    Returns
    -------
    result : (H, W, 3) float32
    """
    alpha = overlay_rgba[:, :, 3:4].astype(np.float32) / 255.0  # (H,W,1)
    rgb   = overlay_rgba[:, :, :3].astype(np.float32)

    return alpha * rgb + (1.0 - alpha) * base_bgr


def generate_frames(layers: dict,
                    bg_inpainted: np.ndarray,
                    motion_cfg: dict,
                    num_frames: int = 40,
                    img_shape: tuple = None) -> list:
    """
    Generate all animation frames.

    Parameters
    ----------
    layers       : dict of RGBA layers
    bg_inpainted : (H, W, 3) uint8  – complete background plate
    motion_cfg   : dict from simulate_motion()
    num_frames   : int  – total frames in the loop
    img_shape    : (H, W) override; uses bg size if None

    Returns
    -------
    frames : list of (H, W, 3) uint8 BGR images
    """
    h = bg_inpainted.shape[0] if img_shape is None else img_shape[0]
    w = bg_inpainted.shape[1] if img_shape is None else img_shape[1]
    canvas_shape = (h, w)

    # Resize inpainted background to canvas size
    bg_plate = cv2.resize(bg_inpainted, (w, h))

    # Pre-compute all per-layer, per-frame transforms
    transforms = compute_frame_transforms(motion_cfg, num_frames)

    frames = []
    for f_idx, frame_transforms in enumerate(transforms):
        # Start with the inpainted background
        canvas = bg_plate.astype(np.float32)

        # Composite layers back-to-front
        for layer_name in ["background", "midground", "foreground"]:
            if layer_name not in layers:
                continue

            layer_rgba = layers[layer_name]
            tx, ty, scale = frame_transforms[layer_name]

            # Apply affine warp to this layer
            warped = _apply_affine(layer_rgba, tx, ty, scale, canvas_shape)

            # Alpha-composite over the canvas
            canvas = _alpha_composite(canvas, warped)

        # Convert back to uint8 BGR
        frame_bgr = np.clip(canvas, 0, 255).astype(np.uint8)
        frames.append(frame_bgr)

        if (f_idx + 1) % 10 == 0 or (f_idx + 1) == num_frames:
            print(f"   Frames rendered: {f_idx + 1}/{num_frames}")

    return frames
