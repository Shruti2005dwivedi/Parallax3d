"""
Stage 7 – Depth-Based Motion Simulation
=========================================
Computes per-layer displacement vectors for each animation frame.

Physics model
─────────────
A virtual camera moves slightly (panning or zooming).  Objects
closer to the camera appear to move more than distant objects —
this is the parallax effect.

Displacement formula
────────────────────
  displacement(t) = depth_weight × intensity × sin(2π × t)

Where:
  depth_weight  : layer-specific weight (fg > mid > bg)
  intensity     : user-controlled pixel amplitude
  t             : normalised frame index in [0, 1]

Directions supported
────────────────────
  'horizontal'  – left-right pan   (tx varies, ty = 0)
  'vertical'    – up-down tilt     (tx = 0, ty varies)
  'zoom'        – in-out zoom      (scale varies around 1.0)
"""

import math
import numpy as np

# Default depth weights per layer
DEPTH_WEIGHTS = {
    "foreground": 1.0,
    "midground":  0.45,
    "background": 0.10,
}


def simulate_motion(direction: str = "horizontal",
                    intensity: float = 8.0,
                    depth_exag: float = 2.5) -> dict:
    """
    Build a motion configuration dict that will be used by frame_gen.

    Parameters
    ----------
    direction  : 'horizontal' | 'vertical' | 'zoom'
    intensity  : max displacement in pixels (or scale delta for zoom)
    depth_exag : multiplier applied to depth weights (stronger 3-D)

    Returns
    -------
    cfg : dict with keys
        'direction'    – str
        'intensity'    – float
        'depth_exag'   – float
        'layer_weights'– dict {layer_name: float}
    """
    # Apply depth exaggeration
    layer_weights = {
        k: v * depth_exag for k, v in DEPTH_WEIGHTS.items()
    }

    cfg = {
        "direction":     direction,
        "intensity":     intensity,
        "depth_exag":    depth_exag,
        "layer_weights": layer_weights,
    }

    print(f"   Motion: direction={direction}, intensity={intensity}px, "
          f"depth_exag=×{depth_exag}")
    return cfg


def compute_frame_transforms(cfg: dict,
                              num_frames: int) -> list:
    """
    Pre-compute (per-layer, per-frame) affine transformation params.

    Parameters
    ----------
    cfg        : dict from simulate_motion()
    num_frames : int

    Returns
    -------
    transforms : list of dicts, length num_frames
        Each dict maps layer_name → (tx, ty, scale)
    """
    direction = cfg["direction"]
    intensity = cfg["intensity"]
    weights   = cfg["layer_weights"]

    transforms = []
    for f in range(num_frames):
        # t goes 0 → 1, phase = one full sine cycle (smooth loop)
        t = f / max(num_frames - 1, 1)
        oscillation = math.sin(2 * math.pi * t)   # −1 … +1

        frame_t = {}
        for layer, w in weights.items():
            disp = w * intensity * oscillation

            if direction == "horizontal":
                tx, ty, scale = disp, 0.0, 1.0
            elif direction == "vertical":
                tx, ty, scale = 0.0, disp, 1.0
            else:  # zoom
                zoom_delta = w * (intensity / 100.0) * oscillation
                tx, ty, scale = 0.0, 0.0, 1.0 + zoom_delta

            frame_t[layer] = (tx, ty, scale)

        transforms.append(frame_t)

    return transforms
