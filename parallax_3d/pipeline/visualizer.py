"""
Stage 10 – Intermediate Result Visualisation
=============================================
Displays a 3-row diagnostic grid using matplotlib and saves it
as a PNG so the student can inspect each pipeline stage.

Row 1 : Original | Preprocessed | Canny edges | Sobel edges
Row 2 : Depth (grey) | Depth (heatmap) | Segmentation overlay
Row 3 : Frame 0 | Frame N/4 | Frame N/2 | Frame 3N/4
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless-safe backend (no display required)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from pipeline.depth_estimator import depth_to_colormap


def show_pipeline_results(img_original:    np.ndarray,
                           img_preprocessed: np.ndarray,
                           edge_maps:        dict,
                           depth_map:        np.ndarray,
                           seg_vis:          np.ndarray,
                           frames:           list,
                           output_dir:       str = "output/") -> str:
    """
    Render and save the full diagnostic visualisation.

    Parameters
    ----------
    img_original     : (H, W, 3) uint8 BGR
    img_preprocessed : (H, W, 3) uint8 BGR
    edge_maps        : dict  {name: (H, W) uint8}
    depth_map        : (H, W) float32
    seg_vis          : (H, W, 3) uint8 BGR
    frames           : list of (H, W, 3) uint8 BGR
    output_dir       : directory to save the PNG

    Returns
    -------
    save_path : str
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Helper: BGR → RGB for matplotlib ────────────────────────
    def bgr2rgb(im):
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    # ── Figure layout ────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 11), facecolor="#0d0d0d")
    gs  = gridspec.GridSpec(3, 4, figure=fig,
                            hspace=0.35, wspace=0.08)

    title_kw = dict(fontsize=9, color="#eeeeee", pad=4,
                    fontfamily="monospace")

    # ── Row 1: Preprocessing & Edge Detection ───────────────────
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(bgr2rgb(img_original))
    ax.set_title("Original", **title_kw); ax.axis("off")

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(bgr2rgb(img_preprocessed))
    ax.set_title("Preprocessed (CLAHE)", **title_kw); ax.axis("off")

    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(edge_maps.get("canny", np.zeros_like(depth_map)),
              cmap="gray")
    ax.set_title("Canny Edges", **title_kw); ax.axis("off")

    ax = fig.add_subplot(gs[0, 3])
    ax.imshow(edge_maps.get("sobel", np.zeros_like(depth_map)),
              cmap="gray")
    ax.set_title("Sobel Gradient", **title_kw); ax.axis("off")

    # ── Row 2: Depth & Segmentation ──────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(depth_map, cmap="gray", vmin=0, vmax=1)
    ax.set_title("Depth Map (grey)", **title_kw); ax.axis("off")

    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(cv2.cvtColor(depth_to_colormap(depth_map),
                           cv2.COLOR_BGR2RGB))
    ax.set_title("Depth Map (heatmap)", **title_kw); ax.axis("off")

    ax = fig.add_subplot(gs[1, 2])
    ax.imshow(bgr2rgb(seg_vis))
    ax.set_title("Segmentation Overlay\n(blue=fg, green=mid, red=bg)",
                 **title_kw); ax.axis("off")

    # Laplacian edge in 4th slot of row 2
    ax = fig.add_subplot(gs[1, 3])
    ax.imshow(edge_maps.get("laplacian", np.zeros_like(depth_map)),
              cmap="gray")
    ax.set_title("Laplacian Edges", **title_kw); ax.axis("off")

    # ── Row 3: Sample Animation Frames ───────────────────────────
    n = len(frames)
    sample_indices = [0, n // 4, n // 2, 3 * n // 4]
    for col, fi in enumerate(sample_indices):
        ax = fig.add_subplot(gs[2, col])
        ax.imshow(bgr2rgb(frames[fi]))
        ax.set_title(f"Frame {fi} / {n}", **title_kw); ax.axis("off")

    # Super-title
    fig.suptitle(
        "Image → 3D Parallax Animation  |  Pipeline Diagnostics",
        color="#ffffff", fontsize=13, fontweight="bold",
        fontfamily="monospace", y=0.98
    )

    save_path = os.path.join(output_dir, "pipeline_diagnostics.png")
    plt.savefig(save_path, dpi=120, bbox_inches="tight",
                facecolor="#0d0d0d")
    plt.close(fig)
    print(f"   Diagnostic grid saved → {save_path}")
    return save_path
