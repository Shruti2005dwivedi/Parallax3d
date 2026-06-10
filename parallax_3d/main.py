"""
================================================
Image → 3D Parallax Animation from a Single Image
================================================
Author  : BTech AI & DS Course Project
Purpose : Full end-to-end pipeline to generate
          a pseudo-3D parallax animation from one
          static 2D image using depth estimation,
          layer separation, and affine motion.
================================================
"""

import argparse
import os
import sys

from pipeline.preprocessor   import preprocess_image
from pipeline.edge_detector  import detect_edges
from pipeline.depth_estimator import estimate_depth
from pipeline.segmenter      import segment_layers
from pipeline.layer_extractor import extract_layers
from pipeline.inpainter      import inpaint_background
from pipeline.motion_sim     import simulate_motion
from pipeline.frame_gen      import generate_frames
from pipeline.animator       import export_animation
from pipeline.visualizer     import show_pipeline_results

# ──────────────────────────────────────────────
# CLI argument parser
# ──────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Single-Image → 3D Parallax Animation"
    )
    p.add_argument("--image",      type=str,   default="assets/sample.jpg",
                   help="Path to input image")
    p.add_argument("--output",     type=str,   default="output/",
                   help="Output directory")
    p.add_argument("--direction",  type=str,   default="horizontal",
                   choices=["horizontal", "vertical", "zoom"],
                   help="Camera motion direction")
    p.add_argument("--intensity",  type=float, default=8.0,
                   help="Camera motion intensity (pixels)")
    p.add_argument("--depth_exag", type=float, default=2.5,
                   help="Depth exaggeration factor")
    p.add_argument("--frames",     type=int,   default=40,
                   help="Number of animation frames")
    p.add_argument("--fps",        type=int,   default=24,
                   help="Frames per second for output video")
    p.add_argument("--format",     type=str,   default="gif",
                   choices=["gif", "mp4"],
                   help="Output animation format")
    p.add_argument("--show",       action="store_true",
                   help="Show intermediate visualizations")
    return p.parse_args()


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────
def run_pipeline(args):
    os.makedirs(args.output, exist_ok=True)

    print("\n" + "="*55)
    print("  IMAGE → 3D PARALLAX ANIMATION PIPELINE")
    print("="*55)

    # Stage 1 – Preprocessing
    print("\n[1/9] Preprocessing image …")
    img_original, img_preprocessed = preprocess_image(args.image)

    # Stage 2 – Edge Detection
    print("[2/9] Detecting edges …")
    edge_maps = detect_edges(img_preprocessed)

    # Stage 3 – Depth Estimation
    print("[3/9] Estimating depth (MiDaS) …")
    depth_map = estimate_depth(img_original)

    # Stage 4 – Segmentation
    print("[4/9] Segmenting layers …")
    seg_masks, seg_vis = segment_layers(depth_map, img_original, method="threshold")

    # Stage 5 – Layer Extraction
    print("[5/9] Extracting RGBA layers …")
    layers = extract_layers(img_original, seg_masks)

    # Stage 6 – Inpainting
    print("[6/9] Inpainting background holes …")
    bg_inpainted = inpaint_background(layers)

    # Stage 7 – Motion Simulation config
    print("[7/9] Configuring motion simulation …")
    motion_cfg = simulate_motion(
        direction=args.direction,
        intensity=args.intensity,
        depth_exag=args.depth_exag,
    )

    # Stage 8 – Frame Generation
    print("[8/9] Generating animation frames …")
    frames = generate_frames(
        layers, bg_inpainted, motion_cfg,
        num_frames=args.frames,
        img_shape=img_original.shape[:2],
    )

    # Stage 9 – Export Animation
    print("[9/9] Exporting animation …")
    out_path = export_animation(
        frames, args.output,
        fmt=args.format, fps=args.fps
    )

    print(f"\n✅  Animation saved → {out_path}")

    # Visualization
    if args.show:
        show_pipeline_results(
            img_original, img_preprocessed,
            edge_maps, depth_map,
            seg_vis, frames
        )

    print("="*55 + "\n")
    return out_path


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
