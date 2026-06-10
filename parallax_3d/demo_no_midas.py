"""
demo_no_midas.py
─────────────────
Self-contained demo that:
  1. Creates a synthetic test image (no real photo needed)
  2. Generates a fake depth map (no MiDaS / internet needed)
  3. Runs stages 4-9 of the parallax pipeline
  4. Saves diagnostics PNG + animation GIF to output/

Run:
    python demo_no_midas.py

This lets you verify the pipeline mechanics instantly without
waiting for model downloads.
"""

import os
import sys
import cv2
import numpy as np

# ── make sure parent directory is on path ────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.preprocessor    import preprocess_image
from pipeline.edge_detector   import detect_edges
from pipeline.segmenter       import segment_layers
from pipeline.layer_extractor import extract_layers
from pipeline.inpainter       import inpaint_background
from pipeline.motion_sim      import simulate_motion
from pipeline.frame_gen       import generate_frames
from pipeline.animator        import export_animation
from pipeline.visualizer      import show_pipeline_results


# ── 0.  Create a synthetic test image ────────────────────────────────
def make_synthetic_image(w=640, h=384):
    """
    A simple synthetic scene:
      • Gradient sky (background)
      • Green hills (midground)
      • Two red circles as 'objects' (foreground)
    """
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Sky gradient: deep blue → light blue
    for row in range(h // 2):
        t   = row / (h // 2)
        b   = int(180 + 50 * t)
        g   = int(100 + 80 * t)
        r   = int(50  + 50 * t)
        img[row, :] = (r, g, b)

    # Ground: dark green
    img[h//2:, :] = (30, 100, 40)

    # Hills: ellipses
    cv2.ellipse(img, (160, h//2), (200, 80), 0, 0, 360, (20, 130, 50), -1)
    cv2.ellipse(img, (480, h//2), (220, 90), 0, 0, 360, (25, 120, 45), -1)

    # Foreground circles (simulate objects close to camera)
    cv2.circle(img, (200, 280), 55, (30, 30, 200), -1)
    cv2.circle(img, (440, 260), 45, (200, 60, 30), -1)

    # Add subtle Gaussian noise
    noise = np.random.randint(0, 18, img.shape, dtype=np.uint8)
    img   = cv2.add(img, noise)

    return img


def make_synthetic_depth(img, w=640, h=384):
    """
    Fake depth map: sky=far, ground=mid, circles=close.
    Values in [0,1]: 1=close, 0=far.
    """
    depth = np.zeros((h, w), dtype=np.float32)

    # Sky: 0.05 – 0.2
    for row in range(h // 2):
        depth[row, :] = 0.05 + 0.15 * (row / (h // 2))

    # Ground: 0.2 – 0.6
    for row in range(h // 2, h):
        t = (row - h // 2) / (h // 2)
        depth[row, :] = 0.2 + 0.4 * t

    # Circles: high depth (close)
    cv2.circle(depth, (200, 280), 55, 0.92, -1)
    cv2.circle(depth, (440, 260), 45, 0.88, -1)

    # Blur for smooth transitions
    depth = cv2.GaussianBlur(depth, (21, 21), 8.0)
    return depth


# ── Main demo ─────────────────────────────────────────────────────────
def run_demo():
    OUT_DIR = "output/"
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs("assets/", exist_ok=True)

    print("\n" + "="*55)
    print("  DEMO: Image → 3D Parallax  (synthetic, no MiDaS)")
    print("="*55)

    # 0. Synthetic image & depth
    print("\n[0]  Creating synthetic test scene …")
    img_synth  = make_synthetic_image()
    depth_map  = make_synthetic_depth(img_synth)
    cv2.imwrite("assets/sample_synthetic.jpg", img_synth)

    # 1. Preprocessing (via saved file)
    print("[1]  Preprocessing …")
    from pipeline.preprocessor import preprocess_image, TARGET_SIZE
    img_original     = cv2.resize(img_synth, TARGET_SIZE)
    img_preprocessed = img_original.copy()
    # Apply CLAHE
    lab = cv2.cvtColor(img_preprocessed, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(2.0, (8,8))
    lab[:,:,0] = clahe.apply(lab[:,:,0])
    img_preprocessed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 2. Edges
    print("[2]  Detecting edges …")
    edge_maps = detect_edges(img_preprocessed)

    # 3. Depth already generated (synthetic)
    print("[3]  Depth map ready (synthetic).")

    # 4. Segmentation
    print("[4]  Segmenting …")
    seg_masks, seg_vis = segment_layers(depth_map, img_original)

    # 5. Layers
    print("[5]  Extracting RGBA layers …")
    layers = extract_layers(img_original, seg_masks)

    # 6. Inpainting
    print("[6]  Inpainting background …")
    bg_inpainted = inpaint_background(layers)

    # 7. Motion config
    print("[7]  Configuring motion …")
    motion_cfg = simulate_motion(
        direction="horizontal", intensity=10.0, depth_exag=2.5)

    # 8. Frame generation
    print("[8]  Generating 40 frames …")
    frames = generate_frames(
        layers, bg_inpainted, motion_cfg,
        num_frames=40,
        img_shape=img_original.shape[:2],
    )

    # 9. Export
    print("[9]  Exporting GIF …")
    out_path = export_animation(frames, OUT_DIR, fmt="gif", fps=20)

    # 10. Diagnostics
    print("[10] Saving pipeline diagnostics …")
    show_pipeline_results(
        img_original, img_preprocessed,
        edge_maps, depth_map,
        seg_vis, frames,
        output_dir=OUT_DIR,
    )

    print(f"\n✅  Done!\n"
          f"   GIF  → {out_path}\n"
          f"   PNG  → {OUT_DIR}pipeline_diagnostics.png\n")
    print("="*55 + "\n")


if __name__ == "__main__":
    run_demo()
