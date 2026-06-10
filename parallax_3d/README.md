# 🎞️ Image → 3D Parallax Animation from a Single Image

> **BTech AI & Data Science – Course Project**
> A complete, modular Python pipeline that takes a single 2D image and generates a looping pseudo-3D parallax animation using Computer Vision, Depth Estimation (MiDaS), and Affine Motion Simulation.

---

## 📁 Project Structure

```
parallax_3d/
│
├── main.py                  ← Full pipeline entry point (uses MiDaS)
├── demo_no_midas.py         ← Quick demo with synthetic image (no download)
├── requirements.txt
├── README.md
│
├── pipeline/
│   ├── __init__.py
│   ├── preprocessor.py      ← Stage 1: Resize, denoise, CLAHE
│   ├── edge_detector.py     ← Stage 2: Canny, Sobel, Laplacian
│   ├── depth_estimator.py   ← Stage 3: MiDaS depth map
│   ├── segmenter.py         ← Stage 4: Threshold / K-Means segmentation
│   ├── layer_extractor.py   ← Stage 5: RGBA layer extraction + feathering
│   ├── inpainter.py         ← Stage 6: OpenCV background inpainting
│   ├── motion_sim.py        ← Stage 7: Per-layer displacement config
│   ├── frame_gen.py         ← Stage 8: Affine warp + alpha compositing
│   ├── animator.py          ← Stage 9: GIF / MP4 export
│   └── visualizer.py        ← Stage 10: Diagnostic grid PNG
│
├── assets/
│   └── sample.jpg           ← Put your input image here
│
└── output/
    ├── parallax_animation.gif
    └── pipeline_diagnostics.png
```

---

## ⚙️ Installation

### Step 1 – Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate          # Linux / macOS
venv\Scripts\activate             # Windows
```

### Step 2 – Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 – GPU support (optional but faster)
```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 🚀 Quick Start

### Option A – Synthetic demo (no download, instant)
```bash
python demo_no_midas.py
```
Outputs:
- `output/parallax_animation.gif`
- `output/pipeline_diagnostics.png`

### Option B – Full pipeline with your own image
```bash
# Place your image at assets/sample.jpg, then:
python main.py --image assets/sample.jpg --show

# Or with custom parameters:
python main.py \
  --image      assets/photo.jpg \
  --direction  horizontal \
  --intensity  10.0 \
  --depth_exag 3.0 \
  --frames     48 \
  --fps        24 \
  --format     gif \
  --show
```

---

## 🎛️ CLI Parameters

| Parameter     | Default        | Description                                  |
|---------------|----------------|----------------------------------------------|
| `--image`     | assets/sample.jpg | Input image path                          |
| `--output`    | output/        | Output directory                             |
| `--direction` | horizontal     | `horizontal` / `vertical` / `zoom`           |
| `--intensity` | 8.0            | Max camera displacement in pixels            |
| `--depth_exag`| 2.5            | Depth exaggeration (stronger = more 3-D)     |
| `--frames`    | 40             | Number of animation frames                  |
| `--fps`       | 24             | Frames per second                            |
| `--format`    | gif            | `gif` or `mp4`                               |
| `--show`      | off            | Save diagnostic visualization PNG            |

---

## 🔬 Pipeline Explained

### Stage 1 – Image Preprocessing (`preprocessor.py`)
- Resize to 640×384 (MiDaS-friendly)
- Gaussian blur (3×3, σ=1.0) for noise reduction
- **CLAHE** (Contrast-Limited Adaptive Histogram Equalization) in LAB colour space for better contrast without over-saturation

### Stage 2 – Edge Detection (`edge_detector.py`)
| Detector    | Method                              | Best for               |
|-------------|-------------------------------------|------------------------|
| **Canny**   | Multi-stage: Gaussian → NMS → hysteresis | Sharp, thin edges |
| **Sobel**   | Gradient magnitude (∂x² + ∂y²)^0.5 | Thick gradient maps    |
| **Laplacian**| Second derivative (∇²f)            | Fine texture detail    |

### Stage 3 – Depth Estimation (`depth_estimator.py`)
- Uses **MiDaS_small** (PyTorch Hub, ~50 MB)
- Produces **inverse-depth** (brighter = closer to camera)
- Normalised to [0, 1] float32
- Upgrade to `DPT_Hybrid` for higher quality

### Stage 4 – Segmentation (`segmenter.py`)
Two approaches:
- **Threshold** (default): fast, deterministic depth splits
- **K-Means** (k=3 on depth + LAB colour): more natural boundaries

Morphological open + close cleans up noisy pixel borders.

### Stage 5 – Layer Extraction (`layer_extractor.py`)
- Each depth region → RGBA image
- **Feathering** (Gaussian-blurred alpha, radius=15px) for smooth blend edges
- Avoids hard seams during compositing

### Stage 6 – Inpainting (`inpainter.py`)
- Background regions covered by fg/mg are identified as holes
- **Telea Fast Marching** inpainting fills them seamlessly
- Switch to `cv2.INPAINT_NS` (Navier-Stokes) for smoother results

### Stage 7 – Motion Simulation (`motion_sim.py`)
```
displacement(frame) = layer_weight × depth_exag × intensity × sin(2π × t)
```
Layer weights (before exaggeration):
| Layer      | Weight |
|------------|--------|
| Foreground | 1.0    |
| Midground  | 0.45   |
| Background | 0.10   |

### Stage 8 – Frame Generation (`frame_gen.py`)
- For each frame: compute affine matrix per layer → warp → alpha composite back-to-front (bg → mid → fg)
- **Porter-Duff "over" operator** for compositing
- `cv2.BORDER_REPLICATE` prevents black borders at edges

### Stage 9 – Export (`animator.py`)
- **GIF** via `imageio` (looping, portable)
- **MP4** via `cv2.VideoWriter` with `mp4v` codec

### Stage 10 – Visualiser (`visualizer.py`)
3×4 matplotlib diagnostic grid:
- Row 1: Original | Preprocessed | Canny | Sobel
- Row 2: Depth grey | Depth heatmap | Segmentation | Laplacian
- Row 3: Four evenly-spaced sample animation frames

---

## 💡 Tips to Improve Quality

| Improvement             | How                                                            |
|-------------------------|----------------------------------------------------------------|
| Better depth            | Change `MODEL_TYPE = "DPT_Hybrid"` in `depth_estimator.py`   |
| Smoother layer edges    | Increase `FEATHER_RADIUS` in `layer_extractor.py`             |
| More dramatic parallax  | Increase `--depth_exag` (try 3.0 – 5.0)                      |
| Cinematic look          | Use `--direction zoom` with `--intensity 5`                   |
| Reduce GIF size         | Lower `--frames 24` and `--fps 15`                            |
| Better segmentation     | Use `method="kmeans"` in `segmenter.py` (slower)             |
| Best inpainting         | Switch to `cv2.INPAINT_NS` in `inpainter.py`                 |

---

## 📦 Required Libraries

| Library          | Purpose                    | Install                          |
|------------------|----------------------------|----------------------------------|
| opencv-python    | Core CV operations         | `pip install opencv-python`      |
| numpy            | Array math                 | `pip install numpy`              |
| torch            | MiDaS depth model          | `pip install torch torchvision`  |
| timm             | MiDaS model dependency     | `pip install timm`               |
| imageio          | GIF export                 | `pip install imageio[ffmpeg]`    |
| matplotlib       | Visualisation              | `pip install matplotlib`         |

---

## 🗺️ Execution Flow

```
Input Image
    │
    ▼
[1] Preprocessing  ──► Resized + Denoised + CLAHE image
    │
    ▼
[2] Edge Detection  ──► Canny / Sobel / Laplacian maps
    │
    ▼
[3] Depth Estimation (MiDaS) ──► Float [0,1] depth map
    │
    ▼
[4] Segmentation  ──► FG / MG / BG binary masks
    │
    ▼
[5] Layer Extraction  ──► 3 × RGBA images with soft alpha
    │
    ▼
[6] Background Inpainting  ──► Clean background plate
    │
    ▼
[7] Motion Config  ──► Per-layer displacement schedule
    │
    ▼
[8] Frame Generation  ──► List of N composited BGR frames
    │
    ▼
[9] Export ──► parallax_animation.gif / .mp4
    │
    ▼
[10] Visualisation ──► pipeline_diagnostics.png
```

---

*Made with ❤️ for BTech AI & Data Science — Semester 4 CV Project*
