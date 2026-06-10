"""
Enhanced Interactive Dashboard for 3D Parallax Animation
=========================================================
Modern, professional dashboard with advanced features:
  • Custom CSS styling with modern design system
  • Collapsible sections for organized controls
  • Real-time parameter suggestions
  • Enhanced stage visualization
  • Quality assessment metrics
  • Multiple export formats
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import sys
import os
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.enhanced_preprocessor import EnhancedPreprocessor
from pipeline.edge_detector import detect_edges
from pipeline.depth_estimator import AdvancedDepthEstimator
from pipeline.intelligent_segmenter import IntelligentSegmenter
from pipeline.layer_extractor import extract_layers
from pipeline.enhanced_inpainter import EnhancedInpainter
from pipeline.smooth_motion_sim import SmoothMotionSimulator
from pipeline.frame_gen import generate_frames
from pipeline.animator import export_animation

# ── Page Configuration ───────────────────────────────────────────────
st.set_page_config(
    page_title="Enhanced 3D Parallax Animation",
    page_icon="🎞️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS Styling ───────────────────────────────────────────────
def apply_custom_styling():
    """Apply modern custom CSS styling."""
    st.markdown("""
    <style>
    /* Modern Color Scheme */
    :root {
        --primary: #6366f1;
        --secondary: #8b5cf6;
        --success: #10b981;
        --warning: #f59e0b;
        --error: #ef4444;
        --bg-dark: #0f172a;
        --surface: #1e293b;
        --text: #f1f5f9;
    }
    
    /* Main Container */
    .main {
        background-color: var(--bg-dark);
        color: var(--text);
    }
    
    /* Headers */
    h1, h2, h3 {
        color: var(--text);
        font-weight: 600;
    }
    
    /* Primary Buttons */
    .stButton > button {
        background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(99, 102, 241, 0.2);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(99, 102, 241, 0.3);
    }
    
    /* Progress Bars */
    .stProgress > div > div {
        background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%);
    }
    
    /* Sliders */
    .stSlider > div > div > div {
        background: var(--primary);
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background-color: var(--surface);
        border-radius: 8px;
        padding: 12px;
        font-weight: 600;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 24px;
        font-weight: 700;
        color: var(--primary);
    }
    
    /* Info Boxes */
    .stAlert {
        border-radius: 8px;
        border-left: 4px solid var(--primary);
    }
    
    /* Cards */
    .card {
        background: var(--surface);
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 16px;
    }
    </style>
    """, unsafe_allow_html=True)

apply_custom_styling()

# ── Title and Description ────────────────────────────────────────────
st.title("🎞️ Enhanced 3D Parallax Animation Generator")
st.markdown("""
<div class="card">
Upload an image and transform it into a stunning 3D parallax animation with advanced processing!
</div>
""", unsafe_allow_html=True)

# ── Sidebar Controls ─────────────────────────────────────────────────
st.sidebar.header("⚙️ Configuration")

# File uploader
uploaded_file = st.sidebar.file_uploader(
    "📁 Upload Your Image",
    type=['jpg', 'jpeg', 'png'],
    help="Upload a JPG or PNG image"
)

# ── Basic Settings (Expanded by default) ─────────────────────────────
with st.sidebar.expander("🔧 Basic Settings", expanded=True):
    direction = st.selectbox(
        "Motion Direction",
        ["horizontal", "vertical", "zoom"],
        index=0
    )
    
    intensity = st.slider(
        "Motion Intensity (pixels)",
        min_value=1.0,
        max_value=20.0,
        value=10.0,
        step=0.5
    )
    
    num_frames = st.slider(
        "Number of Frames",
        min_value=20,
        max_value=60,
        value=40,
        step=5
    )
    
    fps = st.slider(
        "Frames Per Second",
        min_value=10,
        max_value=30,
        value=20,
        step=5
    )

# ── Advanced Processing (Collapsed by default) ───────────────────────
with st.sidebar.expander("⚙️ Advanced Processing", expanded=False):
    st.subheader("Preprocessing")
    denoise_method = st.selectbox(
        "Denoising Method",
        ["bilateral", "nlm", "gaussian", "none"],
        index=0
    )
    
    contrast_method = st.selectbox(
        "Contrast Enhancement",
        ["clahe", "hist_eq", "adaptive_gamma", "none"],
        index=0
    )
    
    st.subheader("Depth Estimation")
    depth_model = st.selectbox(
        "Depth Model",
        ["MiDaS_small", "DPT_Hybrid", "DPT_Large"],
        index=0,
        help="MiDaS_small: Fast | DPT_Hybrid: Balanced | DPT_Large: Best Quality"
    )
    
    st.subheader("Segmentation")
    seg_method = st.selectbox(
        "Segmentation Method",
        ["threshold", "kmeans", "grabcut"],
        index=0
    )
    
    feather_radius = st.slider(
        "Boundary Feathering",
        min_value=2,
        max_value=20,
        value=15,
        step=1
    )
    
    st.subheader("Inpainting")
    inpaint_method = st.selectbox(
        "Inpainting Algorithm",
        ["telea", "ns", "multiscale"],
        index=0
    )

# ── Motion Controls (Collapsed by default) ───────────────────────────
with st.sidebar.expander("🎬 Motion Controls", expanded=False):
    easing = st.selectbox(
        "Easing Function",
        ["ease_in_out", "linear", "cubic", "elastic"],
        index=0
    )
    
    depth_exag = st.slider(
        "Depth Exaggeration",
        min_value=1.0,
        max_value=5.0,
        value=2.5,
        step=0.1
    )
    
    motion_blur = st.slider(
        "Motion Blur Intensity",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1
    )

# ── Helper Functions ─────────────────────────────────────────────────
def cv2_to_pil(img):
    """Convert OpenCV image to PIL for display."""
    if len(img.shape) == 2:  # Grayscale
        return Image.fromarray(img)
    else:  # BGR to RGB
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

# ── Main Processing ──────────────────────────────────────────────────
if uploaded_file is not None:
    # Read uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_original = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # Display original image
    st.header("📸 Original Image")
    st.image(cv2_to_pil(img_original), use_container_width=True)
    
    # Generate button
    if st.button("🚀 Generate 3D Animation", type="primary", use_container_width=True):
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # ── Stage 1: Enhanced Preprocessing ──────────────────────
            status_text.text("Stage 1/9: Enhanced Preprocessing...")
            progress_bar.progress(10)
            
            preprocessor = EnhancedPreprocessor()
            img_original_resized, img_preprocessed, prep_metadata = preprocessor.preprocess(
                img_original,
                target_size=(640, 384),
                denoise_method=denoise_method,
                contrast_method=contrast_method,
                sharpen_strength=0.3
            )
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original (Resized)")
                st.image(cv2_to_pil(img_original_resized), use_container_width=True)
            with col2:
                st.subheader(f"Preprocessed ({contrast_method.upper()})")
                st.image(cv2_to_pil(img_preprocessed), use_container_width=True)
                st.caption(f"Noise level: {prep_metadata['noise_level']:.1f}")
            
            # ── Stage 2: Edge Detection ─────────────────────────────
            status_text.text("Stage 2/9: Detecting edges...")
            progress_bar.progress(20)
            
            edge_maps = detect_edges(img_preprocessed)
            
            st.subheader("🔍 Edge Detection")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write("Canny Edges")
                st.image(cv2_to_pil(edge_maps['canny']), use_container_width=True)
            with col2:
                st.write("Sobel Edges")
                st.image(cv2_to_pil(edge_maps['sobel']), use_container_width=True)
            with col3:
                st.write("Laplacian Edges")
                st.image(cv2_to_pil(edge_maps['laplacian']), use_container_width=True)
            
            # ── Stage 3: Advanced Depth Estimation ──────────────────
            status_text.text(f"Stage 3/9: Estimating depth ({depth_model})...")
            progress_bar.progress(30)
            
            with st.spinner(f"Loading {depth_model} model... This may take a moment."):
                depth_estimator = AdvancedDepthEstimator(model_type=depth_model)
                depth_map, depth_metadata = depth_estimator.estimate_depth(
                    img_original_resized,
                    refine_edges=True
                )
            
            st.subheader("🗺️ Depth Map")
            col1, col2 = st.columns(2)
            with col1:
                st.write("Depth (Grayscale)")
                depth_vis = (depth_map * 255).astype(np.uint8)
                st.image(depth_vis, use_container_width=True)
            with col2:
                st.write("Depth (Heatmap)")
                depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
                st.image(cv2_to_pil(depth_colored), use_container_width=True)
            
            st.caption(f"Model: {depth_metadata['model']} | Device: {depth_metadata['device']} | Time: {depth_metadata['inference_time']:.2f}s")
            
            # ── Stage 4: Intelligent Segmentation ───────────────────
            status_text.text(f"Stage 4/9: Segmenting layers ({seg_method})...")
            progress_bar.progress(40)
            
            segmenter = IntelligentSegmenter()
            seg_masks, seg_vis, seg_metadata = segmenter.segment_layers(
                depth_map,
                img_original_resized,
                method=seg_method,
                feather_radius=feather_radius,
                edge_refine=True
            )
            
            st.subheader("🎭 Layer Segmentation")
            st.image(cv2_to_pil(seg_vis), use_container_width=True)
            
            # Display metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Foreground", f"{seg_metadata['fg_coverage']*100:.1f}%")
            col2.metric("Midground", f"{seg_metadata['mid_coverage']*100:.1f}%")
            col3.metric("Background", f"{seg_metadata['bg_coverage']*100:.1f}%")
            
            # Quality score
            st.metric("Segmentation Quality", f"{seg_metadata['overall_score']:.2f}")
            
            # ── Stage 5: Layer Extraction ───────────────────────────
            status_text.text("Stage 5/9: Extracting RGBA layers...")
            progress_bar.progress(50)
            
            layers = extract_layers(img_original_resized, seg_masks)
            
            st.subheader("🎨 Extracted Layers (with Alpha)")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write("Foreground Layer")
                st.image(cv2_to_pil(layers['foreground']), use_container_width=True)
            with col2:
                st.write("Midground Layer")
                st.image(cv2_to_pil(layers['midground']), use_container_width=True)
            with col3:
                st.write("Background Layer")
                st.image(cv2_to_pil(layers['background']), use_container_width=True)
            
            # ── Stage 6: Enhanced Inpainting ────────────────────────
            status_text.text(f"Stage 6/9: Inpainting background ({inpaint_method})...")
            progress_bar.progress(60)
            
            inpainter = EnhancedInpainter()
            bg_inpainted, inpaint_metadata = inpainter.inpaint_background(
                layers,
                method=inpaint_method,
                use_multiscale=(inpaint_method == "multiscale")
            )
            
            st.subheader("🖌️ Background Inpainting")
            col1, col2 = st.columns(2)
            with col1:
                st.write("Original Background")
                st.image(cv2_to_pil(layers['background']), use_container_width=True)
            with col2:
                st.write("Inpainted Background")
                st.image(cv2_to_pil(bg_inpainted), use_container_width=True)
            
            st.caption(f"Method: {inpaint_metadata['method']} | Holes: {inpaint_metadata['hole_percentage']:.1f}%")
            
            # ── Stage 7: Smooth Motion Configuration ────────────────
            status_text.text("Stage 7/9: Configuring smooth motion...")
            progress_bar.progress(70)
            
            motion_sim = SmoothMotionSimulator()
            motion_cfg = motion_sim.simulate_motion(
                direction=direction,
                intensity=intensity,
                depth_exag=depth_exag,
                easing=easing,
                motion_blur_intensity=motion_blur
            )
            
            st.subheader("🎬 Motion Configuration")
            st.write(f"**Direction:** {direction} | **Intensity:** {intensity}px | **Easing:** {easing}")
            st.write(f"**Depth Exaggeration:** ×{depth_exag} | **Motion Blur:** {motion_blur}")
            
            # ── Stage 8: Frame Generation ───────────────────────────
            status_text.text("Stage 8/9: Generating animation frames...")
            progress_bar.progress(80)
            
            transforms = motion_sim.compute_frame_transforms(motion_cfg, num_frames)
            frames = generate_frames(
                layers, bg_inpainted, motion_cfg,
                num_frames=num_frames,
                img_shape=img_original_resized.shape[:2]
            )
            
            st.subheader("🎞️ Sample Frames")
            sample_indices = [0, num_frames // 3, 2 * num_frames // 3, num_frames - 1]
            cols = st.columns(4)
            for idx, frame_idx in enumerate(sample_indices):
                with cols[idx]:
                    st.write(f"Frame {frame_idx + 1}")
                    st.image(cv2_to_pil(frames[frame_idx]), use_container_width=True)
            
            # ── Stage 9: Export Animation ───────────────────────────
            status_text.text("Stage 9/9: Exporting animation...")
            progress_bar.progress(90)
            
            os.makedirs("output", exist_ok=True)
            out_path = export_animation(frames, "output/", fmt="gif", fps=fps)
            
            progress_bar.progress(100)
            status_text.text("✅ Complete!")
            
            # ── Display Final Animation ─────────────────────────────
            st.header("🎉 Final 3D Parallax Animation")
            
            with open(out_path, "rb") as f:
                gif_bytes = f.read()
            
            st.image(gif_bytes, use_container_width=True)
            
            # Download button
            st.download_button(
                label="⬇️ Download Animation",
                data=gif_bytes,
                file_name="enhanced_parallax_animation.gif",
                mime="image/gif",
                use_container_width=True
            )
            
            st.success("🎊 Your enhanced 3D parallax animation is ready!")
            st.balloons()
            
        except Exception as e:
            st.error(f"❌ Error during processing: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

else:
    # Show instructions when no image is uploaded
    st.info("👈 Upload an image from the sidebar to get started!")
    
    st.markdown("""
    ### ✨ Enhanced Features:
    
    **Advanced Image Processing:**
    - 🔧 Multiple denoising methods (NLM, bilateral, Gaussian)
    - 🎨 Advanced contrast enhancement (CLAHE, adaptive gamma)
    - 🗺️ Multiple depth models (MiDaS_small, DPT_Hybrid, DPT_Large)
    - 🎭 Intelligent segmentation (threshold, k-means, GrabCut)
    - 🖌️ Enhanced inpainting (Telea, NS, multi-scale)
    
    **Smooth Motion:**
    - 🎬 Multiple easing functions (linear, ease-in-out, cubic, elastic)
    - 💫 Temporal smoothing for jitter-free animation
    - 🌊 Motion blur simulation
    
    **Professional UI:**
    - 🎨 Modern design with custom styling
    - 📊 Real-time quality metrics
    - ⚙️ Organized collapsible controls
    - 📈 Processing time tracking
    
    ### 🚀 How to Use:
    
    1. **Upload** your image (JPG or PNG)
    2. **Configure** settings in the sidebar
    3. **Click** "Generate 3D Animation"
    4. **Watch** the enhanced pipeline process your image
    5. **Download** your professional animation!
    """)
