"""
Fast Dashboard - Works without MiDaS download
==============================================
Uses synthetic depth estimation for instant results while MiDaS downloads.
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.enhanced_preprocessor import EnhancedPreprocessor
from pipeline.edge_detector import detect_edges
from pipeline.intelligent_segmenter import IntelligentSegmenter
from pipeline.layer_extractor import extract_layers
from pipeline.enhanced_inpainter import EnhancedInpainter
from pipeline.smooth_motion_sim import SmoothMotionSimulator
from pipeline.frame_gen import generate_frames
from pipeline.animator import export_animation

st.set_page_config(
    page_title="Fast 3D Parallax (No MiDaS)",
    page_icon="⚡",
    layout="wide"
)

# Apply custom styling
st.markdown("""
<style>
.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 12px 24px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ Fast 3D Parallax Animation (Synthetic Depth)")
st.info("🚀 This version uses synthetic depth estimation for instant results. Full MiDaS version available after download completes.")

st.sidebar.header("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader("📁 Upload Image", type=['jpg', 'jpeg', 'png'])

with st.sidebar.expander("🔧 Basic Settings", expanded=True):
    direction = st.selectbox("Motion Direction", ["horizontal", "vertical", "zoom"])
    intensity = st.slider("Motion Intensity", 1.0, 20.0, 10.0, 0.5)
    num_frames = st.slider("Frames", 20, 60, 40, 5)
    fps = st.slider("FPS", 10, 30, 20, 5)

with st.sidebar.expander("⚙️ Advanced", expanded=False):
    denoise_method = st.selectbox("Denoising", ["bilateral", "nlm", "gaussian"])
    seg_method = st.selectbox("Segmentation", ["threshold", "kmeans"])
    feather_radius = st.slider("Feathering", 2, 20, 15)
    easing = st.selectbox("Easing", ["ease_in_out", "linear", "cubic", "elastic"])
    depth_exag = st.slider("Depth Exaggeration", 1.0, 5.0, 2.5, 0.1)

def cv2_to_pil(img):
    if len(img.shape) == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def create_synthetic_depth(img_gray):
    """Create synthetic depth map using edge detection and gradients."""
    h, w = img_gray.shape
    
    # Use Sobel gradients to estimate depth
    grad_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=5)
    grad_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=5)
    gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
    
    # Normalize
    gradient_mag = (gradient_mag - gradient_mag.min()) / (gradient_mag.max() - gradient_mag.min() + 1e-8)
    
    # Invert (edges = foreground)
    depth = 1.0 - gradient_mag
    
    # Apply Gaussian blur for smoothness
    depth = cv2.GaussianBlur(depth.astype(np.float32), (21, 21), 0)
    
    # Add radial gradient (center = foreground)
    y, x = np.ogrid[:h, :w]
    center_y, center_x = h // 2, w // 2
    radial = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    radial = 1.0 - (radial / radial.max())
    
    # Combine
    depth = 0.7 * depth + 0.3 * radial
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    
    return depth.astype(np.float32)

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_original = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    st.header("📸 Original Image")
    st.image(cv2_to_pil(img_original), use_container_width=True)
    
    if st.button("⚡ Generate Fast Animation", type="primary", use_container_width=True):
        progress = st.progress(0)
        status = st.empty()
        
        try:
            # Preprocessing
            status.text("Stage 1/9: Preprocessing...")
            progress.progress(10)
            preprocessor = EnhancedPreprocessor()
            img_orig, img_prep, meta = preprocessor.preprocess(
                img_original, target_size=(640, 384),
                denoise_method=denoise_method, contrast_method="clahe"
            )
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original")
                st.image(cv2_to_pil(img_orig), use_container_width=True)
            with col2:
                st.subheader("Preprocessed")
                st.image(cv2_to_pil(img_prep), use_container_width=True)
            
            # Edge detection
            status.text("Stage 2/9: Edge detection...")
            progress.progress(20)
            edges = detect_edges(img_prep)
            
            st.subheader("🔍 Edges")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(cv2_to_pil(edges['canny']), use_container_width=True)
            with col2:
                st.image(cv2_to_pil(edges['sobel']), use_container_width=True)
            with col3:
                st.image(cv2_to_pil(edges['laplacian']), use_container_width=True)
            
            # Synthetic depth
            status.text("Stage 3/9: Creating synthetic depth...")
            progress.progress(30)
            gray = cv2.cvtColor(img_orig, cv2.COLOR_BGR2GRAY)
            depth_map = create_synthetic_depth(gray)
            
            st.subheader("🗺️ Synthetic Depth Map")
            col1, col2 = st.columns(2)
            with col1:
                st.write("Grayscale")
                st.image((depth_map * 255).astype(np.uint8), use_container_width=True)
            with col2:
                st.write("Heatmap")
                depth_colored = cv2.applyColorMap((depth_map * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                st.image(cv2_to_pil(depth_colored), use_container_width=True)
            
            # Segmentation
            status.text("Stage 4/9: Segmentation...")
            progress.progress(40)
            segmenter = IntelligentSegmenter()
            masks, vis, seg_meta = segmenter.segment_layers(
                depth_map, img_orig, method=seg_method,
                feather_radius=feather_radius, edge_refine=False
            )
            
            st.subheader("🎭 Segmentation")
            st.image(cv2_to_pil(vis), use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Foreground", f"{seg_meta['fg_coverage']*100:.1f}%")
            col2.metric("Midground", f"{seg_meta['mid_coverage']*100:.1f}%")
            col3.metric("Background", f"{seg_meta['bg_coverage']*100:.1f}%")
            
            # Layer extraction
            status.text("Stage 5/9: Extracting layers...")
            progress.progress(50)
            layers = extract_layers(img_orig, masks)
            
            st.subheader("🎨 Layers")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(cv2_to_pil(layers['foreground']), use_container_width=True)
            with col2:
                st.image(cv2_to_pil(layers['midground']), use_container_width=True)
            with col3:
                st.image(cv2_to_pil(layers['background']), use_container_width=True)
            
            # Inpainting
            status.text("Stage 6/9: Inpainting...")
            progress.progress(60)
            inpainter = EnhancedInpainter()
            bg_inp, inp_meta = inpainter.inpaint_background(layers, method="telea")
            
            st.subheader("🖌️ Inpainting")
            col1, col2 = st.columns(2)
            with col1:
                st.write("Original BG")
                st.image(cv2_to_pil(layers['background']), use_container_width=True)
            with col2:
                st.write("Inpainted BG")
                st.image(cv2_to_pil(bg_inp), use_container_width=True)
            
            # Motion
            status.text("Stage 7/9: Motion config...")
            progress.progress(70)
            motion_sim = SmoothMotionSimulator()
            motion_cfg = motion_sim.simulate_motion(
                direction=direction, intensity=intensity,
                depth_exag=depth_exag, easing=easing
            )
            
            st.subheader("🎬 Motion")
            st.write(f"**{direction}** | {intensity}px | {easing}")
            
            # Frame generation
            status.text("Stage 8/9: Generating frames...")
            progress.progress(80)
            frames = generate_frames(
                layers, bg_inp, motion_cfg,
                num_frames=num_frames, img_shape=img_orig.shape[:2]
            )
            
            st.subheader("🎞️ Frames")
            cols = st.columns(4)
            for i, idx in enumerate([0, num_frames//3, 2*num_frames//3, num_frames-1]):
                with cols[i]:
                    st.image(cv2_to_pil(frames[idx]), use_container_width=True)
            
            # Export
            status.text("Stage 9/9: Exporting...")
            progress.progress(90)
            os.makedirs("output", exist_ok=True)
            out_path = export_animation(frames, "output/", fmt="gif", fps=fps)
            
            progress.progress(100)
            status.text("✅ Done!")
            
            st.header("🎉 Final Animation")
            with open(out_path, "rb") as f:
                gif_bytes = f.read()
            st.image(gif_bytes, use_container_width=True)
            
            st.download_button(
                "⬇️ Download",
                gif_bytes,
                "fast_parallax.gif",
                "image/gif",
                use_container_width=True
            )
            
            st.success("✨ Animation ready!")
            st.balloons()
            
        except Exception as e:
            st.error(f"Error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())
else:
    st.info("👈 Upload an image to start!")
    st.markdown("""
    ### ⚡ Fast Mode Features:
    - Instant processing (no model download wait)
    - Synthetic depth estimation
    - All enhanced features except MiDaS
    - Perfect for testing and quick results
    
    ### 🚀 Try it now!
    Upload an image and generate your animation in seconds!
    """)
