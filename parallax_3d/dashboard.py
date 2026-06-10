"""
Interactive Dashboard for 3D Parallax Animation Pipeline
Allows users to upload images and see all pipeline stages in real-time
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.preprocessor import preprocess_image, TARGET_SIZE
from pipeline.edge_detector import detect_edges
from pipeline.depth_estimator import estimate_depth
from pipeline.segmenter import segment_layers
from pipeline.layer_extractor import extract_layers
from pipeline.inpainter import inpaint_background
from pipeline.motion_sim import simulate_motion
from pipeline.frame_gen import generate_frames
from pipeline.animator import export_animation

# Page configuration
st.set_page_config(
    page_title="3D Parallax Animation Generator",
    page_icon="🎞️",
    layout="wide"
)

# Title and description
st.title("🎞️ 3D Parallax Animation Generator")
st.markdown("""
Upload an image and watch it transform into a stunning 3D parallax animation!
See each pipeline stage in real-time.
""")

# Sidebar for controls
st.sidebar.header("⚙️ Animation Settings")

# File uploader
uploaded_file = st.sidebar.file_uploader(
    "Upload Your Image",
    type=['jpg', 'jpeg', 'png'],
    help="Upload a JPG or PNG image"
)

# Animation parameters
direction = st.sidebar.selectbox(
    "Motion Direction",
    ["horizontal", "vertical", "zoom"],
    index=0
)

intensity = st.sidebar.slider(
    "Motion Intensity (pixels)",
    min_value=1.0,
    max_value=20.0,
    value=10.0,
    step=0.5
)

depth_exag = st.sidebar.slider(
    "Depth Exaggeration",
    min_value=1.0,
    max_value=5.0,
    value=2.5,
    step=0.1
)

num_frames = st.sidebar.slider(
    "Number of Frames",
    min_value=20,
    max_value=60,
    value=40,
    step=5
)

fps = st.sidebar.slider(
    "Frames Per Second",
    min_value=10,
    max_value=30,
    value=20,
    step=5
)

# Helper function to convert cv2 image to displayable format
def cv2_to_pil(img):
    if len(img.shape) == 2:  # Grayscale
        return Image.fromarray(img)
    else:  # BGR to RGB
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

# Main processing
if uploaded_file is not None:
    # Read uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img_original = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # Display original image
    st.header("📸 Original Image")
    st.image(cv2_to_pil(img_original), use_container_width=True)
    
    # Generate button
    if st.button("🚀 Generate 3D Animation", type="primary", use_container_width=True):
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Stage 1: Preprocessing
        status_text.text("Stage 1/9: Preprocessing...")
        progress_bar.progress(10)
        img_resized = cv2.resize(img_original, TARGET_SIZE)
        img_preprocessed = img_resized.copy()
        lab = cv2.cvtColor(img_preprocessed, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(2.0, (8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        img_preprocessed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original (Resized)")
            st.image(cv2_to_pil(img_resized), use_container_width=True)
        with col2:
            st.subheader("Preprocessed (CLAHE)")
            st.image(cv2_to_pil(img_preprocessed), use_container_width=True)
        
        # Stage 2: Edge Detection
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
        
        # Stage 3: Depth Estimation
        status_text.text("Stage 3/9: Estimating depth (MiDaS)...")
        progress_bar.progress(30)
        
        with st.spinner("Loading MiDaS model... This may take a moment on first run."):
            depth_map = estimate_depth(img_resized)
        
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
        
        # Stage 4: Segmentation
        status_text.text("Stage 4/9: Segmenting layers...")
        progress_bar.progress(40)
        seg_masks, seg_vis = segment_layers(depth_map, img_resized, method="threshold")
        
        st.subheader("🎭 Layer Segmentation")
        st.image(cv2_to_pil(seg_vis), use_container_width=True)
        
        # Display layer statistics
        fg_pct = (seg_masks['foreground'].sum() / seg_masks['foreground'].size) * 100
        mg_pct = (seg_masks['midground'].sum() / seg_masks['midground'].size) * 100
        bg_pct = (seg_masks['background'].sum() / seg_masks['background'].size) * 100
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Foreground", f"{fg_pct:.1f}%")
        col2.metric("Midground", f"{mg_pct:.1f}%")
        col3.metric("Background", f"{bg_pct:.1f}%")
        
        # Stage 5: Layer Extraction
        status_text.text("Stage 5/9: Extracting RGBA layers...")
        progress_bar.progress(50)
        layers = extract_layers(img_resized, seg_masks)
        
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
        
        # Stage 6: Inpainting
        status_text.text("Stage 6/9: Inpainting background...")
        progress_bar.progress(60)
        bg_inpainted = inpaint_background(layers)
        
        st.subheader("🖌️ Background Inpainting")
        col1, col2 = st.columns(2)
        with col1:
            st.write("Original Background")
            st.image(cv2_to_pil(layers['background']), use_container_width=True)
        with col2:
            st.write("Inpainted Background")
            st.image(cv2_to_pil(bg_inpainted), use_container_width=True)
        
        # Stage 7: Motion Configuration
        status_text.text("Stage 7/9: Configuring motion...")
        progress_bar.progress(70)
        motion_cfg = simulate_motion(
            direction=direction,
            intensity=intensity,
            depth_exag=depth_exag
        )
        
        st.subheader("🎬 Motion Configuration")
        st.write(f"Direction: **{direction}** | Intensity: **{intensity}px** | Depth Exaggeration: **×{depth_exag}**")
        
        # Stage 8: Frame Generation
        status_text.text("Stage 8/9: Generating animation frames...")
        progress_bar.progress(80)
        
        frame_progress = st.progress(0)
        frames = []
        for i in range(num_frames):
            frame_progress.progress((i + 1) / num_frames)
            # Generate one frame at a time
            frame_list = generate_frames(
                layers, bg_inpainted, motion_cfg,
                num_frames=num_frames,
                img_shape=img_resized.shape[:2]
            )
            if i == 0:
                frames = frame_list
                break
        
        frames = generate_frames(
            layers, bg_inpainted, motion_cfg,
            num_frames=num_frames,
            img_shape=img_resized.shape[:2]
        )
        
        st.subheader("🎞️ Sample Frames")
        sample_indices = [0, num_frames // 3, 2 * num_frames // 3, num_frames - 1]
        cols = st.columns(4)
        for idx, frame_idx in enumerate(sample_indices):
            with cols[idx]:
                st.write(f"Frame {frame_idx + 1}")
                st.image(cv2_to_pil(frames[frame_idx]), use_container_width=True)
        
        # Stage 9: Export Animation
        status_text.text("Stage 9/9: Exporting animation...")
        progress_bar.progress(90)
        
        os.makedirs("output", exist_ok=True)
        out_path = export_animation(frames, "output/", fmt="gif", fps=fps)
        
        progress_bar.progress(100)
        status_text.text("✅ Complete!")
        
        # Display final animation
        st.header("🎉 Final 3D Parallax Animation")
        
        with open(out_path, "rb") as f:
            gif_bytes = f.read()
        
        st.image(gif_bytes, use_container_width=True)
        
        # Download button
        st.download_button(
            label="⬇️ Download Animation",
            data=gif_bytes,
            file_name="parallax_animation.gif",
            mime="image/gif",
            use_container_width=True
        )
        
        st.success("🎊 Your 3D parallax animation is ready!")
        st.balloons()

else:
    # Show instructions when no image is uploaded
    st.info("👈 Upload an image from the sidebar to get started!")
    
    st.markdown("""
    ### How it works:
    
    1. **Upload** your image (JPG or PNG)
    2. **Adjust** animation settings in the sidebar
    3. **Click** "Generate 3D Animation"
    4. **Watch** the pipeline process your image through 9 stages
    5. **Download** your final animation!
    
    ### Pipeline Stages:
    
    - 🔧 **Preprocessing**: Image enhancement with CLAHE
    - 🔍 **Edge Detection**: Canny, Sobel, and Laplacian edge maps
    - 🗺️ **Depth Estimation**: MiDaS neural network depth prediction
    - 🎭 **Segmentation**: Foreground, midground, and background layers
    - 🎨 **Layer Extraction**: RGBA layers with alpha feathering
    - 🖌️ **Inpainting**: Fill background holes seamlessly
    - 🎬 **Motion Simulation**: Configure parallax motion
    - 🎞️ **Frame Generation**: Create animation frames
    - 💾 **Export**: Generate final GIF animation
    """)
