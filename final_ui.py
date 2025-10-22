import streamlit as st
import subprocess
import tempfile
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

# Set page config
st.set_page_config(
    page_title="YOLO ADAS - Object Detection",
    page_icon="🚗",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton > button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #0d5a8a;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🚗 YOLO ADAS - Thermal Object Detection</h1>', unsafe_allow_html=True)
st.markdown("**Real-time object detection for Advanced Driver Assistance Systems**")

# Sidebar
st.sidebar.header("⚙️ Settings")

# Model selection
model_options = {
    "YOLOv5s (Fast)": "yolov5s.pt",
    "YOLOv5m (Balanced)": "yolov5m.pt", 
    "YOLOv5l (Accurate)": "yolov5l.pt"
}

# Check for custom trained model
custom_model_path = "runs/train/exp/weights/best.pt"
if Path(custom_model_path).exists():
    model_options["Custom Trained (FLIR)"] = custom_model_path

selected_model = st.sidebar.selectbox("Model:", list(model_options.keys()), index=0)
model_path = model_options[selected_model]

# Detection settings
confidence = st.sidebar.slider("Confidence Threshold:", 0.1, 0.9, 0.25, 0.05)
image_size = st.sidebar.selectbox("Image Size:", [640, 416, 320], index=0)

# Device info
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    st.sidebar.success(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
    st.sidebar.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    st.sidebar.warning("⚠️ Using CPU")

# Main tabs
tab1, tab2, tab3 = st.tabs(["📸 Image Detection", "🎥 Video Detection", "📊 System Info"])

# Image Detection Tab
with tab1:
    st.header("📸 Upload Image for Detection")
    
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload a thermal or regular image for object detection"
    )
    
    if uploaded_file is not None:
        # Display original image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Image info
            st.info(f"Size: {image.size[0]}x{image.size[1]} pixels")
        
        with col2:
            st.subheader("Detection Results")
            
            if st.button("🔍 Run Detection", type="primary"):
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_path = tmp_file.name
                
                try:
                    with st.spinner("Running object detection..."):
                        # Run inference
                        cmd = [
                            "python", "scripts/infer_yolov5.py",
                            "--weights", model_path,
                            "--source", tmp_path,
                            "--imgsz", str(image_size),
                            "--conf", str(confidence),
                            "--project", "runs/detect",
                            "--name", "ui_detection"
                        ]
                        
                        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                        
                        if result.returncode == 0:
                            st.success("✅ Detection completed!")
                            
                            # Find and display output image
                            output_dir = Path("runs/detect/ui_detection")
                            if output_dir.exists():
                                output_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
                                if output_files:
                                    output_img = Image.open(output_files[0])
                                    st.image(output_img, caption="Detection Results", use_column_width=True)
                                    
                                    # Show detection stats
                                    st.metric("Output File", output_files[0].name)
                                    
                                    # Parse detection info from output
                                    if "persons" in result.stdout or "bus" in result.stdout or "car" in result.stdout:
                                        st.info("Objects detected in the image!")
                                else:
                                    st.warning("No output image found")
                            else:
                                st.warning("Output directory not found")
                        else:
                            st.error(f"❌ Detection failed: {result.stderr}")
                            
                except subprocess.TimeoutExpired:
                    st.error("⏰ Detection timed out (60s limit)")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                finally:
                    # Cleanup
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

# Video Detection Tab
with tab2:
    st.header("🎥 Upload Video for Detection")
    
    uploaded_video = st.file_uploader(
        "Choose a video file",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload a video file for object detection"
    )
    
    if uploaded_video is not None:
        st.subheader("Video Processing")
        st.info(f"📁 Video: {uploaded_video.name}")
        
        # Video processing options
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Processing Options")
            max_frames = st.slider("Max frames to process:", 10, 1000, 100)
            process_every = st.slider("Process every N frames:", 1, 10, 1)
        
        with col2:
            st.subheader("Output Options")
            save_output = st.checkbox("Save output video", value=True)
            show_progress = st.checkbox("Show progress", value=True)
        
        if st.button("🎬 Process Video", type="primary"):
            # Save uploaded video temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_video.read())
                tmp_path = tmp_file.name
            
            try:
                with st.spinner("Processing video..."):
                    # Run video inference
                    cmd = [
                        "python", "scripts/infer_yolov5.py",
                        "--weights", model_path,
                        "--source", tmp_path,
                        "--imgsz", str(image_size),
                        "--conf", str(confidence),
                        "--project", "runs/detect",
                        "--name", "ui_video"
                    ]
                    
                    # Create progress bar
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                    
                    if result.returncode == 0:
                        st.success("✅ Video processing completed!")
                        
                        # Find output video
                        output_dir = Path("runs/detect/ui_video")
                        if output_dir.exists():
                            output_files = list(output_dir.glob("*.mp4")) + list(output_dir.glob("*.avi"))
                            if output_files:
                                st.info(f"📹 Output video: {output_files[0]}")
                                
                                # Get video info
                                cap = cv2.VideoCapture(str(output_files[0]))
                                if cap.isOpened():
                                    fps = cap.get(cv2.CAP_PROP_FPS)
                                    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                    cap.release()
                                    
                                    col1, col2, col3 = st.columns(3)
                                    with col1:
                                        st.metric("Resolution", f"{width}x{height}")
                                    with col2:
                                        st.metric("FPS", f"{fps:.1f}")
                                    with col3:
                                        st.metric("Frames", frame_count)
                                else:
                                    st.warning("Could not read output video")
                            else:
                                st.warning("No output video found")
                        else:
                            st.warning("Output directory not found")
                    else:
                        st.error(f"❌ Video processing failed: {result.stderr}")
                        
            except subprocess.TimeoutExpired:
                st.error("⏰ Video processing timed out (5min limit)")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
            finally:
                # Cleanup
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

# System Info Tab
with tab3:
    st.header("📊 System Information")
    
    # System metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("🔧 Software")
        st.metric("PyTorch", torch.__version__)
        st.metric("Device", device.upper())
        st.metric("Model", model_path)
    
    with col2:
        st.subheader("💻 Hardware")
        if torch.cuda.is_available():
            st.metric("GPU", torch.cuda.get_device_name(0))
            st.metric("VRAM", f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            st.metric("CUDA", torch.version.cuda)
        else:
            st.metric("GPU", "Not Available")
            st.metric("CPU", "Intel/AMD")
    
    with col3:
        st.subheader("⚡ Performance")
        st.metric("Confidence", f"{confidence:.2f}")
        st.metric("Image Size", f"{image_size}px")
        st.metric("Model Type", selected_model)
    
    # Performance tips
    st.subheader("💡 Performance Tips")
    
    if device == "cuda":
        st.success("🚀 GPU acceleration enabled - optimal performance!")
        st.info("""
        **For your RTX 3050 6GB setup:**
        - ✅ YOLOv5s: ~2ms inference, perfect for real-time
        - ⚠️ YOLOv5m: ~4ms inference, good for accuracy
        - ❌ YOLOv5l: ~8ms inference, slower but most accurate
        """)
    else:
        st.warning("⚠️ CPU mode - consider enabling GPU for better performance")
        st.info("""
        **CPU Performance:**
        - YOLOv5s: ~50-100ms per image
        - YOLOv5m: ~100-200ms per image  
        - YOLOv5l: ~200-400ms per image
        """)
    
    # Model comparison
    st.subheader("📈 Model Comparison")
    comparison_data = {
        "Model": ["YOLOv5s", "YOLOv5m", "YOLOv5l"],
        "Size (MB)": [14, 40, 89],
        "Speed (ms)": ["~2ms", "~4ms", "~8ms"],
        "mAP": ["37.4", "45.4", "48.2"],
        "Best For": ["Real-time", "Balanced", "Accuracy"]
    }
    
    st.table(comparison_data)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>🚗 YOLO ADAS - Thermal Object Detection System</strong></p>
    <p>Built with Streamlit, YOLOv5, and PyTorch</p>
    <p>Perfect for your RTX 3050 6GB + R7 7840HS setup!</p>
</div>
""", unsafe_allow_html=True)
