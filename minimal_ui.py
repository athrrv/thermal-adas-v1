import streamlit as st
import subprocess
import tempfile
import os
from pathlib import Path
import torch

# Set page config
st.set_page_config(
    page_title="YOLO ADAS - Object Detection",
    page_icon="🚗",
    layout="wide"
)

# Header
st.title("🚗 YOLO ADAS - Object Detection")
st.markdown("**Simple interface for thermal object detection**")

# Sidebar
st.sidebar.header("Settings")

# Model selection
model_path = st.sidebar.selectbox(
    "Model:",
    ["yolov5s.pt", "yolov5m.pt", "yolov5l.pt"],
    index=0
)

confidence = st.sidebar.slider("Confidence:", 0.1, 0.9, 0.25, 0.05)
image_size = st.sidebar.selectbox("Image Size:", [640, 416, 320], index=0)

# Device info
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    st.sidebar.success(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    st.sidebar.warning("Using CPU")

# Main content
st.header("Upload Image for Detection")

uploaded_file = st.file_uploader(
    "Choose an image file",
    type=['jpg', 'jpeg', 'png', 'bmp']
)

if uploaded_file is not None:
    # Display original image
    image = st.image(uploaded_file, caption="Original Image", use_column_width=True)
    
    if st.button("Run Detection", type="primary"):
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        try:
            with st.spinner("Running detection..."):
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
                    st.success("Detection completed!")
                    
                    # Find output image
                    output_dir = Path("runs/detect/ui_detection")
                    if output_dir.exists():
                        output_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
                        if output_files:
                            st.image(output_files[0], caption="Detection Results", use_column_width=True)
                            st.info(f"Output saved to: {output_files[0]}")
                        else:
                            st.warning("No output image found")
                    else:
                        st.warning("Output directory not found")
                else:
                    st.error(f"Detection failed: {result.stderr}")
                    
        except subprocess.TimeoutExpired:
            st.error("Detection timed out")
        except Exception as e:
            st.error(f"Error: {str(e)}")
        finally:
            # Cleanup
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

# System info
st.sidebar.markdown("---")
st.sidebar.subheader("System Info")
st.sidebar.metric("PyTorch", torch.__version__)
st.sidebar.metric("Device", device.upper())

if torch.cuda.is_available():
    st.sidebar.metric("GPU", torch.cuda.get_device_name(0))
    st.sidebar.metric("VRAM", f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Footer
st.markdown("---")
st.markdown("**YOLO ADAS - Thermal Object Detection System**")
