import streamlit as st
import subprocess
import tempfile
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

# Set page config
st.set_page_config(
    page_title="YOLO ADAS - Simple UI",
    page_icon="🚗",
    layout="wide"
)

# Header
st.title("🚗 YOLO ADAS - Thermal Object Detection")
st.markdown("Simple interface for object detection on images and videos")

# Sidebar settings
st.sidebar.header("Settings")

# Model selection
model_path = st.sidebar.selectbox(
    "Model:",
    ["yolov5s.pt", "yolov5m.pt", "yolov5l.pt"],
    index=0
)

confidence = st.sidebar.slider("Confidence:", 0.1, 0.9, 0.25, 0.05)
image_size = st.sidebar.selectbox("Image Size:", [640, 416, 320], index=0)

# Main tabs
tab1, tab2 = st.tabs(["📸 Image Detection", "🎥 Video Detection"])

# Image Detection
with tab1:
    st.header("Upload Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=['jpg', 'jpeg', 'png', 'bmp']
    )
    
    if uploaded_file is not None:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original")
            image = Image.open(uploaded_file)
            st.image(image, use_column_width=True)
        
        with col2:
            st.subheader("Detection Results")
            
            if st.button("Run Detection"):
                with st.spinner("Running detection..."):
                    try:
                        # Run inference using our script
                        cmd = [
                            "python", "scripts/infer_yolov5.py",
                            "--weights", model_path,
                            "--source", tmp_path,
                            "--imgsz", str(image_size),
                            "--conf", str(confidence),
                            "--project", "runs/detect",
                            "--name", "ui_detection"
                        ]
                        
                        result = subprocess.run(cmd, capture_output=True, text=True)
                        
                        if result.returncode == 0:
                            st.success("Detection completed!")
                            
                            # Find output image
                            output_dir = Path("runs/detect/ui_detection")
                            if output_dir.exists():
                                output_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
                                if output_files:
                                    output_img = Image.open(output_files[0])
                                    st.image(output_img, use_column_width=True)
                                    
                                    # Show detection info
                                    st.info(f"Output saved to: {output_files[0]}")
                                else:
                                    st.warning("No output image found")
                            else:
                                st.warning("Output directory not found")
                        else:
                            st.error(f"Detection failed: {result.stderr}")
                            
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                    finally:
                        # Cleanup
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)

# Video Detection
with tab2:
    st.header("Upload Video")
    
    uploaded_video = st.file_uploader(
        "Choose a video",
        type=['mp4', 'avi', 'mov', 'mkv']
    )
    
    if uploaded_video is not None:
        # Save uploaded video
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_video.read())
            tmp_path = tmp_file.name
        
        st.subheader("Video Processing")
        st.info(f"Video uploaded: {uploaded_video.name}")
        
        if st.button("Process Video"):
            with st.spinner("Processing video..."):
                try:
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
                    
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    
                    if result.returncode == 0:
                        st.success("Video processing completed!")
                        
                        # Find output video
                        output_dir = Path("runs/detect/ui_video")
                        if output_dir.exists():
                            output_files = list(output_dir.glob("*.mp4")) + list(output_dir.glob("*.avi"))
                            if output_files:
                                st.info(f"Output video saved to: {output_files[0]}")
                                
                                # Show video info
                                cap = cv2.VideoCapture(str(output_files[0]))
                                fps = cap.get(cv2.CAP_PROP_FPS)
                                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                cap.release()
                                
                                st.metric("Output Video Info", f"{width}x{height} @ {fps:.1f} FPS")
                                st.metric("Total Frames", frame_count)
                            else:
                                st.warning("No output video found")
                        else:
                            st.warning("Output directory not found")
                    else:
                        st.error(f"Video processing failed: {result.stderr}")
                        
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                finally:
                    # Cleanup
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

# System Info
st.sidebar.markdown("---")
st.sidebar.subheader("System Info")

import torch
st.sidebar.metric("PyTorch", torch.__version__)
st.sidebar.metric("CUDA", "Available" if torch.cuda.is_available() else "Not Available")

if torch.cuda.is_available():
    st.sidebar.metric("GPU", torch.cuda.get_device_name(0))
    st.sidebar.metric("VRAM", f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Footer
st.markdown("---")
st.markdown("**YOLO ADAS - Thermal Object Detection System**")
st.markdown("Built with Streamlit, YOLOv5, and PyTorch")
