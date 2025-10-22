import streamlit as st
import subprocess
import tempfile
import os
from pathlib import Path

# Simple page config
st.set_page_config(page_title="YOLO Detection", layout="centered")

# Title
st.title("YOLO Object Detection")
st.write("Upload an image or video to detect objects")

# File type selection
file_type = st.radio("Select file type:", ["Image", "Video"])

# File upload based on type
if file_type == "Image":
    uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png'])
    detection_name = "image_detection"
else:
    uploaded_file = st.file_uploader("Choose a video", type=['mp4', 'avi', 'mov', 'mkv'])
    detection_name = "video_detection"

if uploaded_file is not None:
    # Show file
    if file_type == "Image":
        st.image(uploaded_file, caption="Original Image", width=400)
    else:
        st.video(uploaded_file)
        st.write(f"Video: {uploaded_file.name}")
    
    # Detection button
    if st.button("Detect Objects"):
        # Save uploaded file
        suffix = '.jpg' if file_type == "Image" else '.mp4'
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        try:
            # Run detection
            with st.spinner("Processing..."):
                cmd = [
                    "python", "scripts/infer_yolov5.py",
                    "--weights", "yolov5s.pt",
                    "--source", tmp_path,
                    "--imgsz", "640",
                    "--conf", "0.25",
                    "--project", "runs/detect",
                    "--name", detection_name
                ]
                
                timeout = 60 if file_type == "Image" else 300
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            
            if result.returncode == 0:
                st.success("Detection completed!")
                
                # Show result
                output_dir = Path(f"runs/detect/{detection_name}")
                if output_dir.exists():
                    if file_type == "Image":
                        output_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
                        if output_files:
                            st.image(output_files[0], caption="Detection Results", width=400)
                    else:
                        output_files = list(output_dir.glob("*.mp4")) + list(output_dir.glob("*.avi"))
                        if output_files:
                            st.video(output_files[0])
                            st.write(f"Output: {output_files[0].name}")
                    
                    if not output_files:
                        st.warning("No output found")
                else:
                    st.warning("Output directory not found")
            else:
                st.error("Detection failed")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")
        finally:
            # Cleanup
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
