import streamlit as st
import subprocess
import tempfile
import os
from pathlib import Path

# Simple page config
st.set_page_config(page_title="YOLO Video Detection", layout="centered")

# Title
st.title("YOLO Video Object Detection")
st.write("Upload a video to detect objects")

# File upload
uploaded_file = st.file_uploader("Choose a video", type=['mp4', 'avi', 'mov', 'mkv'])

if uploaded_file is not None:
    # Show video info
    st.video(uploaded_file)
    st.write(f"Video: {uploaded_file.name}")
    
    # Detection button
    if st.button("Detect Objects in Video"):
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        try:
            # Run detection
            with st.spinner("Processing video..."):
                cmd = [
                    "python", "scripts/infer_yolov5.py",
                    "--weights", "yolov5s.pt",
                    "--source", tmp_path,
                    "--imgsz", "640",
                    "--conf", "0.25",
                    "--project", "runs/detect",
                    "--name", "video_detection"
                ]
                
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                st.success("Video processing completed!")
                
                # Show result
                output_dir = Path("runs/detect/video_detection")
                if output_dir.exists():
                    output_files = list(output_dir.glob("*.mp4")) + list(output_dir.glob("*.avi"))
                    if output_files:
                        st.video(output_files[0])
                        st.write(f"Output video: {output_files[0].name}")
                    else:
                        st.warning("No output video found")
            else:
                st.error("Video processing failed")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")
        finally:
            # Cleanup
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
