import streamlit as st
import subprocess
import tempfile
import os
from pathlib import Path

# Simple page config
st.set_page_config(page_title="YOLO Detection", layout="centered")

# Title
st.title("YOLO Object Detection")
st.write("Upload an image to detect objects")

# File upload
uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Show original image
    st.image(uploaded_file, caption="Original Image", width=400)
    
    # Detection button
    if st.button("Detect Objects"):
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        try:
            # Run detection
            with st.spinner("Detecting objects..."):
                cmd = [
                    "python", "scripts/infer_yolov5.py",
                    "--weights", "yolov5s.pt",
                    "--source", tmp_path,
                    "--imgsz", "640",
                    "--conf", "0.25",
                    "--project", "runs/detect",
                    "--name", "detection"
                ]
                
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            if result.returncode == 0:
                st.success("Detection completed!")
                
                # Show result
                output_dir = Path("runs/detect/detection")
                if output_dir.exists():
                    output_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
                    if output_files:
                        st.image(output_files[0], caption="Detection Results", width=400)
                    else:
                        st.warning("No output found")
            else:
                st.error("Detection failed")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")
        finally:
            # Cleanup
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
