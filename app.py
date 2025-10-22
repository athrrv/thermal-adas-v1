import streamlit as st
import cv2
import numpy as np
import torch
from pathlib import Path
import tempfile
import time
from PIL import Image
import io

# Set page config
st.set_page_config(
    page_title="YOLO ADAS - Thermal Object Detection",
    page_icon="🚗",
    layout="wide"
)

# Custom CSS for better UI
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

# Sidebar for model selection and settings
st.sidebar.header("⚙️ Model Settings")

# Model selection
model_options = {
    "YOLOv5s (Fast)": "yolov5s.pt",
    "YOLOv5m (Balanced)": "yolov5m.pt", 
    "YOLOv5l (Accurate)": "yolov5l.pt",
    "Custom Trained": "runs/train/exp/weights/best.pt"
}

selected_model = st.sidebar.selectbox(
    "Select Model:",
    list(model_options.keys()),
    index=0
)

model_path = model_options[selected_model]

# Detection settings
confidence_threshold = st.sidebar.slider(
    "Confidence Threshold:",
    min_value=0.1,
    max_value=0.9,
    value=0.25,
    step=0.05
)

iou_threshold = st.sidebar.slider(
    "IoU Threshold:",
    min_value=0.1,
    max_value=0.9,
    value=0.45,
    step=0.05
)

# Device selection
device_options = ["Auto", "CPU", "GPU"]
selected_device = st.sidebar.selectbox("Device:", device_options, index=0)

if selected_device == "Auto":
    device = "cuda" if torch.cuda.is_available() else "cpu"
elif selected_device == "GPU":
    device = "cuda"
else:
    device = "cpu"

# Display device info
if device == "cuda":
    st.sidebar.success(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    st.sidebar.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    st.sidebar.warning("⚠️ Using CPU (slower)")

# Main content area
tab1, tab2, tab3 = st.tabs(["📸 Image Detection", "🎥 Video Detection", "📊 Model Info"])

# Load model function
@st.cache_resource
def load_model(model_path, device):
    """Load YOLOv5 model with caching"""
    try:
        if model_path.startswith("runs/train"):
            # Custom trained model
            if not Path(model_path).exists():
                st.warning(f"Custom model not found at {model_path}, using YOLOv5s")
                model_path = "yolov5s.pt"
            
        # Import YOLOv5
        import sys
        sys.path.append('third_party/yolov5')
        from models.experimental import attempt_load
        
        # Load model
        model = attempt_load(model_path, device=device, inplace=True, fuse=True)
        model.eval()
        
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

# Detection function
def detect_objects(model, image, conf_thresh, iou_thresh, device):
    """Run object detection on image"""
    try:
        # Use YOLOv5's built-in inference
        import sys
        sys.path.append('third_party/yolov5')
        
        # Simple inference using YOLOv5's detect.py approach
        results = model(image)
        
        # Extract detections
        detections = []
        if hasattr(results, 'xyxy') and len(results.xyxy[0]) > 0:
            for *xyxy, conf, cls in results.xyxy[0]:
                if conf >= conf_thresh:
                    x1, y1, x2, y2 = map(int, xyxy)
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': float(conf),
                        'class': int(cls),
                        'class_name': model.names[int(cls)]
                    })
        
        # Create annotated image
        annotated_img = results.render()[0]
        
        return detections, annotated_img
        
    except Exception as e:
        st.error(f"Detection error: {str(e)}")
        return [], image

# Image Detection Tab
with tab1:
    st.header("📸 Upload Image for Detection")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload a thermal or regular image for object detection"
    )
    
    if uploaded_file is not None:
        # Load and display original image
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        with col2:
            st.subheader("Detection Results")
            
            # Load model
            with st.spinner("Loading model..."):
                model = load_model(model_path, device)
            
            if model is not None:
                # Run detection
                with st.spinner("Running detection..."):
                    detections, annotated_img = detect_objects(
                        model, image_np, confidence_threshold, iou_threshold, device
                    )
                
                # Display results
                if detections:
                    st.success(f"Found {len(detections)} objects!")
                    
                    # Create annotated image
                    annotated_pil = Image.fromarray(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB))
                    st.image(annotated_pil, caption="Detected Objects", use_column_width=True)
                    
                    # Display detection details
                    st.subheader("Detection Details")
                    for i, det in enumerate(detections):
                        with st.expander(f"Object {i+1}: {det['class_name']} (Confidence: {det['confidence']:.2f})"):
                            st.write(f"**Class:** {det['class_name']}")
                            st.write(f"**Confidence:** {det['confidence']:.3f}")
                            st.write(f"**Bounding Box:** {det['bbox']}")
                else:
                    st.warning("No objects detected")
                    st.image(image, caption="No detections", use_column_width=True)
            else:
                st.error("Failed to load model")

# Video Detection Tab
with tab2:
    st.header("🎥 Upload Video for Detection")
    
    # File uploader for video
    uploaded_video = st.file_uploader(
        "Choose a video file",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload a video file for real-time object detection"
    )
    
    if uploaded_video is not None:
        # Save uploaded video to temporary file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())
        
        # Video processing options
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Video Settings")
            process_frames = st.slider("Process every N frames:", 1, 10, 1)
            max_frames = st.slider("Maximum frames to process:", 10, 1000, 100)
            
        with col2:
            st.subheader("Output Settings")
            save_output = st.checkbox("Save output video", value=True)
            show_confidence = st.checkbox("Show confidence scores", value=True)
        
        # Process video button
        if st.button("🚀 Start Video Processing", type="primary"):
            # Load model
            with st.spinner("Loading model..."):
                model = load_model(model_path, device)
            
            if model is not None:
                # Video processing
                cap = cv2.VideoCapture(tfile.name)
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                
                st.info(f"Video Info: {width}x{height} @ {fps} FPS")
                
                # Create output video writer
                if save_output:
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    out_path = 'output_detection.mp4'
                    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
                
                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                frame_count = 0
                processed_frames = 0
                total_detections = 0
                
                # Process frames
                while cap.isOpened() and processed_frames < max_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_count += 1
                    
                    # Process every N frames
                    if frame_count % process_frames == 0:
                        # Run detection
                        detections, annotated_frame = detect_objects(
                            model, frame, confidence_threshold, iou_threshold, device
                        )
                        
                        total_detections += len(detections)
                        processed_frames += 1
                        
                        # Update progress
                        progress = min(processed_frames / max_frames, 1.0)
                        progress_bar.progress(progress)
                        status_text.text(f"Processed {processed_frames}/{max_frames} frames, {total_detections} total detections")
                        
                        # Save frame if requested
                        if save_output:
                            out.write(annotated_frame)
                        
                        # Show sample frame
                        if processed_frames == 1:
                            st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), 
                                   caption="Sample Detection Frame", use_column_width=True)
                
                # Cleanup
                cap.release()
                if save_output:
                    out.release()
                    st.success(f"Output video saved as: {out_path}")
                
                # Final stats
                st.success(f"✅ Processing complete!")
                st.metric("Total Frames Processed", processed_frames)
                st.metric("Total Detections", total_detections)
                st.metric("Average Detections per Frame", f"{total_detections/max(processed_frames,1):.1f}")
                
            else:
                st.error("Failed to load model")

# Model Info Tab
with tab3:
    st.header("📊 Model Information")
    
    # System info
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("PyTorch Version", torch.__version__)
        st.metric("CUDA Available", "Yes" if torch.cuda.is_available() else "No")
    
    with col2:
        if torch.cuda.is_available():
            st.metric("GPU Name", torch.cuda.get_device_name(0))
            st.metric("GPU Memory", f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            st.metric("Device", "CPU")
    
    with col3:
        st.metric("Current Device", device)
        st.metric("Model Path", model_path)
    
    # Performance tips
    st.subheader("💡 Performance Tips")
    st.markdown("""
    **For your RTX 3050 6GB + R7 7840HS setup:**
    - ✅ **YOLOv5s**: Fastest, good for real-time (recommended)
    - ⚠️ **YOLOv5m**: Balanced, may be slower on video
    - ❌ **YOLOv5l**: Most accurate but slowest
    
    **Optimization tips:**
    - Use GPU when available
    - Lower confidence threshold for more detections
    - Process every 2-3 frames for video (not every frame)
    - Reduce image size if needed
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
    <p>🚗 YOLO ADAS - Thermal Object Detection System</p>
    <p>Built with Streamlit, YOLOv5, and PyTorch</p>
</div>
""", unsafe_allow_html=True)
