# YOLO ADAS - Simple Usage Guide

## Quick Start Options

### 1. Image Detection

**Web UI:**
```bash
# Double-click:
start_ui.bat
# Or run:
streamlit run basic_ui.py --server.port 8501
```

**Command Line:**
```bash
# Double-click:
detect.bat your_image.jpg
# Or run:
python simple_detect.py your_image.jpg
```

### 2. Video Detection

**Web UI:**
```bash
# Double-click:
start_video_ui.bat
# Or run:
streamlit run video_ui.py --server.port 8501
```

**Command Line:**
```bash
# Double-click:
detect_video.bat your_video.mp4
# Or run:
python simple_video_detect.py your_video.mp4
```

### 3. Combined (Images + Videos)

**Web UI:**
```bash
# Double-click:
start_combined_ui.bat
# Or run:
streamlit run combined_ui.py --server.port 8501
```

## How to Use

### Web UI
1. Double-click the batch file
2. Open http://localhost:8501 in browser
3. Upload image/video
4. Click "Detect Objects"
5. View results

### Command Line
1. Double-click the batch file with your file
2. Results saved to `runs\detect\` folder
3. Check the output directory for results

## Supported Formats

**Images:** jpg, jpeg, png, bmp
**Videos:** mp4, avi, mov, mkv

## Output Locations

- **Images:** `runs\detect\image_detection\`
- **Videos:** `runs\detect\video_detection\`
- **CLI:** `runs\detect\cli_detection\`

## System Requirements

- Python 3.8+
- PyTorch
- YOLOv5 (included)
- Streamlit (for UI)

## Performance

- **Images:** ~1-2 seconds
- **Videos:** Depends on length (1-5 minutes for typical video)
- **Memory:** Low usage, perfect for your RTX 3050 setup
