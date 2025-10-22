# YOLO ADAS - Thermal Object Detection System

A lightweight, minimal object detection system for Advanced Driver Assistance Systems (ADAS) using YOLOv5 and thermal imaging. Perfect for real-time detection on images and videos with minimal hardware requirements.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- PyTorch
- RTX 3050 6GB (recommended) or CPU

### Installation
```bash
# Clone the repository
git clone https://github.com/athrrv/thermal-adas-v1.git
cd thermal-adas-v1

# Install dependencies
pip install -r requirements.txt
```

## 📱 Usage Options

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

## 🎯 Features

- **Minimal & Lightweight**: Super simple interface, no bloat
- **Dual Mode**: Both web UI and command line interfaces
- **Image & Video Support**: Process both images and videos
- **Real-time Detection**: Fast inference with YOLOv5
- **Thermal Imaging**: Optimized for thermal/FLIR datasets
- **Low Hardware**: Perfect for RTX 3050 6GB setup

## 📁 Project Structure

```
yolo-adas/
├── basic_ui.py              # Minimal image detection UI
├── video_ui.py              # Video detection UI
├── combined_ui.py           # Combined image/video UI
├── simple_detect.py         # CLI image detection
├── simple_video_detect.py   # CLI video detection
├── start_ui.bat             # Image UI launcher
├── start_video_ui.bat       # Video UI launcher
├── start_combined_ui.bat   # Combined UI launcher
├── detect.bat               # Image CLI launcher
├── detect_video.bat         # Video CLI launcher
├── scripts/                 # YOLOv5 wrapper scripts
├── third_party/yolov5/      # YOLOv5 implementation
├── dataset/                 # FLIR thermal dataset
└── runs/detect/             # Output results
```

## 🔧 Supported Formats

**Images:** jpg, jpeg, png, bmp
**Videos:** mp4, avi, mov, mkv

## 📊 Performance

- **Images:** ~1-2 seconds per image
- **Videos:** 1-5 minutes for typical video
- **Memory:** Low usage, optimized for RTX 3050 6GB
- **Models:** YOLOv5s (fast), YOLOv5m (balanced), YOLOv5l (accurate)

## 🎮 How to Use

### Web Interface
1. Double-click any `start_*.bat` file
2. Open http://localhost:8501 in browser
3. Upload image/video
4. Click "Detect Objects"
5. View results with bounding boxes

### Command Line
1. Double-click `detect.bat` or `detect_video.bat` with your file
2. Results automatically saved to `runs/detect/` folder
3. Check output directory for processed files

## 📈 Output Locations

- **Images:** `runs/detect/image_detection/`
- **Videos:** `runs/detect/video_detection/`
- **CLI:** `runs/detect/cli_detection/`

## 🛠️ System Requirements

- **GPU:** RTX 3050 6GB (recommended) or CPU
- **RAM:** 16GB DDR5
- **CPU:** R7 7840HS or equivalent
- **OS:** Windows 10/11

## 📚 Technical Details

- **Framework:** YOLOv5 + PyTorch
- **UI:** Streamlit
- **Detection:** Real-time object detection
- **Classes:** 10 ADAS classes (person, car, truck, etc.)
- **Dataset:** FLIR thermal imaging dataset

## 🔍 Detection Classes

1. Person
2. Bicycle
3. Car
4. Motorcycle
5. Bus
6. Train
7. Truck
8. Boat
9. Traffic Light
10. Stop Sign

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

For issues and questions, please open an issue on GitHub.

---

**Perfect for ADAS development, thermal imaging research, and real-time object detection!** 🚗✨