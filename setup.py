#!/usr/bin/env python3
"""
Setup script for YOLO ADAS project
"""
import subprocess
import sys
from pathlib import Path

def main():
    print("YOLO ADAS Setup")
    print("===============")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("Error: Python 3.8+ required")
        return False
    
    print(f"Python version: {sys.version}")
    
    # Install requirements
    print("\nInstalling requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error installing requirements: {e}")
        return False
    
    # Clone YOLOv5 if not exists
    yolov5_path = Path("third_party/yolov5")
    if not yolov5_path.exists():
        print("\nCloning YOLOv5...")
        try:
            subprocess.check_call([
                "python", "scripts/clone_yolov5.py"
            ])
            print("YOLOv5 cloned successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Error cloning YOLOv5: {e}")
            return False
    else:
        print("YOLOv5 already exists")
    
    # Test system
    print("\nTesting system...")
    try:
        subprocess.check_call([sys.executable, "simple_test.py"])
        print("System test passed!")
    except subprocess.CalledProcessError as e:
        print(f"System test failed: {e}")
        return False
    
    print("\nSetup completed successfully!")
    print("\nQuick start:")
    print("1. For images: double-click start_ui.bat")
    print("2. For videos: double-click start_video_ui.bat")
    print("3. For both: double-click start_combined_ui.bat")
    print("4. CLI: double-click detect.bat your_image.jpg")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
