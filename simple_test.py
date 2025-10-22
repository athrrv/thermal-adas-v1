#!/usr/bin/env python3
"""
Simple test script for YOLO ADAS system
"""
import torch
import subprocess
import sys
from pathlib import Path

def main():
    print("YOLO ADAS System Test")
    print("=" * 40)
    
    # Test PyTorch
    print("Testing PyTorch...")
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Test YOLOv5
    print("\nTesting YOLOv5...")
    yolov5_path = Path("third_party/yolov5")
    if yolov5_path.exists():
        print("   PASS - YOLOv5 directory found")
    else:
        print("   FAIL - YOLOv5 not found")
        return False
    
    # Test inference
    print("\nTesting inference...")
    try:
        cmd = [
            "python", "scripts/infer_yolov5.py",
            "--weights", "yolov5s.pt",
            "--source", "third_party/yolov5/data/images/bus.jpg",
            "--imgsz", "640",
            "--conf", "0.25",
            "--project", "runs/detect",
            "--name", "test"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("   PASS - Inference test passed")
        else:
            print(f"   FAIL - Inference failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"   FAIL - Inference error: {e}")
        return False
    
    # Test Streamlit
    print("\nTesting Streamlit...")
    try:
        import streamlit
        print(f"   PASS - Streamlit version: {streamlit.__version__}")
    except ImportError:
        print("   FAIL - Streamlit not installed")
        return False
    
    print("\nAll tests passed! System is ready.")
    print("\nTo start the UI:")
    print("   streamlit run minimal_ui.py --server.port 8501")
    print("   Then open: http://localhost:8501")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
