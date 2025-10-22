#!/usr/bin/env python3
"""
Test script to verify YOLO ADAS system is working
"""
import torch
import subprocess
import sys
from pathlib import Path

def test_pytorch():
    """Test PyTorch installation"""
    print("Testing PyTorch...")
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return True

def test_yolov5():
    """Test YOLOv5 availability"""
    print("\nTesting YOLOv5...")
    yolov5_path = Path("third_party/yolov5")
    if yolov5_path.exists():
        print("   ✅ YOLOv5 directory found")
        return True
    else:
        print("   ❌ YOLOv5 not found")
        return False

def test_inference():
    """Test inference script"""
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
            print("   ✅ Inference test passed")
            return True
        else:
            print(f"   ❌ Inference failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"   ❌ Inference error: {e}")
        return False

def test_streamlit():
    """Test Streamlit availability"""
    print("\nTesting Streamlit...")
    try:
        import streamlit
        print(f"   ✅ Streamlit version: {streamlit.__version__}")
        return True
    except ImportError:
        print("   ❌ Streamlit not installed")
        return False

def main():
    """Run all tests"""
    print("YOLO ADAS System Test")
    print("=" * 40)
    
    tests = [
        test_pytorch,
        test_yolov5,
        test_inference,
        test_streamlit
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"   ❌ Test failed: {e}")
            results.append(False)
    
    print("\nTest Results:")
    print("=" * 40)
    
    test_names = ["PyTorch", "YOLOv5", "Inference", "Streamlit"]
    for name, result in zip(test_names, results):
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {name}: {status}")
    
    all_passed = all(results)
    
    if all_passed:
        print("\nAll tests passed! System is ready.")
        print("\nTo start the UI:")
        print("   streamlit run minimal_ui.py --server.port 8501")
        print("   Then open: http://localhost:8501")
    else:
        print("\nSome tests failed. Check the errors above.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
