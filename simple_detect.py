#!/usr/bin/env python3
"""
Simple CLI object detection
Usage: python simple_detect.py <image_path>
"""
import sys
import subprocess
from pathlib import Path

def main():
    if len(sys.argv) != 2:
        print("Usage: python simple_detect.py <image_path>")
        print("Example: python simple_detect.py my_image.jpg")
        return
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"Error: Image file '{image_path}' not found")
        return
    
    print(f"Detecting objects in: {image_path}")
    
    try:
        # Run detection
        cmd = [
            "python", "scripts/infer_yolov5.py",
            "--weights", "yolov5s.pt",
            "--source", image_path,
            "--imgsz", "640",
            "--conf", "0.25",
            "--project", "runs/detect",
            "--name", "cli_detection"
        ]
        
        print("Running detection...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("Detection completed!")
            
            # Find output
            output_dir = Path("runs/detect/cli_detection")
            if output_dir.exists():
                output_files = list(output_dir.glob("*.jpg")) + list(output_dir.glob("*.png"))
                if output_files:
                    print(f"Output saved to: {output_files[0]}")
                else:
                    print("No output image found")
            else:
                print("Output directory not found")
        else:
            print(f"Detection failed: {result.stderr}")
            
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
