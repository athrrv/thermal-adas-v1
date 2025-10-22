#!/usr/bin/env python3
"""
Simple CLI video object detection
Usage: python simple_video_detect.py <video_path>
"""
import sys
import subprocess
from pathlib import Path

def main():
    if len(sys.argv) != 2:
        print("Usage: python simple_video_detect.py <video_path>")
        print("Example: python simple_video_detect.py my_video.mp4")
        return
    
    video_path = sys.argv[1]
    
    if not Path(video_path).exists():
        print(f"Error: Video file '{video_path}' not found")
        return
    
    print(f"Detecting objects in video: {video_path}")
    
    try:
        # Run detection
        cmd = [
            "python", "scripts/infer_yolov5.py",
            "--weights", "yolov5s.pt",
            "--source", video_path,
            "--imgsz", "640",
            "--conf", "0.25",
            "--project", "runs/detect",
            "--name", "video_detection"
        ]
        
        print("Processing video...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("Video processing completed!")
            
            # Find output
            output_dir = Path("runs/detect/video_detection")
            if output_dir.exists():
                output_files = list(output_dir.glob("*.mp4")) + list(output_dir.glob("*.avi"))
                if output_files:
                    print(f"Output video saved to: {output_files[0]}")
                else:
                    print("No output video found")
            else:
                print("Output directory not found")
        else:
            print(f"Video processing failed: {result.stderr}")
            
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
