#!/usr/bin/env python3
"""
Launch the YOLO ADAS Streamlit UI
"""
import subprocess
import sys
from pathlib import Path

def main():
    """Launch Streamlit app"""
    app_path = Path(__file__).parent.parent / "app.py"
    
    if not app_path.exists():
        print(f"Error: app.py not found at {app_path}")
        sys.exit(1)
    
    print("Starting YOLO ADAS UI...")
    print("Open your browser to: http://localhost:8501")
    print("Press Ctrl+C to stop")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            str(app_path),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
    except KeyboardInterrupt:
        print("\nUI stopped by user")
    except Exception as e:
        print(f"Error starting UI: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
