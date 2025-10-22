@echo off
echo Starting YOLO ADAS UI...
echo Open your browser to: http://localhost:8501
echo Press Ctrl+C to stop
echo.

cd /d "D:\Projects\yolo-adas"
streamlit run basic_ui.py --server.port 8501

pause
