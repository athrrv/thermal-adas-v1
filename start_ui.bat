@echo off
echo Starting YOLO Detection UI...
echo Open your browser to: http://localhost:8501
echo Press Ctrl+C to stop
echo.

streamlit run basic_ui.py --server.port 8501
pause
