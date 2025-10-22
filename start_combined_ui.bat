@echo off
echo Starting YOLO Detection UI (Images + Videos)...
echo Open your browser to: http://localhost:8501
echo Press Ctrl+C to stop
echo.

streamlit run combined_ui.py --server.port 8501
pause
