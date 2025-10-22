@echo off
echo YOLO Video Object Detection
echo ==========================
echo.
echo Usage: detect_video.bat video.mp4
echo Example: detect_video.bat my_video.mp4
echo.

if "%1"=="" (
    echo Error: Please provide a video file
    echo Usage: detect_video.bat video.mp4
    pause
    exit /b 1
)

echo Detecting objects in video: %1
python simple_video_detect.py "%1"

echo.
echo Video processing complete! Check runs\detect\video_detection\ for results.
pause
