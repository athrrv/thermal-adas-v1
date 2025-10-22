@echo off
echo YOLO Object Detection
echo ====================
echo.
echo Usage: detect.bat image.jpg
echo Example: detect.bat my_photo.jpg
echo.

if "%1"=="" (
    echo Error: Please provide an image file
    echo Usage: detect.bat image.jpg
    pause
    exit /b 1
)

echo Detecting objects in: %1
python simple_detect.py "%1"

echo.
echo Detection complete! Check runs\detect\cli_detection\ for results.
pause
