@echo off
echo YOLO ADAS Setup
echo ===============
echo.

python setup.py

if %ERRORLEVEL% EQU 0 (
    echo.
    echo Setup completed successfully!
    echo.
    echo Quick start options:
    echo 1. Images: double-click start_ui.bat
    echo 2. Videos: double-click start_video_ui.bat  
    echo 3. Both: double-click start_combined_ui.bat
    echo 4. CLI: double-click detect.bat your_image.jpg
) else (
    echo.
    echo Setup failed! Check the errors above.
)

echo.
pause
