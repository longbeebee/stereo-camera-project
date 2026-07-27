@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  Stereo 2-Camera Demo - Android/IP Camera or USB Camera
echo ============================================================
echo.
echo Main demo: open left/right cameras, realtime preview,
echo measure dt_ms, save pairs, auto-save dataset, and show SGBM heatmap.
echo.
echo Example Android IP Camera URLs:
echo   http://192.168.1.21:8080/video
echo   http://192.168.1.22:8080/video
echo.
echo If using USB webcams on the PC, enter 0 and 1.
echo.

set /p LEFT_SOURCE=Enter LEFT camera URL/index [default 0]: 
if "%LEFT_SOURCE%"=="" set "LEFT_SOURCE=0"

set /p RIGHT_SOURCE=Enter RIGHT camera URL/index [default 1]: 
if "%RIGHT_SOURCE%"=="" set "RIGHT_SOURCE=1"

echo.
echo Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
  echo Python was not found in PATH. Please install Python 3.10+ and try again.
  pause
  exit /b 1
)

echo.
echo Installing/updating minimal demo dependencies...
python -m pip install -r requirements-demo.txt
if errorlevel 1 (
  echo.
  echo Dependency installation failed. Please check internet/pip/Python environment.
  pause
  exit /b 1
)

echo.
echo Running demo with:
echo   LEFT  = %LEFT_SOURCE%
echo   RIGHT = %RIGHT_SOURCE%
echo.

python scripts\dual_ip_camera_tkinter.py --left "%LEFT_SOURCE%" --right "%RIGHT_SOURCE%" --target-fps 6 --start-heatmap

echo.
echo Demo closed.
pause

