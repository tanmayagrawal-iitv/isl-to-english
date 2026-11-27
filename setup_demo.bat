@echo off
REM One-time setup of the live demo on Windows. Needs Python 3.12 (python.org, tick "Add python.exe to PATH").
cd /d "%~dp0"
py -3.12 -m venv venv
if errorlevel 1 (
  echo Python 3.12 was not found. Install it from python.org, tick "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements-demo.txt
python -c "import torch, mediapipe as mp, cv2; print('torch', torch.__version__, '| mediapipe', mp.__version__, '| solutions available:', hasattr(mp, 'solutions'), '| opencv', cv2.__version__)"
echo.
echo If the line above shows "solutions available: True" the setup worked.
pause
