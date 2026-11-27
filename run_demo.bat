@echo off
REM Starts the live demo: first the translator window, then (after a pause) the camera window.
REM The trained model must be in models\final (best.pt, sp.model, config.json).
REM Add  --gemini --gemini_model gemini-2.5-flash-lite  to the translator line to enable the Gemini rewrite
REM (set GEMINI_API_KEY first with:  setx GEMINI_API_KEY "your_key"  and open a new window).
cd /d "%~dp0"
if exist exchange rmdir /s /q exchange
if exist live_log.csv del live_log.csv
start "translator" cmd /k "call venv\Scripts\activate.bat && python src\live_translator.py --run models\final"
echo Waiting 25 seconds for the translator to load the model...
timeout /t 25 /nobreak >nul
start "camera" cmd /k "call venv\Scripts\activate.bat && python src\live_cam.py --coords pixel --mirror_preview --zoom 1.5 --fullscreen"
