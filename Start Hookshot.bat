@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run - running setup first...
  call setup.bat || exit /b 1
)
echo Starting Hookshot... your browser will open in a moment. Keep this window open while you use it.
".venv\Scripts\python.exe" app.py
pause
