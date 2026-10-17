@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Hookshot setup
echo.
echo  =============================================
echo   Hookshot setup - installs everything it needs
echo  =============================================
echo.

where winget >nul 2>nul
if errorlevel 1 (
  echo winget was not found. Install "App Installer" from the Microsoft Store, then run this again.
  pause
  exit /b 1
)

echo [1/6] FFmpeg, uv, Deno and Ollama...
call :ensure ffmpeg Gyan.FFmpeg
call :ensure uv astral-sh.uv
rem the YouTube downloader needs a JavaScript runtime: Node.js works if it's there, otherwise install Deno
where node >nul 2>nul
if errorlevel 1 (
  call :ensure deno DenoLand.Deno
) else (
  echo    node already installed
)
if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
  echo    ollama already installed
) else (
  call :ensure ollama Ollama.Ollama
)

rem winget updates PATH for new windows only, so find the tools for this window ourselves
set "UV="
for /f "delims=" %%i in ('where uv 2^>nul') do if not defined UV set "UV=%%i"
if not defined UV for /f "delims=" %%i in ('dir /s /b "%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv*\uv.exe" 2^>nul') do set "UV=%%i"
if not defined UV (
  echo Could not find uv after installing it. Close this window, open a new one and run setup.bat again.
  pause
  exit /b 1
)
set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA%" for /f "delims=" %%i in ('where ollama 2^>nul') do set "OLLAMA=%%i"

echo.
echo [2/6] Python 3.12 environment...
set "UV_PYTHON_INSTALL_DIR=%~dp0.uv-python"
rem copy instead of hard-linking from uv's cache: links across drives (cache on C:, Hookshot on D:/F:) can leave broken package metadata
set "UV_LINK_MODE=copy"
if not exist ".venv\Scripts\python.exe" (
  "%UV%" venv --python 3.12 .venv || goto :fail
) else (
  echo    .venv already exists
)

echo.
echo [3/6] Python packages...
"%UV%" pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :fail

where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo    No NVIDIA GPU found - transcription will run on the CPU, slower but it works.
) else (
  echo    NVIDIA GPU found - adding CUDA libraries for fast transcription...
  "%UV%" pip install --python .venv\Scripts\python.exe -r requirements-gpu.txt || goto :fail
)

echo.
echo [4/6] Speech model (Whisper large-v3-turbo, about 1.6 GB, one time)...
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_DISABLE_TELEMETRY=1
".venv\Scripts\python.exe" -c "from faster_whisper import download_model; download_model('large-v3-turbo')" || goto :fail

echo.
echo [5/6] Local AI model (qwen3:8b, about 5 GB, one time)...
if not exist "%OLLAMA%" (
  echo    Ollama not found yet - open the Ollama app once, then run setup.bat again to get the model.
  goto :step6
)
"%OLLAMA%" list >nul 2>nul
if errorlevel 1 (
  start "" /min "%OLLAMA%" serve
  timeout /t 5 /nobreak >nul
)
"%OLLAMA%" pull qwen3:8b || echo    Could not pull the model now; Hookshot will try again on first run.

:step6
echo.
echo [6/6] Face detection + person cutout models (thumbnails, about 175 MB)...
".venv\Scripts\python.exe" -c "import requests,pathlib;p=pathlib.Path('models/face_detection_yunet_2023mar.onnx');p.parent.mkdir(exist_ok=True);p.exists() or p.write_bytes(requests.get('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',timeout=60).content)" || goto :fail
".venv\Scripts\python.exe" -c "import requests,pathlib;p=pathlib.Path('models/u2net_human_seg.onnx');p.exists() or p.write_bytes(requests.get('https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx',timeout=600).content)" || goto :fail

echo.
echo  Setup complete! Double-click "Start Hookshot.bat" to launch.
echo.
pause
exit /b 0

:ensure
rem %1 = command name, %2 = winget package id
where %1 >nul 2>nul
if not errorlevel 1 (
  echo    %1 already installed
  exit /b 0
)
echo    installing %2 ...
winget install --id %2 -e --accept-source-agreements --accept-package-agreements --silent >nul
if errorlevel 1 echo    winget reported a problem installing %2 - continuing
exit /b 0

:fail
echo.
echo  Setup failed at the step above. Scroll up for the error, fix it, and run setup.bat again.
pause
exit /b 1
