@echo off
rem Local translator mode: no Discord bot, audio via Voicemeeter devices. See DISCORD-LOCAL.md
cd /d "%~dp0"
set "PY="
if defined LT_VENV if exist "%LT_VENV%\Scripts\python.exe" set "PY=%LT_VENV%\Scripts\python.exe"
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not defined PY if exist "..\..\.venv\Scripts\python.exe" set "PY=..\..\.venv\Scripts\python.exe"
if not defined PY if exist "%USERPROFILE%\.venv\Scripts\python.exe" set "PY=%USERPROFILE%\.venv\Scripts\python.exe"
if not defined PY (
    echo venv not found. Looked in: .venv, ..\.venv, ..\..\.venv, %USERPROFILE%\.venv
    pause
    exit /b 1
)
if "%1"=="devices" (
    "%PY%" -m live_transcriber.discord_bot --list-devices
    pause
    exit /b 0
)
"%PY%" -c "import qwen_tts" 2>nul
if errorlevel 1 (
    echo Installing voice clone deps (qwen-tts)...
    "%PY%" -m pip install qwen-tts soundfile
)
"%PY%" -m live_transcriber.discord_bot -c config-ja.yaml --local --debug
pause
