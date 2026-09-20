@echo off
rem Discord voice translator with console. Looks for venv like LiveTranscriber.bat does.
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
"%PY%" -c "import discord, discord.ext.voice_recv" 2>nul
if errorlevel 1 (
    echo Installing discord deps...
    "%PY%" -m pip install -e ".[discord]"
)
"%PY%" -c "import qwen_tts" 2>nul
if errorlevel 1 (
    echo Installing voice clone deps (qwen-tts)...
    "%PY%" -m pip install qwen-tts soundfile
)
"%PY%" -m live_transcriber.discord_bot -c config-ja.yaml --debug
pause
