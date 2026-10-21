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
rem Voice clone runtime: faster-qwen3-tts (CUDA graphs) or vanilla qwen-tts. They conflict on
rem transformers, so install the fast one only when NEITHER is present - never on top of the other.
"%PY%" -c "import faster_qwen3_tts" 2>nul
if not errorlevel 1 goto tts_ok
"%PY%" -c "import qwen_tts" 2>nul
if not errorlevel 1 goto tts_ok
echo Installing voice clone runtime faster-qwen3-tts...
"%PY%" -m pip install faster-qwen3-tts soundfile
:tts_ok
rem Personal settings: config-my-discord.yaml is gitignored and is applied ON TOP of the repo preset (only keys it has)
set "CFG=config-discord.yaml"
if exist "config-my-discord.yaml" set "CFG=config-my-discord.yaml"
echo Config: %CFG%
"%PY%" -m live_transcriber.discord_bot -c "%CFG%" --debug
pause
