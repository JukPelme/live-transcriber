@echo off
rem Self-test of the Discord translator (see selftest_discord.py and DISCORD-LOCAL.md)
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
rem Self-test without partners: real models, recorded voices. Nothing goes to Discord or the mic.
rem Config and settings as in the Discord window (DiscordApp.bat): the config chosen there,
rem otherwise config-my-discord.yaml on top of the repo preset; window settings (model, voice,
rem streaming, voice separation) on top. Only the config: add --no-window-settings
"%PY%" selftest_discord.py %*
pause
