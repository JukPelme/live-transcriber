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
rem Personal settings: config-my-discord.yaml on top of the repo preset, same as DiscordLocal.bat
set "CFG=config-discord.yaml"
if exist "config-my-discord.yaml" set "CFG=config-my-discord.yaml"
"%PY%" selftest_discord.py -c "%CFG%"
pause
