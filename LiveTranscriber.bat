@echo off
rem Launch the app without a console window.
rem Looks for a venv in: this folder, parent, grandparent, user home. Or set LT_VENV=<path to venv>.
cd /d "%~dp0"
set "PYW="
if defined LT_VENV if exist "%LT_VENV%\Scripts\pythonw.exe" set "PYW=%LT_VENV%\Scripts\pythonw.exe"
if not defined PYW if exist ".venv\Scripts\pythonw.exe" set "PYW=.venv\Scripts\pythonw.exe"
if not defined PYW if exist "..\.venv\Scripts\pythonw.exe" set "PYW=..\.venv\Scripts\pythonw.exe"
if not defined PYW if exist "..\..\.venv\Scripts\pythonw.exe" set "PYW=..\..\.venv\Scripts\pythonw.exe"
if not defined PYW if exist "%USERPROFILE%\.venv\Scripts\pythonw.exe" set "PYW=%USERPROFILE%\.venv\Scripts\pythonw.exe"
if not defined PYW (
    echo venv not found. Looked in: .venv, ..\.venv, ..\..\.venv, %USERPROFILE%\.venv
    echo Set LT_VENV to your venv folder or create .venv here (see README).
    pause
    exit /b 1
)
start "" "%PYW%" -m live_transcriber.app
