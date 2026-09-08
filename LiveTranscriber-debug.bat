@echo off
rem Same app, but with a console: startup errors are visible.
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
echo Using %PY%
"%PY%" -m live_transcriber.app
pause
