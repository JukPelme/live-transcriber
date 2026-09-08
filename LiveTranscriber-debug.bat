@echo off
rem То же приложение, но с консолью: видно ошибки при запуске.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m live_transcriber.app
pause
