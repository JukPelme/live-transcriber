@echo off
rem Запуск приложения без консоли. Двойной клик — и всё.
rem Ожидает venv в .venv рядом (создаётся установкой из README).
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m live_transcriber.app
) else (
    echo Не найден .venv\Scripts\pythonw.exe — сначала установка из README.
    pause
)
