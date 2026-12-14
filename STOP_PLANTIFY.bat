@echo off
REM Stops ONLY the backend / frontend processes that START_PLANTIFY.bat started (verified by PID + command line);
REM unrelated Python or Node programs are never touched.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\plantify_launcher.ps1" stop
ping -n 4 127.0.0.1 >nul
