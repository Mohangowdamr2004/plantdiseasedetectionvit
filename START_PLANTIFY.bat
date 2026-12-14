@echo off
REM ===========================================================================================
REM  PLANTIFY - one command to start everything (double-click, or run .\START_PLANTIFY.bat).
REM  Checks Python 3.11 and .venv-1 (repairs / installs packages when needed), checks Node.js,
REM  starts the backend (Flask) and the frontend (React/Vite) and opens http://localhost:5173
REM  Keep this window open.  Press Q or Ctrl+C - or close the window - to stop both servers.
REM ===========================================================================================
title Plantify launcher
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\plantify_launcher.ps1" start %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo Plantify did not start correctly ^(exit code %RC%^). Read the message above and the logs in "%~dp0logs".
  pause
)
exit /b %RC%
