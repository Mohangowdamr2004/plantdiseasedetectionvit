@echo off
REM Backend only (http://127.0.0.1:5000).  Normally use START_PLANTIFY.bat instead.  Runs from anywhere.
cd /d "%~dp0"
if not exist ".venv-1\Scripts\python.exe" (
  echo .venv-1 not found - run START_PLANTIFY.bat once; it creates and installs the environment.
  pause
  exit /b 1
)
set "PLANTIFY_ENV=development"
set "PLANTIFY_COOKIE_SECURE=0"
".venv-1\Scripts\python.exe" -m backend.app
