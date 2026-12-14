@echo off
REM Frontend only (http://localhost:5173, proxies /api to the backend on port 5000).  Normally use START_PLANTIFY.bat instead.
cd /d "%~dp0frontend-react"
if not exist node_modules call npm install
call npm run dev
