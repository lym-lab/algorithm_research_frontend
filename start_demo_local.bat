@echo off
setlocal
cd /d "%~dp0"
start "A046 Backend" cmd /k call "%~dp0start_backend.bat"
start "A046 Frontend" cmd /k call "%~dp0start_frontend.bat"
echo Wait until both services start, then open http://127.0.0.1:5173
start "" http://127.0.0.1:5173