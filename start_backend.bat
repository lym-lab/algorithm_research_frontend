@echo off
setlocal
cd /d "%~dp0"
if not defined A046_PYTHON if exist "%~dp0.venv\Scripts\python.exe" set "A046_PYTHON=%~dp0.venv\Scripts\python.exe"
if not defined A046_PYTHON set "A046_PYTHON=%~dp0..\..\A046_DiscreteWM.venv\Scripts\python.exe"
if not exist "%A046_PYTHON%" (echo Python environment missing & exit /b 1)
cd algorithms\group_a046_discretewm
if not defined A046_ALLOWED_ORIGINS set "A046_ALLOWED_ORIGINS=http://127.0.0.1:5173,http://localhost:5173"
"%A046_PYTHON%" -m deploy.stage4.serve --host 127.0.0.1 --port 8000
exit /b %errorlevel%
