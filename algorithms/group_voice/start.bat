@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
if errorlevel 1 goto fail
set PY=.venv\Scripts\python.exe
%PY% -c "import torch,scipy,vosk,espeakng_loader" 2>nul
if errorlevel 1 (
 %PY% -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
 if errorlevel 1 goto fail
 %PY% -m pip install -r requirements.txt
 if errorlevel 1 goto fail
)
%PY% app.py
pause
exit /b
:fail
echo Install Python 3.12 x64 with launcher and check your network.
pause
