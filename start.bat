@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import urllib.request,json,sys,webbrowser; a=json.load(urllib.request.urlopen('http://127.0.0.1:8120/health', timeout=2)); sys.exit(1) if a.get('method')!='a120_voice' else webbrowser.open('http://127.0.0.1:8120/#/methods/a120_voice')" 2>nul
  if not errorlevel 1 exit /b 0
)
if not exist .venv\Scripts\python.exe (
  echo Please set up the Python environment in README.md first.
  pause
  exit /b 1
)
if not exist dist\index.html (
  call npm run build
  if errorlevel 1 goto fail
)
echo A120: http://127.0.0.1:8120/#/methods/a120_voice
.venv\Scripts\python.exe algorithms\a120_voice\server.py --open
if not errorlevel 1 exit /b 0
:fail
pause
exit /b 1
