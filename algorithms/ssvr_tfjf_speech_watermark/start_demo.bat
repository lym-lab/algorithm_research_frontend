@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo [demo] 项目目录：%CD%

where python >nul 2>nul
if errorlevel 1 (
  echo [FAIL] 未找到 python，请先安装 Python 3.9+ 并加入 PATH
  pause
  exit /b 1
)

python -c "import numpy, scipy, soundfile, pywt, fastapi, uvicorn, multipart" >nul 2>nul
if errorlevel 1 (
  echo [demo] 依赖不完整，正在安装 requirements.txt ...
  python -m pip install -r requirements.txt
)

python check_env.py
if errorlevel 1 (
  echo [FAIL] 环境自检未通过，请按上面的提示处理后再启动
  pause
  exit /b 1
)

echo [demo] 启动服务，浏览器将自动打开页面 ...
python start_demo.py --port 8000
pause
