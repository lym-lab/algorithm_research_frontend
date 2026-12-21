@echo off
setlocal
cd /d "%~dp0"
if not defined A046_PYTHON if exist "%~dp0.venv\Scripts\python.exe" set "A046_PYTHON=%~dp0.venv\Scripts\python.exe"
if not defined A046_PYTHON set "A046_PYTHON=%~dp0..\..\A046_DiscreteWM.venv\Scripts\python.exe"
if not exist "%A046_PYTHON%" (echo Python environment missing & exit /b 1)
pushd algorithms\group_a046_discretewm
"%A046_PYTHON%" -m unittest discover -s tests -v
if errorlevel 1 exit /b 1
popd
call corepack.cmd pnpm@10.12.4 test
if errorlevel 1 exit /b 1
call corepack.cmd pnpm@10.12.4 run build
exit /b %errorlevel%
