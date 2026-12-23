@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not defined MASKMARK_PYTHON if exist "algorithms\group_a073_maskmark\.venv\Scripts\python.exe" set "MASKMARK_PYTHON=%CD%\algorithms\group_a073_maskmark\.venv\Scripts\python.exe"
if not defined MASKMARK_PYTHON if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "MASKMARK_PYTHON=%CONDA_PREFIX%\python.exe"
if not defined MASKMARK_PYTHON if exist "D:\Program\Anaconda3\envs\maskmark\python.exe" set "MASKMARK_PYTHON=D:\Program\Anaconda3\envs\maskmark\python.exe"
if not defined MASKMARK_PYTHON if exist "%USERPROFILE%\anaconda3\envs\maskmark\python.exe" set "MASKMARK_PYTHON=%USERPROFILE%\anaconda3\envs\maskmark\python.exe"
if not defined MASKMARK_PYTHON if exist "%USERPROFILE%\miniconda3\envs\maskmark\python.exe" set "MASKMARK_PYTHON=%USERPROFILE%\miniconda3\envs\maskmark\python.exe"
if not defined MASKMARK_PYTHON set "MASKMARK_PYTHON=python"
"%MASKMARK_PYTHON%" -B "scripts\launch_maskmark.py" %*
if errorlevel 1 pause
