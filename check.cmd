@echo off
cd /d "%~dp0"
py -3.12 -X utf8 algorithms\soundprint\launch.py check %*
if errorlevel 1 (pause & exit /b 1)
echo OK
pause
