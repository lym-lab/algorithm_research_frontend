@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   线下演示体检 - 双击本文件即可
echo   看到 [DEMO-READY] 就说明可以上台演示
echo ============================================
echo.
python demo_check.py
echo.
pause
