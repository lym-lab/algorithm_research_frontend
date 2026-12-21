@echo off
setlocal
cd /d "%~dp0"
call corepack.cmd pnpm@10.12.4 run dev --port 5173 --strictPort
exit /b %errorlevel%
