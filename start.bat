@echo off
REM StudyLens-AI one-click launcher (Windows).
REM Double-click this file to start all local services.
REM Keep this file ASCII-only to avoid codepage parsing issues.

chcp 65001 >nul
cd /d "%~dp0"

echo ====================================
echo  StudyLens-AI one-click start
echo ====================================
echo.
echo Project root: %cd%
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_dev.ps1"

if errorlevel 1 (
    echo.
    echo Start did not complete. See the messages above.
)

echo.
pause
