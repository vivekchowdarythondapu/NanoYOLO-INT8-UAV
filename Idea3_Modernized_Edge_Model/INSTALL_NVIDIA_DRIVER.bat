@echo off
title NVIDIA Driver Install - Team 12
rem Self-elevating: if not admin, relaunch itself elevated (you get ONE UAC prompt).
rem Then: kills stuck setup processes from previous attempt, installs driver 621.14
rem silently (no -clean), 25-minute hard timeout, logs everything.

fltmc >nul 2>&1
if errorlevel 1 (
    echo Requesting administrator rights...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

echo ============================================
echo  Installing NVIDIA driver 621.14 (notebook)
echo  - killing any stuck installer processes
echo  - silent install, no -clean, 25 min timeout
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\vivek\chowdary\AppData\Local\Temp\opencode\retry_driver_install.ps1"

echo.
echo ============ RESULT LOG ============
type "C:\vivek\chowdary\AppData\Local\Temp\opencode\driver_install.log"
echo.
echo When done, you can close this window.
pause
