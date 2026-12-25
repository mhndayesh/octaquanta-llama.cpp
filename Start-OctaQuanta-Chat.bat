@echo off
setlocal
title OctaQuanta Chat Launcher
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\octaquanta\octaquanta-launch.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [OctaQuanta] Launcher exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
