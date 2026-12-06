@echo off
REM Prepare and launch SAM Particle Counter (Windows).
REM Double-click this file in Explorer. The work is done by run_windows.ps1.
REM NOTE: keep this file ASCII only, and keep the commands inside the block:
REM cmd.exe reads a .bat file while running it, and an update can rewrite it.
(
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_windows.ps1" %*
    if errorlevel 1 pause
    exit /b
)
