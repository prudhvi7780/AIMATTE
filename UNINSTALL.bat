@echo off
rem Removes the AI MATTE plugin, and if you type YES also the AI server, logs and baked mattes.
cd /d "%~dp0"
title AI MATTE uninstall
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\uninstall.ps1" -All
echo.
pause
