@echo off
rem AI MATTE setup: double-click this file. It does everything:
rem   - installs Python 3.12 if it is missing (official python.org installer, this user only)
rem   - installs the AI server and its libraries, downloads the AI models
rem   - installs the plugin for Nuke and DaVinci Resolve (click Yes when Windows asks)
rem Run it again any time to repair or update; it skips what is already done.
cd /d "%~dp0"
title AI MATTE setup
echo.
echo  ===============================================================
echo   AI MATTE setup
echo   First time: about 11 GB download, 15-40 minutes. Keep this
echo   window open. Click "Yes" when Windows asks for permission.
echo  ===============================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_server.ps1" %*
if errorlevel 1 goto failed
echo.
echo [Plugin] Installing the AI MATTE plugin (click Yes when Windows asks)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_plugin.ps1"
if errorlevel 1 goto failed
echo.
echo  ===============================================================
echo   DONE. Open Nuke (Tab, type AI MATTE) or DaVinci Resolve
echo   (Effects, OpenFX, AI, AI MATTE). Restart them if they are open.
echo  ===============================================================
echo.
pause
exit /b 0
:failed
echo.
echo  Setup stopped with an error (see the red text above).
echo  Fix it and double-click SETUP.bat again; it continues where it stopped.
echo  Help: docs\INSTALL.md, section "Problems and fixes".
echo.
pause
exit /b 1
