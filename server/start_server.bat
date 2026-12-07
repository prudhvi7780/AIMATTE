@echo off
rem Starts the AI MATTE AI server. The OFX plugin runs this automatically from
rem %USERPROFILE%\FreeAiMatte\server\start_server.bat when it can't reach the server.
rem
rem ---- Settings (edit the line below, then restart the server) ------------------------
rem   --max-vram-gb 6      GPU memory the AI may use. Default: automatic (6 GB, or your
rem                        card's memory minus 2 GB on cards under 8 GB).
rem   --backend backup     Never try SAM 3; use Grounding DINO + SAM 2.1.
rem   --port 50551         Change only together with Server Port in the plugin.
set AIMATTE_ARGS=
rem ------------------------------------------------------------------------------------

cd /d "%~dp0"
title AI MATTE server
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. Double-click SETUP.bat in the AI MATTE download first.
  pause
  exit /b 1
)
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
".venv\Scripts\python.exe" -I server.py %AIMATTE_ARGS% %*
if errorlevel 1 pause
