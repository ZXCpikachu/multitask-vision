@echo off
setlocal
cd /d "%~dp0"
title MultiTask Vision
echo Starting MultiTask Vision...
if not exist runs mkdir runs
set "MPLCONFIGDIR=%CD%\runs\mpl"
set "TORCH_HOME=%CD%\runs\torch"
set "TEMP=%CD%\runs"
set "TMP=%TEMP%"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -u -X faulthandler gui.py --weights runs/traffic/detector.pt --source "" --threshold 0.45 2>"runs\app-error.log"
if errorlevel 1 (
  type "runs\app-error.log"
  echo Startup failed. See runs\app-error.log
  pause
)
