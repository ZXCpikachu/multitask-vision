@echo off
cd /d "%~dp0"
set "MPLCONFIGDIR=%CD%\runs\mpl"
set "TORCH_HOME=%CD%\runs\torch"
set "TEMP=%CD%\runs"
set "TMP=%TEMP%"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" gui.py --weights runs/traffic/detector.pt --source samples/London.mp4 --threshold 0.45
if errorlevel 1 pause


