@echo off
rem One-click launcher for Visual Agent (uses the project venv if present)
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist ".venv312\Scripts\python.exe" set "PY=.venv312\Scripts\python.exe"
"%PY%" main.py %*
if errorlevel 1 (
  echo.
  echo Visual Agent exited with an error - see visual_agent.log
  pause
)
