@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
set "PY="
if exist "%ROOT%.venv\Scripts\python.exe" set "PY=%ROOT%.venv\Scripts\python.exe"
if not defined PY if defined LORA_STUDIO_PYTHON set "PY=%LORA_STUDIO_PYTHON%"
if not defined PY set "PY=python"
cd /d "%ROOT%"
echo Using python: %PY%
"%PY%" app.py %*
if errorlevel 1 pause
endlocal
