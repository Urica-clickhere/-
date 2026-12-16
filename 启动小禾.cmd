@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "A22PY=%~dp0.venv\Scripts\python.exe"
if not exist "%A22PY%" set "A22PY=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if not exist "%A22PY%" set "A22PY=python"
"%A22PY%" -B -X utf8 "run.py" %*
if errorlevel 1 pause
