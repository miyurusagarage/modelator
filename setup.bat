@echo off
REM Creates the Python environment for the server and the UI (.venv) and installs what they need.
REM Usage: setup.bat [dev]   (dev also installs numpy, gguf and requests for ref_impl\ and bench\)
setlocal
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv) || ( echo setup.bat: Python 3.10+ not found & exit /b 1 )
)
set REQ=requirements.txt
if "%1"=="dev" set REQ=requirements-dev.txt
.venv\Scripts\python.exe -m pip install --upgrade pip >nul
.venv\Scripts\python.exe -m pip install -r %REQ% || exit /b 1
echo Done. Start the UI with modelator-ui.bat
endlocal
