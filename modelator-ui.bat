@echo off
REM modelator web UI: http://127.0.0.1:8093/ (setup, settings, chat, tests, stats). Loads the engine with the saved
REM settings once the model files are set up (Setup page); the engine API is then at http://127.0.0.1:8092/v1.
REM Closing this window stops the UI and the engine (frees the GPUs and the RAM).
REM Usage: modelator-ui.bat [mode]     (drafting preset for the first load: confidence (default), draft1, draft2, off)
REM        modelator-ui.bat --no-load  (open the UI without loading the model)
setlocal
cd /d %~dp0
if not exist .venv\Scripts\python.exe ( echo Run setup.bat first. & exit /b 1 )
set ARGS=--open
if "%1"=="--no-load" (set ARGS=--open --no-load) else if not "%1"=="" (set ARGS=--open --mode %1)
.venv\Scripts\python.exe -I server\ui_server.py %ARGS%
endlocal
