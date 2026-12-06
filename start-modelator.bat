@echo off
REM modelator API server only (no UI): http://127.0.0.1:8092/v1/chat/completions (OpenAI-compatible, greedy, one
REM request at a time). Uses the settings in modelator.json (model paths, context, ...; see docs\SETTINGS.md).
REM Usage: start-modelator.bat [mode]
REM   confidence  up to 2 MTP drafts a step, the second only when the draft head is confident (default)
REM   draft1      1 draft a step (slightly faster on plain prose)
REM   draft2      2 drafts a step
REM   off         no drafting
REM Every mode gives the same replies; switch while running with  POST /api/settings {"mode": "draft1"}.
setlocal
cd /d %~dp0
if not exist .venv\Scripts\python.exe ( echo Run setup.bat first. & exit /b 1 )
set MODE=%1
if "%MODE%"=="" set MODE=confidence
.venv\Scripts\python.exe -I server\serve.py --mode %MODE%
endlocal
