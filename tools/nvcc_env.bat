@echo off
REM Sets up the MSVC + CUDA environment for nvcc (the same lookup as build.bat), then runs the given command.
REM Usage: tools\nvcc_env.bat nvcc ...   (CUDA_PATH must point at the CUDA toolkit; VCVARS may name vcvars64.bat)
setlocal enabledelayedexpansion
where cl >nul 2>nul
if errorlevel 1 (
  if "%VCVARS%"=="" (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
  )
  call "!VCVARS!" >nul || exit /b 1
)
set "PATH=%CUDA_PATH%\bin;%PATH%"
%*
