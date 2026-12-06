@echo off
REM Build modelator.exe (CLI, used by the tests) and modelator.dll (used by the server).
REM Usage: build.bat [release|debug] [exe|dll]
REM Needs: the CUDA toolkit (12.8 or newer; CUDA_PATH points at it, as its installer sets) and the Visual Studio 2022
REM C++ build tools (found with vswhere; or run this from a "x64 Native Tools" prompt).
REM Options (environment variables):
REM   OUTDIR      output folder (default build)
REM   CUDA_ARCH   GPU architectures, e.g. "86 89 120" (default "86 120": RTX 30xx and RTX 50xx; 89 = RTX 40xx,
REM               80/90 = A100/H100; only 86 and 120 have been tested)
REM   VCVARS      full path of vcvars64.bat, if vswhere cannot find it
setlocal enabledelayedexpansion
cd /d %~dp0

where cl >nul 2>nul
if errorlevel 1 (
  if "%VCVARS%"=="" (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
      for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
    )
  )
  if "!VCVARS!"=="" ( echo build.bat: Visual Studio C++ build tools not found; set VCVARS to vcvars64.bat & exit /b 1 )
  call "!VCVARS!" >nul || exit /b 1
)
if "%CUDA_PATH%"=="" ( echo build.bat: CUDA_PATH is not set; point it at the CUDA toolkit & exit /b 1 )
if not exist "%CUDA_PATH%\bin\nvcc.exe" ( echo build.bat: no nvcc.exe in %CUDA_PATH%\bin & exit /b 1 )
set "PATH=%CUDA_PATH%\bin;%PATH%"

if "%OUTDIR%"=="" set OUTDIR=build
if not exist %OUTDIR% mkdir %OUTDIR%
if "%CUDA_ARCH%"=="" set CUDA_ARCH=86 120
set ARCH=
for %%a in (%CUDA_ARCH%) do set ARCH=!ARCH! -gencode arch=compute_%%a,code=sm_%%a
set OPT=-O3 -lineinfo
if "%1"=="debug" set OPT=-O0 -G
set COMMON=%OPT% -std=c++17 -Xcompiler "/O2 /EHsc /MD" %ARCH% -Isrc -diag-suppress 550
echo building into %OUTDIR% for sm %CUDA_ARCH%
if not "%2"=="dll" nvcc %COMMON% src\main.cu src\engine.cu src\gguf.cpp src\sysutil.cpp -o %OUTDIR%\modelator.exe -lcudart_static || exit /b 1
if not "%2"=="exe" nvcc %COMMON% -shared src\capi.cu src\engine.cu src\gguf.cpp src\sysutil.cpp -o %OUTDIR%\modelator.dll -lcudart_static || exit /b 1
endlocal
