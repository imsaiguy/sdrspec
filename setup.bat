@echo off
rem sdrspec setup
rem   setup.bat                 install (uses wheels\ if present = offline, otherwise the internet)
rem   setup.bat download [3.x]  on a PC WITH internet: fetch packages into wheels\ for an offline
rem                             install; optional Python version of the lab PC (default: this one)
rem   setup.bat /quiet          no prompts (for scripted installs)
setlocal EnableExtensions
cd /d "%~dp0"
title sdrspec setup
set "QUIET="
if /i "%~1"=="/quiet" set "QUIET=1"

rem ---------------------------------------------------------------- find Python 3.10+
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=py -3"
if not defined PY (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo.
  echo  Python 3.10 or newer was not found.
  echo  Install it from https://www.python.org/downloads/windows/
  echo  - choose "Install for me only" ^(no admin rights needed^)
  echo  - tick "Add python.exe to PATH"
  echo  then run setup.bat again.
  goto :fail
)
for /f "delims=" %%v in ('%PY% -c "import sys; print(*sys.version_info[:2], sep='.')"') do set "PYVER=%%v"
echo Using Python %PYVER%  ^(%PY%^)

if /i "%~1"=="download" goto :download

rem ---------------------------------------------------------------- virtual environment
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
  if errorlevel 1 (
    echo The existing .venv folder was made on another PC - recreating it.
    rmdir /s /q ".venv"
  )
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment in .venv ...
  %PY% -m venv .venv
  if errorlevel 1 goto :fail
)
set "VPY=.venv\Scripts\python.exe"

rem ---------------------------------------------------------------- packages
if exist "wheels\" (
  echo Installing packages from the wheels folder ^(offline^) ...
  "%VPY%" -m pip install --disable-pip-version-check --no-index --find-links wheels -r requirements.txt
) else (
  echo Installing packages from the internet ...
  "%VPY%" -m pip install --disable-pip-version-check -r requirements.txt
)
if errorlevel 1 (
  echo.
  echo  Package installation failed. No internet? On a PC with internet run
  echo      setup.bat download %PYVER%
  echo  then copy the wheels folder here and run setup.bat again.
  goto :fail
)
"%VPY%" -c "import numpy, scipy, matplotlib, pyqtgraph, PySide6, sounddevice" || goto :fail

rem ---------------------------------------------------------------- report
echo.
echo ===================== sdrspec is installed =====================
"%VPY%" -m sdrspec devices
echo.
"%VPY%" -c "import sys; from sdrspec.sources import find_airspyhf_dll as f; sys.exit(0 if f() else 1)" >nul 2>&1
if errorlevel 1 (
  echo To use an Airspy HF+ directly without SDR# installed, copy airspyhf.dll
  echo ^(and libusb-1.0.dll if present^) from an SDR# folder into this folder.
)
echo Start the program any time with run.bat
echo.
if defined QUIET goto :end
choice /c YN /m "Start sdrspec now"
if errorlevel 2 goto :end
start "" ".venv\Scripts\pythonw.exe" -m sdrspec
goto :end

rem ---------------------------------------------------------------- offline package download
:download
set "TARGET=%~2"
if not defined TARGET set "TARGET=%PYVER%"
echo Downloading packages for Python %TARGET% ^(64-bit Windows^) into wheels\ ...
%PY% -m pip download --disable-pip-version-check -r requirements.txt -d wheels --only-binary=:all: --platform win_amd64 --python-version %TARGET%
if errorlevel 1 goto :fail
echo.
echo Done. Copy this whole folder, including wheels\, to the lab PC and run setup.bat there.
echo The lab PC needs Python %TARGET%.
goto :end

:fail
echo.
echo Setup did not complete.
if not defined QUIET pause
exit /b 1

:end
if not defined QUIET pause
exit /b 0
