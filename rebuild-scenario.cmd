@echo off
rem ===========================================================================
rem  NOACK - rebuild the frozen scenario bundle.
rem
rem  Runs the whole backend: catalogue ingestion, SGP4 sampling, the Phase 2/3
rem  uncertainty model, conjunction screening, the Phase 5 mitigation search,
rem  the solved failure case and the fragment cascade. Writes the eight files
rem  the command center loads into web\public\data.
rem
rem  Takes about 45 seconds from cache, or a few minutes if it has to fetch the
rem  catalogue from CelesTrak.
rem
rem    rebuild-scenario.cmd            fetch fresh data from CelesTrak
rem    rebuild-scenario.cmd offline    build from outputs\catalog_cache only
rem ===========================================================================
setlocal
title NOACK - rebuild scenario bundle
cd /d "%~dp0"

call :find_python
if not defined PY goto :no_python

"%PY%" -c "import noack, numpy, sgp4, sklearn, scipy" >nul 2>&1
if errorlevel 1 goto :no_deps

set "PYTHONIOENCODING=utf-8"
if /i "%~1"=="offline" (
  set "NOACK_OFFLINE=1"
  echo.
  echo   Building from the local catalogue cache. No network will be used.
) else (
  echo.
  echo   Fetching the catalogue from CelesTrak. Pass `offline` to skip this
  echo   and build from outputs\catalog_cache instead.
)
echo.

pushd experiments\phase6
"%PY%" build_scenario.py
set "RC=%ERRORLEVEL%"
popd

if not "%RC%"=="0" goto :build_failed
echo.
echo   Bundle written to web\public\data. Start the app with run.cmd
echo.
pause
exit /b 0

rem ---------------------------------------------------------------------------
:find_python
rem The project is pip-installed in editable mode into the sibling venv, so that
rem interpreter is the one that can import `noack` without any PYTHONPATH.
set "PY="
if exist "%~dp0..\sdarc\.venv\Scripts\python.exe" set "PY=%~dp0..\sdarc\.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY where python >nul 2>&1 && set "PY=python"
goto :eof

:no_python
echo.
echo   No Python interpreter found.
echo.
echo   NOACK needs Python 3.11 or newer. Install it from https://python.org,
echo   then from this folder run:
echo.
echo       python -m venv .venv
echo       .venv\Scripts\pip install -e ".[dev]"
echo.
pause
exit /b 1

:no_deps
echo.
echo   Found Python at:
echo       %PY%
echo   but it cannot import the project and its dependencies.
echo.
echo   The package is installed in EDITABLE mode, which bakes in an absolute
echo   path - so this breaks if the folder was moved or copied. Reinstall it:
echo.
echo       "%PY%" -m pip install -e ".[dev]"
echo.
pause
exit /b 1

:build_failed
echo.
echo   The build failed. The traceback above says why. If it is a network
echo   error, re-run as:  rebuild-scenario.cmd offline
echo.
pause
exit /b 1
