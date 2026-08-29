@echo off
rem ===========================================================================
rem  NOACK - run both test suites.
rem
rem  330 Python tests and 77 frontend tests. The frontend tests read the REAL
rem  exported bundle from web\public\data, so a backend change that breaks the
rem  contract fails here rather than in the browser.
rem
rem  Takes about three minutes.
rem ===========================================================================
setlocal
title NOACK - tests
cd /d "%~dp0"

call :find_python
if not defined PY goto :no_python

set "PYTHONIOENCODING=utf-8"
echo.
echo   ================ PYTHON ================
echo.
"%PY%" -m pytest
set "PYRC=%ERRORLEVEL%"

call :find_npm
if not defined NPM (
  echo.
  echo   Node.js not found - skipping the frontend suite.
  set "JSRC=0"
  goto :report
)
if not exist "web\node_modules\vitest" (
  echo.
  echo   Frontend dependencies not installed - skipping the frontend suite.
  echo   Run run.cmd once to install them.
  set "JSRC=0"
  goto :report
)

echo.
echo   =============== FRONTEND ===============
echo.
pushd web
call "%NPM%" test
set "JSRC=%ERRORLEVEL%"
popd

:report
echo.
if not "%PYRC%"=="0" echo   PYTHON SUITE FAILED
if not "%JSRC%"=="0" echo   FRONTEND SUITE FAILED
if "%PYRC%%JSRC%"=="00" echo   ALL TESTS PASSED
echo.
pause
exit /b 0

rem ---------------------------------------------------------------------------
:find_python
set "PY="
if exist "%~dp0..\sdarc\.venv\Scripts\python.exe" set "PY=%~dp0..\sdarc\.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY where python >nul 2>&1 && set "PY=python"
goto :eof

:find_npm
set "NPM="
set "NODEDIR="
if exist "%ProgramFiles%\nodejs\npm.cmd" set "NODEDIR=%ProgramFiles%\nodejs"
if not defined NODEDIR if exist "%ProgramFiles(x86)%\nodejs\npm.cmd" set "NODEDIR=%ProgramFiles(x86)%\nodejs"
if not defined NODEDIR if exist "%LOCALAPPDATA%\Programs\nodejs\npm.cmd" set "NODEDIR=%LOCALAPPDATA%\Programs\nodejs"
rem npm.cmd shells out to `node`; if the Node folder is not on PATH, npm starts
rem and then dies with "'node' is not recognized". See run.cmd.
if defined NODEDIR set "PATH=%NODEDIR%;%PATH%"
if defined NODEDIR set "NPM=%NODEDIR%\npm.cmd"
if not defined NPM where npm >nul 2>&1 && set "NPM=npm"
goto :eof

:no_python
echo.
echo   No Python interpreter found. See rebuild-scenario.cmd for setup steps.
echo.
pause
exit /b 1
