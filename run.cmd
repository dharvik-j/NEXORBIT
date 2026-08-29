@echo off
rem ===========================================================================
rem  NOACK - start the orbital command center.
rem
rem  Double-click this file, or run it from a terminal. It checks that the
rem  frontend dependencies and the scenario bundle are present, starts the dev
rem  server, and opens a browser at it.
rem
rem  Nothing here needs the network and nothing needs a credential.
rem ===========================================================================
setlocal
title NOACK - Orbital Command Center
cd /d "%~dp0"

call :find_npm
if not defined NPM goto :no_node

rem Not inlined into an `if (...)` block on purpose: %RC% inside a parenthesised
rem block is expanded when the block is PARSED, before `set` has run, so the
rem failure check would silently always pass.
if not exist "web\node_modules\vite" call :npm_install
if errorlevel 1 goto :npm_failed

if not exist "web\public\data\manifest.json" goto :no_bundle
if not exist "web\public\data\states.f32" goto :no_bundle
if not exist "web\public\data\fragments.f32" goto :no_bundle

echo.
echo   ---------------------------------------------------------------
echo     NOACK - Orbital Command Center
echo.
echo     Opening   http://localhost:5180
echo     Stop it   press Ctrl+C in this window
echo   ---------------------------------------------------------------
echo.

rem Give vite a few seconds to bind the port before the browser asks for it.
rem `ping` rather than `timeout` because timeout fails when stdin is redirected.
start "" /min cmd /c "ping -n 5 127.0.0.1 >nul & start "" http://localhost:5180"

pushd web
call "%NPM%" run dev
popd
goto :eof

rem ---------------------------------------------------------------------------
:npm_install
echo.
echo   Installing frontend dependencies. This happens once and takes a minute.
echo.
pushd web
call "%NPM%" install
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%

:find_npm
set "NPM="
set "NODEDIR="
if exist "%ProgramFiles%\nodejs\npm.cmd" set "NODEDIR=%ProgramFiles%\nodejs"
if not defined NODEDIR if exist "%ProgramFiles(x86)%\nodejs\npm.cmd" set "NODEDIR=%ProgramFiles(x86)%\nodejs"
if not defined NODEDIR if exist "%LOCALAPPDATA%\Programs\nodejs\npm.cmd" set "NODEDIR=%LOCALAPPDATA%\Programs\nodejs"
rem npm.cmd shells out to `node`, so locating npm by absolute path is not enough:
rem if the Node folder is not on PATH, npm starts and then dies with
rem "'node' is not recognized". Put the folder we found on PATH for this process.
if defined NODEDIR set "PATH=%NODEDIR%;%PATH%"
if defined NODEDIR set "NPM=%NODEDIR%\npm.cmd"
if not defined NPM where npm >nul 2>&1 && set "NPM=npm"
goto :eof

:no_node
echo.
echo   Node.js was not found.
echo.
echo   NOACK's command center is a Vite / React / three.js app and needs it.
echo   Install the LTS build from https://nodejs.org and run this file again.
echo.
pause
exit /b 1

:npm_failed
echo.
echo   `npm install` failed. The message above says why - usually no network,
echo   or a proxy in the way. Nothing else in this project needs the network.
echo.
pause
exit /b 1

:no_bundle
echo.
echo   The scenario bundle is missing from web\public\data.
echo.
echo   Run  rebuild-scenario.cmd  first. It writes the eight files the command
echo   center loads: six JSON documents and two binary state buffers.
echo.
pause
exit /b 1
