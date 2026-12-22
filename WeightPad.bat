@echo off
rem SPDX-License-Identifier: AGPL-3.0-or-later
rem Copyright (C) 2026 jahames
rem
rem Double-click this file to start WeightPad. The first time, it sets WeightPad up.
rem It only looks for a Python that fits. packaging\windows\start.py does the rest.
setlocal
title WeightPad
set "start=%~dp0packaging\windows\start.py"
if not exist "%start%" goto unzip

rem WeightPad's own Python first: that is the quick way, once it is set up.
set "done="
set python="%LOCALAPPDATA%\weightpad\env\Scripts\python.exe"
if exist %python% call :try %*
if defined done goto end
for %%V in (3.13 3.12 3.14 3.11 3.15) do if not defined done call :launcher %%V %*
if defined done goto end
set python=python
call :try %*
if defined done goto end
set python="%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
if exist %python% call :try %*
if defined done goto end

echo.
echo WeightPad needs Python 3.11 or newer (64-bit), and it wasn't found on this computer.
echo The Python from the Microsoft Store doesn't work for this.
echo.
where /q winget || goto manual
set "answer="
set /p "answer=Install Python 3.13 now? It is free and comes from python.org. (Y/n) "
if /i "%answer%"=="n" goto manual
if /i "%answer%"=="no" goto manual
winget install --id Python.Python.3.13 --exact --source winget --scope user
if not exist %python% goto manual
call :try %*
if defined done goto end

:manual
echo.
echo Get Python from https://www.python.org/downloads/ and install it,
echo then open WeightPad.bat again.
goto failed

:unzip
echo Some of WeightPad's files are missing. If you opened WeightPad.bat inside the .zip file,
echo extract the whole .zip first: right-click it and choose "Extract All...".
goto failed

:launcher
set python=py -%1
shift
call :try %1 %2 %3 %4
exit /b

rem Runs start.py with %python%. Sets "done" unless another Python should be tried.
:try
%python% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul || exit /b
%python% "%start%" %*
set "code=%errorlevel%"
if "%code%"=="0" set "done=yes"
if "%code%"=="1" set "done=failed"
exit /b

:end
if "%done%"=="yes" exit /b 0

:failed
echo.
pause
exit /b 1
