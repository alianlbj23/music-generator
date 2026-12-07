@echo off
rem melody-gen launcher. Keep this file ASCII-only: cmd mis-parses multi-byte
rem lines under "chcp 65001". User-facing (Chinese) messages live in
rem scripts\bat_messages\*.txt and are printed with "call :say <name>".
chcp 65001 >nul
setlocal
title melody-gen
set "HERE=%~dp0"

rem ---- Refuse to run from a WSL folder: Windows and WSL would fight over .venv ----
if /i "%HERE:~0,6%"=="\\wsl$" goto :wsl_folder
if /i "%HERE:~0,15%"=="\\wsl.localhost" goto :wsl_folder
rem Mapped drive letters (e.g. Z:) hide the WSL path, so check for a Linux venv.
if exist "%HERE%.venv\bin\" goto :wsl_folder
findstr /i /c:"linux" "%HERE%.venv\pyvenv.cfg" >nul 2>nul
if not errorlevel 1 goto :wsl_folder

pushd "%HERE%"

where uv >nul 2>nul
if not errorlevel 1 goto :have_uv
if exist "%USERPROFILE%\.local\bin\uv.exe" goto :add_uv_path
call :say uv_installing
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
:add_uv_path
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
where uv >nul 2>nul
if not errorlevel 1 goto :have_uv
call :say uv_failed
goto :fail

:have_uv
call :say syncing
uv sync --frozen
if not errorlevel 1 goto :run_menu
call :say sync_failed
goto :fail

:run_menu
uv run --frozen python scripts\menu.py
popd
endlocal
pause
exit /b 0

:wsl_folder
call :say wsl_folder
endlocal
pause
exit /b 1

:fail
popd
endlocal
pause
exit /b 1

:say
type "%HERE%scripts\bat_messages\%~1.txt"
exit /b 0
