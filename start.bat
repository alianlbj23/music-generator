@echo off
chcp 65001 >nul
setlocal
pushd "%~dp0"
title melody-gen

where uv >nul 2>nul
if errorlevel 1 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    ) else (
        echo [melody-gen] 找不到 uv，正在用官方安裝程式安裝 uv ...
        powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    )
)

where uv >nul 2>nul
if errorlevel 1 (
    echo [melody-gen] uv 安裝失敗，請參考 README 的「安裝」一節手動安裝 uv。
    pause
    exit /b 1
)

echo [melody-gen] 檢查並安裝相依套件（第一次會比較久）...
uv sync --frozen
if errorlevel 1 (
    echo [melody-gen] 安裝相依套件失敗，請確認網路連線後再試一次。
    pause
    exit /b 1
)

uv run --frozen python scripts\menu.py
popd
endlocal
pause
