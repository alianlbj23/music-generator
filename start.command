#!/bin/bash
# melody-gen 的 macOS 啟動檔：在 Finder 雙擊就會開終端機執行（等同 Windows 的 start.bat）。
# 第一次雙擊如果被擋下：在檔案上按右鍵 →「打開」，或在終端機執行 bash start.command
# 注意：macOS 內建的是 bash 3.2，這裡不能用 bash 4 以後才有的語法（mapfile、${x,,}、關聯陣列…）。
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1

say() { printf '%s\n' "$*"; }

finish() {
  say
  read -r -p "按 Enter 關閉視窗…" _ || true
  exit "$1"
}

# ---- 只支援 Apple 晶片（M1 以後）。Intel Mac 沒有可用的 GPU 加速，相依套件也沒有對應版本 ----
if [ "$(uname -m)" != "arm64" ]; then
  if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then
    say "❌ 終端機目前用 Rosetta（Intel 模式）執行。"
    say "   請到「應用程式 → 工具程式」對「終端機」按右鍵 →「取得資訊」，"
    say "   取消勾選「使用 Rosetta 開啟」，關掉終端機後再雙擊一次 start.command。"
  else
    say "❌ 這台 Mac 是 Intel 處理器，目前只支援 Apple 晶片（M1 以後）的 Mac。"
  fi
  finish 1
fi

# ---- Xcode Command Line Tools：提供 git，以及編譯少數沒有 Mac 預編版的套件 ----
if ! xcode-select -p >/dev/null 2>&1; then
  say "需要先安裝 Apple 的「Xcode Command Line Tools」（免費，約 1 GB）。"
  say "接下來會跳出安裝視窗，請按「安裝」；裝好之後再雙擊一次 start.command。"
  xcode-select --install >/dev/null 2>&1 || true
  finish 1
fi

# 從 Finder 雙擊時 PATH 很精簡，補上 uv 與 Homebrew 的標準位置
for dir in "$HOME/.local/bin" /opt/homebrew/bin /usr/local/bin; do
  case ":$PATH:" in
    *":$dir:"*) ;;
    *) [ -d "$dir" ] && PATH="$dir:$PATH" ;;
  esac
done
export PATH

if ! command -v uv >/dev/null 2>&1; then
  say "第一次使用：安裝 uv（Python 套件管理工具）…"
  # 先下載成檔案再執行：用管線（curl | sh）的話，下載失敗也會被當成成功
  installer="$(mktemp "${TMPDIR:-/tmp}/uv-install.XXXXXX")" || finish 1
  if ! curl -LsSf --max-time 300 -o "$installer" https://astral.sh/uv/install.sh; then
    rm -f "$installer"
    say "❌ 下載 uv 安裝程式失敗，請確認網路連線後再試一次。"
    finish 1
  fi
  if ! sh "$installer"; then
    rm -f "$installer"
    say "❌ 安裝 uv 失敗，請把上面的訊息截圖回報。"
    finish 1
  fi
  rm -f "$installer"
  PATH="$HOME/.local/bin:$PATH"
  export PATH
  if ! command -v uv >/dev/null 2>&1; then
    say "❌ 安裝 uv 後還是找不到它。請關掉終端機，再雙擊一次 start.command。"
    finish 1
  fi
fi

say "檢查並安裝相依套件（第一次需要幾分鐘）…"
if ! uv sync --frozen; then
  say "❌ 安裝相依套件失敗，請確認網路連線後再試一次。"
  finish 1
fi

uv run --frozen python scripts/menu.py
finish 0
