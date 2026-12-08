#!/usr/bin/env bash
# melody-gen 伺服器模式選單（給只有終端機的 Linux 主機用；macOS 也可以用，bash 3.2 相容）。
# 用法：bash server.sh
# 在 Windows 上請改用 start.bat 選單的「伺服器模式」；Mac 也可以用 start.command 選單的「伺服器模式」。
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE" || exit 1

PY=(uv run --frozen python -X utf8)

say() { printf '%s\n' "$*"; }

# ---- 不要在 WSL 裡對 Windows 磁碟上的專案執行：會和 Windows 搶同一個 .venv ----
if grep -qi microsoft /proc/version 2>/dev/null && [[ "$HERE" == /mnt/* ]]; then
  say "❌ 這個資料夾在 Windows 磁碟上（$HERE）。"
  say "   從 WSL 執行會和 Windows 搶同一個 .venv，請改在 Windows 用 start.bat，"
  say "   或把專案另外 clone 到 WSL 自己的資料夾（例如 ~/melody-gen）。"
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  if [[ -x "$HOME/.local/bin/uv" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    say "❌ 找不到 uv。請先安裝：https://docs.astral.sh/uv/getting-started/installation/"
    say "   安裝後重新開啟終端機，再執行一次 bash server.sh"
    exit 1
  fi
fi

say "檢查並安裝相依套件（第一次需要幾分鐘）…"
if ! uv sync --frozen; then
  say "❌ 安裝相依套件失敗，請確認網路連線後再試一次。"
  exit 1
fi

show_status() {
  "${PY[@]}" -m melody_gen.server_mode status
}

set_password() {
  local first second
  say "密碼至少 10 個字元；輸入時畫面不會顯示。所有連線的人共用這一組密碼。"
  IFS= read -r -s -p "新密碼：" first || { say; return; }
  say
  IFS= read -r -s -p "再輸入一次：" second || { say; return; }
  say
  if [[ "$first" != "$second" ]]; then
    say "❌ 兩次輸入的密碼不一樣，沒有變更。"
    return
  fi
  # 經由標準輸入傳給 Python，密碼不會出現在命令列參數（ps 看不到）或 shell 歷史紀錄
  printf '%s\n' "$first" | "${PY[@]}" -m melody_gen.server_mode set-password
  first="" second=""
}

choose_address() {
  local lines=() options=() line addr manual="手動輸入位址" back="返回" choice
  while IFS= read -r line; do
    [[ -n "$line" ]] && lines+=("$line")
  done < <("${PY[@]}" -m melody_gen.server_mode addresses 2>/dev/null | tr -d '\r')
  if ((${#lines[@]} == 0)); then
    say "偵測不到區域網路或 VPN 的位址，請確認網路或 VPN 已連線，或手動輸入。"
  fi
  for line in "${lines[@]+"${lines[@]}"}"; do
    options+=("${line%%$'\t'*}（${line#*$'\t'}）")
  done
  options+=("$manual" "$back")
  say "要讓其他裝置從哪個位址連進來？"
  select choice in "${options[@]}"; do
    [[ -n "${choice:-}" ]] && break
    say "請輸入選項前面的數字。"
  done
  [[ -z "${choice:-}" || "$choice" == "$back" ]] && return
  if [[ "$choice" == "$manual" ]]; then
    IFS= read -r -p "請輸入這台電腦的 IP（例如 192.168.1.20）：" addr || return
    [[ -z "$addr" ]] && return
  else
    addr="${choice%%（*}"
  fi
  # 位址由 Python 端驗證（只接受區網／VPN 的 IPv4）；用 -- 避免被當成選項
  "${PY[@]}" -m melody_gen.server_mode set-address -- "$addr"
}

run_server() {
  "${PY[@]}" -m melody_gen.server_mode run
}

say
say "🎵 melody-gen 伺服器模式"
say "讓區域網路或 VPN 裡的其他裝置，用瀏覽器登入這台主機的旋律生成器。"

PS3="請輸入數字後按 Enter："
MENU=(
  "啟動伺服器"
  "設定／變更登入密碼"
  "選擇綁定位址（區域網路或 VPN）"
  "查看目前設定與 Client 網址"
  "檢查環境（Python、顯示卡）"
  "安裝／修復音訊工具（試聽用）"
  "安裝／修復轉譜工具（mp3 轉旋律用）"
  "離開"
)

while true; do
  say
  select item in "${MENU[@]}"; do
    case "$REPLY" in
      1) run_server ;;
      2) set_password ;;
      3) choose_address ;;
      4) show_status ;;
      5) "${PY[@]}" scripts/check_env.py ;;
      6) "${PY[@]}" scripts/setup_audio.py ;;
      7) "${PY[@]}" scripts/setup_yourmt3.py ;;
      8) say "再見！"; exit 0 ;;
      *) say "請輸入 1 到 ${#MENU[@]} 的數字。" ;;
    esac
    break
  done || { say; exit 0; }  # Ctrl+D
done
