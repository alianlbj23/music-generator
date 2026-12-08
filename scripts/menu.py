"""melody-gen 主選單（start.bat 會呼叫這支）。"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import questionary

from melody_gen import updater
from melody_gen.config import PROJECT_ROOT, load_config

SCRIPTS = Path(__file__).resolve().parent

CHOICES = {
    "1. 啟動旋律生成器（自動開瀏覽器）": "app",
    "2. 檢查更新並更新": "update",
    "3. 檢查環境": "check",
    "4. 安裝／修復音訊工具": "audio",
    "5. 安裝／修復轉譜工具": "yourmt3",
    "6. 伺服器模式（讓其他裝置用瀏覽器連線）": "server",
    "0. 離開": "exit",
}


def _run_python(args: list[str]) -> int:
    """在同一個 uv 環境下執行子程式，Ctrl+C 只中斷子程式、回到選單。"""
    try:
        return subprocess.run([sys.executable, *args], cwd=PROJECT_ROOT).returncode
    except KeyboardInterrupt:
        print("\n已中斷，回到選單。")
        return 130


def _banner() -> None:
    current = updater.current_version()
    print("=" * 50)
    print(f"  🎵 旋律生成器 melody-gen  v{current}")
    print("=" * 50)
    try:
        repo = load_config().update.github_repo
    except ValueError as exc:
        print(f"⚠️ 設定檔有誤：{exc}")
        return
    latest = updater.check_for_update(repo, current)
    if latest:
        print(f"🔔 有新版本 {latest}！可以選「2. 檢查更新並更新」。")
    print()


def _update() -> None:
    ok, message = updater.update_project(PROJECT_ROOT)
    print(("✅ " if ok else "❌ ") + message)


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    _banner()
    while True:
        answer = questionary.select("請選擇：", choices=list(CHOICES)).ask()
        action = CHOICES.get(answer or "0. 離開", "exit")
        if action == "exit":
            print("再見！")
            return 0
        if action == "app":
            print("啟動中…第一次啟動需要下載模型，請稍候。要結束請在這個視窗按 Ctrl+C。")
            _run_python(["-m", "melody_gen.app", "--inbrowser"])
        elif action == "update":
            _update()
        elif action == "check":
            _run_python([str(SCRIPTS / "check_env.py")])
        elif action == "audio":
            _run_python([str(SCRIPTS / "setup_audio.py")])
        elif action == "yourmt3":
            _run_python([str(SCRIPTS / "setup_yourmt3.py")])
        elif action == "server":
            _run_python([str(SCRIPTS / "server.py")])
        print()


if __name__ == "__main__":
    sys.exit(main())
