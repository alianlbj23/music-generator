"""伺服器模式的互動選單：設定密碼、選擇綁定位址、啟動伺服器。

用法：uv run python scripts/server.py（start.bat 選單的「伺服器模式」也是呼叫這支）
只有終端機的 Linux 主機請用專案根目錄的 server.sh。
"""

from __future__ import annotations

import logging
import sys

import questionary

from melody_gen import server_mode
from melody_gen.config import load_config
from melody_gen.errors import UserFacingError
from melody_gen.server_security import MIN_PASSWORD_LEN, load_state

log = logging.getLogger("server_menu")

MANUAL = "手動輸入位址"
BACK = "返回"


def _show_status() -> bool:
    lines, ready = server_mode.describe(load_config().server, load_state(server_mode.STATE_PATH))
    print("\n".join(f"  {line}" for line in lines))
    return ready


def _set_password() -> None:
    print(f"密碼至少 {MIN_PASSWORD_LEN} 個字元；輸入時畫面不會顯示。所有連線的人共用這一組密碼。")
    first = questionary.password("新密碼：").ask()
    if first is None:
        return
    second = questionary.password("再輸入一次：").ask()
    if second is None:
        return
    if first != second:
        print("❌ 兩次輸入的密碼不一樣，沒有變更。")
        return
    server_mode.set_password(first)
    print("✅ 密碼已設定（只儲存雜湊，不儲存密碼本身）。伺服器執行中的話，重新啟動後才生效。")


def _choose_address() -> None:
    found = server_mode.detect_addresses()
    labels = {f"{addr}（{server_mode.KIND_LABELS[kind]}）": addr for addr, kind in found}
    if not found:
        print("偵測不到區域網路或 VPN 的位址，請確認網路或 VPN 已連線，或手動輸入。")
    choice = questionary.select(
        "要讓其他裝置從哪個位址連進來？", choices=[*labels, MANUAL, BACK]
    ).ask()
    if choice is None or choice == BACK:
        return
    if choice == MANUAL:
        address = questionary.text("請輸入這台電腦的 IP（例如 192.168.1.20）：").ask()
        if not address:
            return
    else:
        address = labels[choice]
    kind = server_mode.set_address(address)
    print(f"✅ 綁定位址已設定為 {address.strip()}（{server_mode.KIND_LABELS[kind]}）")


def _run() -> None:
    try:
        server_mode.run_server()
    except KeyboardInterrupt:
        print("\n伺服器已停止。")


ACTIONS = {
    "啟動伺服器": _run,
    "設定／變更登入密碼": _set_password,
    "選擇綁定位址（區域網路或 VPN）": _choose_address,
    "查看目前設定與 Client 網址": _show_status,
}


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    print("伺服器模式：讓區域網路或 VPN 裡的其他裝置，用瀏覽器登入這台電腦的旋律生成器。")
    while True:
        choice = questionary.select("伺服器模式要做什麼？", choices=[*ACTIONS, "離開"]).ask()
        if choice is None or choice == "離開":
            return 0
        try:
            ACTIONS[choice]()
        except UserFacingError as exc:
            print(f"❌ {exc}")
        except OSError as exc:
            log.exception("伺服器模式選單發生錯誤")
            print(f"❌ 讀寫設定或啟動失敗：{exc}")
        print()


if __name__ == "__main__":
    sys.exit(main())
