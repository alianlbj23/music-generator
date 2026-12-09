"""伺服器模式：讓區域網路／VPN 內的其他裝置用瀏覽器登入使用旋律生成器。

給選單用的函式，以及給 server.sh 用的非互動指令：
    python -m melody_gen.server_mode status         顯示目前設定（回傳碼 0 = 可以啟動）
    python -m melody_gen.server_mode addresses      列出這台電腦可以綁定的位址
    python -m melody_gen.server_mode set-address IP 設定綁定位址
    python -m melody_gen.server_mode set-password   從標準輸入讀一行當作新密碼（不經過命令列參數）
    python -m melody_gen.server_mode run            啟動伺服器
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace

from starlette.middleware import Middleware

from melody_gen.config import PROJECT_ROOT, ServerConfig, load_config
from melody_gen.errors import ProcessingError, UserFacingError
from melody_gen.server_security import (
    ClientAddressMiddleware,
    ServerState,
    classify_bind_address,
    filter_bindable,
    hash_password,
    load_state,
    make_auth,
    save_state,
)

log = logging.getLogger(__name__)

# data/ 不進 git（見 .gitignore），密碼雜湊、憑證與私鑰都放這裡
STATE_PATH = PROJECT_ROOT / "data" / "server.json"
TLS_DIR = PROJECT_ROOT / "data" / "tls"

KIND_LABELS = {"lan": "區域網路", "vpn": "VPN／100.64.x.x，例如 Tailscale", "loopback": "本機"}
AUTH_MESSAGE = "請輸入主機管理者提供的密碼。帳號可以隨意填寫，只用來在紀錄中辨識是誰登入。"
_CMD_TIMEOUT_SEC = 5


# ---------------------------------------------------------------- 位址


def detect_addresses() -> list[tuple[str, str]]:
    """偵測這台電腦上可以綁定的 IPv4 位址，回傳 [(位址, "lan"/"vpn")]。"""
    found: list[str] = []
    # 查的是本機自己的主機名稱，不經過網路；getaddrinfo 本身沒有 timeout 參數
    try:
        found += [ai[4][0] for ai in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    except OSError as exc:
        log.debug("getaddrinfo 失敗：%s", exc)
    # 對外路由使用的位址（UDP connect 不會送出任何封包）
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(_CMD_TIMEOUT_SEC)
            sock.connect(("192.0.2.1", 9))
            found.append(sock.getsockname()[0])
    except OSError as exc:
        log.debug("偵測對外位址失敗：%s", exc)
    found += _interface_addresses()
    return filter_bindable(found)


def _interface_addresses() -> list[str]:
    """問作業系統的網路介面清單：主機名稱和預設路由都看不到 VPN（例如 Tailscale）的位址。

    Linux 用 `ip -4 -o addr show`（主機名稱常只對應到 127.0.1.1），macOS 用 `ifconfig`。
    """
    if sys.platform.startswith("linux"):
        tool, args = shutil.which("ip"), ["-4", "-o", "addr", "show"]
    elif sys.platform == "darwin":
        tool, args = shutil.which("ifconfig"), []
    else:
        return []
    if not tool:
        return []
    try:
        proc = subprocess.run(
            [tool, *args], capture_output=True, text=True, timeout=_CMD_TIMEOUT_SEC, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.debug("列出網路介面失敗：%s", exc)
        return []
    # ip 的格式是「inet 1.2.3.4/24」，ifconfig 是「inet 1.2.3.4 netmask …」；inet6 不會被比對到
    return re.findall(r"\binet (\d+\.\d+\.\d+\.\d+)\b", proc.stdout)


def server_url(address: str, port: int, https: bool) -> str:
    return f"{'https' if https else 'http'}://{address}:{port}"


# ---------------------------------------------------------------- 設定


def set_password(password: str) -> None:
    """驗證並雜湊密碼後存檔（只存雜湊）。"""
    state = load_state(STATE_PATH)
    save_state(replace(state, password_hash=hash_password(password)), STATE_PATH)
    log.info("伺服器密碼已更新")


def set_address(address: str) -> str:
    """驗證位址後存檔，回傳位址類型。只給本機用的 127.0.0.1 不需要伺服器模式，所以拒絕。"""
    kind = classify_bind_address(address)
    if kind == "loopback":
        raise ProcessingError(
            "127.0.0.1 只有本機連得到。只在這台電腦使用時，請直接用主選單的「啟動旋律生成器」。"
        )
    state = load_state(STATE_PATH)
    save_state(replace(state, bind_address=address.strip()), STATE_PATH)
    return kind


def build_launch_kwargs(cfg: ServerConfig, state: ServerState) -> dict:
    """組出 Gradio launch() 的參數；設定不完整時丟 ProcessingError（訊息說明該怎麼做）。"""
    if not state.password_hash:
        raise ProcessingError("還沒設定登入密碼。請先在伺服器模式選單選「設定／變更密碼」。")
    if not state.bind_address or classify_bind_address(state.bind_address) == "loopback":
        raise ProcessingError("還沒選擇綁定位址。請先在伺服器模式選單選「選擇綁定位址」。")
    kwargs: dict = {
        "server_name": state.bind_address,
        "server_port": cfg.port,
        "share": False,  # 不使用 Gradio 的公開分享連結
        "auth": make_auth(state.password_hash),
        "auth_message": AUTH_MESSAGE,
        "max_file_size": cfg.max_upload_mb * 1024 * 1024,
        # 讓登入函式知道來源 IP，才能依來源分開鎖定
        "app_kwargs": {"middleware": [Middleware(ClientAddressMiddleware)]},
        # 用不到的 Gradio 功能（監控頁面）關掉，減少不需登入就能碰到的路由
        "enable_monitoring": False,
        # 未預期的例外只顯示一般訊息；專案自己的中文錯誤（gr.Error）不受影響
        "show_error": False,
    }
    if cfg.https:
        from melody_gen.server_tls import ensure_certificate

        cert, key = ensure_certificate(state.bind_address, TLS_DIR)
        kwargs["ssl_certfile"] = str(cert)
        kwargs["ssl_keyfile"] = str(key)
        # 自簽憑證：只關閉 Gradio 啟動時「連回自己」那一次檢查的憑證驗證
        kwargs["ssl_verify"] = False
    return kwargs


def describe(cfg: ServerConfig, state: ServerState) -> tuple[list[str], bool]:
    """回傳（狀態說明的每一行, 是否可以啟動）。不會包含密碼或雜湊。"""
    has_pw = bool(state.password_hash)
    has_addr = bool(state.bind_address)
    lines = [f"登入密碼  ：{'已設定' if has_pw else '尚未設定'}"]
    if has_addr:
        kind = KIND_LABELS[classify_bind_address(state.bind_address)]
        lines.append(f"綁定位址  ：{state.bind_address}（{kind}）")
    else:
        lines.append("綁定位址  ：尚未設定")
    lines.append(f"連線埠    ：{cfg.port}")
    lines.append(f"HTTPS     ：{'開啟（自簽憑證）' if cfg.https else '關閉'}")
    if has_addr:
        lines.append(f"Client 網址：{server_url(state.bind_address, cfg.port, cfg.https)}")
        cert = TLS_DIR / "server-cert.pem"
        if cfg.https and cert.is_file():
            from melody_gen.server_tls import fingerprint_sha256

            try:
                lines.append(f"憑證指紋  ：{fingerprint_sha256(cert)}")
            except (OSError, ValueError) as exc:
                log.warning("讀取憑證失敗：%s", exc)
        if not cfg.https and classify_bind_address(state.bind_address) == "lan":
            lines.append("⚠️ HTTPS 已關閉：同一個區域網路的人可以側錄到登入密碼。")
    return lines, has_pw and has_addr


def run_server() -> None:
    """檢查設定後啟動伺服器（阻塞直到 Ctrl+C）。設定不完整時丟 UserFacingError。"""
    cfg = load_config().server
    state = load_state(STATE_PATH)
    build_launch_kwargs(cfg, state)  # 先檢查設定，錯誤訊息比啟動失敗好懂
    if state.bind_address not in {addr for addr, _ in detect_addresses()}:
        raise ProcessingError(
            f"這台電腦目前沒有 {state.bind_address} 這個位址（可能換了網路，或 VPN 沒有連線）。"
            "請重新「選擇綁定位址」。"
        )
    lines, _ = describe(cfg, load_state(STATE_PATH))
    print("\n".join(lines))
    print()
    print("其他裝置請用瀏覽器開啟上面的 Client 網址。")
    if cfg.https:
        print("第一次連線時瀏覽器會警告憑證不受信任（因為是自簽憑證）：")
        print("請確認憑證指紋和上面相同，再選擇繼續前往。")
    if sys.platform == "win32":
        print(
            "如果連不上：Windows 防火牆第一次會詢問是否允許 Python 連線，請選擇允許「私人網路」。"
        )
    print("要結束伺服器請按 Ctrl+C。")
    print(flush=True)

    from melody_gen import app

    app.main(["--server"])


# ---------------------------------------------------------------- CLI（給 server.sh 用）


def _cmd_status() -> int:
    lines, ready = describe(load_config().server, load_state(STATE_PATH))
    print("\n".join(lines))
    return 0 if ready else 1


def _cmd_addresses() -> int:
    addresses = detect_addresses()
    for addr, kind in addresses:
        print(f"{addr}\t{KIND_LABELS[kind]}")
    return 0 if addresses else 1


def _cmd_set_address(address: str) -> int:
    kind = set_address(address)
    print(f"✅ 綁定位址已設定為 {address.strip()}（{KIND_LABELS[kind]}）")
    return 0


def _cmd_set_password() -> int:
    password = sys.stdin.readline().rstrip("\r\n")
    set_password(password)
    print("✅ 密碼已設定（只儲存雜湊，不儲存密碼本身）")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="旋律生成器：伺服器模式")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("addresses")
    sub.add_parser("set-password")
    sub.add_parser("run")
    sub.add_parser("set-address").add_argument("address")
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            return _cmd_status()
        if args.command == "addresses":
            return _cmd_addresses()
        if args.command == "set-address":
            return _cmd_set_address(args.address)
        if args.command == "set-password":
            return _cmd_set_password()
        run_server()
        return 0
    except KeyboardInterrupt:
        print("\n伺服器已停止。")
        return 0
    except UserFacingError as exc:
        print(f"❌ {exc}")
        return 1
    except OSError as exc:
        log.exception("伺服器模式發生錯誤")
        print(f"❌ 讀寫設定或啟動失敗：{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
