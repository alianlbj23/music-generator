"""伺服器模式的資安邏輯：綁定位址檢查、密碼雜湊、登入鎖定、設定檔讀寫。

這裡只有純邏輯和一個小設定檔（data/server.json，不進 git），不依賴 Gradio，方便測試。
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path

from argon2 import PasswordHasher, extract_parameters
from argon2.exceptions import Argon2Error, InvalidHashError

from melody_gen.errors import InvalidInputError

log = logging.getLogger(__name__)

MIN_PASSWORD_LEN = 10
MAX_PASSWORD_LEN = 256

# 允許綁定的位址範圍：只有區域網路和 VPN，公開 IP 一律拒絕
_LAN_NETWORKS = tuple(
    ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
# 100.64.0.0/10（CGNAT）：Tailscale 等 VPN 使用的位址；不是公開可路由的位址
_VPN_NETWORK = ipaddress.ip_network("100.64.0.0/10")

_hasher = PasswordHasher()  # argon2id，使用函式庫的預設（RFC 9106 低記憶體設定）


# ---------------------------------------------------------------- 綁定位址


def classify_bind_address(address: object) -> str:
    """回傳 "lan"、"vpn" 或 "loopback"；其他（公開 IP、0.0.0.0、網域名稱…）丟 InvalidInputError。"""
    if not isinstance(address, str):
        raise InvalidInputError("綁定位址必須是文字，例如 192.168.1.20")
    text = address.strip()
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        raise InvalidInputError(
            f"「{text[:40]}」不是有效的 IP 位址，請輸入像 192.168.1.20 這樣的位址"
        ) from None
    if ip.version != 4:
        raise InvalidInputError("目前只支援 IPv4 位址，例如 192.168.1.20")
    if ip.is_loopback:
        return "loopback"
    if any(ip in net for net in _LAN_NETWORKS):
        return "lan"
    if ip in _VPN_NETWORK:
        return "vpn"
    raise InvalidInputError(
        f"{ip} 不是區域網路或 VPN 的位址。為了安全，伺服器模式只能綁定 "
        "192.168.x.x、10.x.x.x、172.16～31.x.x 或 Tailscale 的 100.64～127.x.x"
    )


def filter_bindable(addresses: Iterable[str]) -> list[tuple[str, str]]:
    """從偵測到的位址中挑出可以綁定的（區網在前、VPN 在後），去除重複與 loopback。"""
    seen: dict[str, str] = {}
    for addr in addresses:
        try:
            kind = classify_bind_address(addr)
        except InvalidInputError:
            continue
        if kind != "loopback":
            seen.setdefault(addr.strip(), kind)
    order = {"lan": 0, "vpn": 1}
    return sorted(seen.items(), key=lambda item: (order[item[1]], ipaddress.ip_address(item[0])))


# ---------------------------------------------------------------- 密碼


def validate_password(password: object) -> None:
    if not isinstance(password, str):
        raise InvalidInputError("密碼必須是文字")
    if len(password) < MIN_PASSWORD_LEN:
        raise InvalidInputError(f"密碼太短，至少要 {MIN_PASSWORD_LEN} 個字元")
    if len(password) > MAX_PASSWORD_LEN:
        raise InvalidInputError(f"密碼太長，最多 {MAX_PASSWORD_LEN} 個字元")
    if not password.strip():
        raise InvalidInputError("密碼不能全部是空白")


def hash_password(password: str) -> str:
    """用 argon2id 雜湊密碼（每次的 salt 不同）。"""
    validate_password(password)
    return _hasher.hash(password)


def verify_password(password_hash: object, password: object) -> bool:
    """密碼正確回傳 True；雜湊損壞或輸入不合法一律回傳 False，不丟例外。"""
    if not isinstance(password_hash, str) or not isinstance(password, str):
        return False
    if not password or len(password) > MAX_PASSWORD_LEN:
        return False
    try:
        return _hasher.verify(password_hash, password)
    except (Argon2Error, InvalidHashError):
        return False


# ---------------------------------------------------------------- 設定檔


@dataclass(frozen=True)
class ServerState:
    """伺服器模式的本機設定：密碼雜湊與綁定位址（存在不進 git 的 data/server.json）。"""

    password_hash: str = ""
    bind_address: str = ""


def load_state(path: Path) -> ServerState:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ServerState()
    broken = InvalidInputError(
        f"{path.name} 內容損壞，請刪除 {path} 後重新設定密碼和位址（伺服器模式選單）"
    )
    try:
        data = json.loads(raw)
    except ValueError:
        raise broken from None
    if not isinstance(data, dict):
        raise broken
    password_hash = data.get("password_hash", "")
    bind_address = data.get("bind_address", "")
    if not isinstance(password_hash, str) or not isinstance(bind_address, str):
        raise broken
    if password_hash:
        # 前綴正確但內容被截斷或改壞的雜湊，會讓所有登入都失敗卻沒有任何提示，所以啟動前就擋下
        try:
            extract_parameters(password_hash)
        except (InvalidHashError, ValueError, TypeError):
            raise broken from None
    bind_address = bind_address.strip()
    if bind_address:
        try:
            classify_bind_address(bind_address)
        except InvalidInputError:
            raise broken from None
    return ServerState(password_hash=password_hash, bind_address=bind_address)


def restrict_to_owner(path: Path) -> bool:
    """把檔案或資料夾的權限限制為只有目前使用者可存取；成功回傳 True，失敗只記 log。

    POSIX 用 chmod（檔案 600、資料夾 700）。Windows 的 chmod 不會改 ACL，所以改用內建的
    icacls 取消繼承，只保留目前使用者（和系統帳號）的權限。
    """
    try:
        if os.name == "posix":
            os.chmod(path, 0o700 if path.is_dir() else 0o600)
            return True
        icacls = shutil.which("icacls")
        user = os.environ.get("USERNAME", "")
        if not icacls or not user:
            log.warning("無法限制 %s 的權限：找不到 icacls 或使用者名稱", path)
            return False
        domain = os.environ.get("USERDOMAIN", "")
        account = f"{domain}\\{user}" if domain else user
        inherit = "(OI)(CI)" if path.is_dir() else ""
        proc = subprocess.run(
            [
                icacls, str(path), "/inheritance:r",
                "/grant:r", f"{account}:{inherit}F",
                "/grant:r", f"*S-1-5-18:{inherit}F",  # SYSTEM
            ],
            capture_output=True, text=True, timeout=15, check=False,
        )  # fmt: skip
        if proc.returncode != 0:
            log.warning("限制 %s 的權限失敗（icacls 結束碼 %s）", path, proc.returncode)
            return False
        return True
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("限制 %s 的權限失敗：%s", path, exc)
        return False


def ensure_private_dir(path: Path) -> None:
    """建立只有目前使用者可存取的資料夾（已存在就不動，避免每次啟動都重設權限）。"""
    if path.is_dir():
        return
    path.mkdir(parents=True)
    restrict_to_owner(path)


def save_state(state: ServerState, path: Path) -> None:
    """原子寫入（先寫暫存檔再取代），並把檔案權限限制為只有目前使用者可讀寫。"""
    ensure_private_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=".server-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(asdict(state), fh, indent=2)
        restrict_to_owner(Path(tmp_name))
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)  # 暫存檔裡有密碼雜湊，失敗時不能留下
        raise


# ---------------------------------------------------------------- 登入鎖定


class LoginThrottle:
    """連續登入失敗達到上限就鎖定，之後每錯一次鎖定時間加倍（有上限）；登入成功會歸零。

    鎖定解除後連續失敗次數不會歸零：再錯一次就會立刻重新鎖定，而且時間更長。
    make_auth() 會替每個來源位址各建一個，所以亂猜密碼的裝置只會鎖住自己。
    """

    def __init__(
        self,
        max_failures: int = 5,
        base_lock_sec: float = 30.0,
        max_lock_sec: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_failures < 1 or base_lock_sec <= 0 or max_lock_sec < base_lock_sec:
            raise ValueError("LoginThrottle 的設定值不合理")
        self._max_failures = max_failures
        self._base = float(base_lock_sec)
        self._max = float(max_lock_sec)
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._locked_until = 0.0

    def locked_remaining(self) -> float:
        """還要鎖定幾秒；0 表示沒有鎖定。"""
        with self._lock:
            return max(0.0, self._locked_until - self._clock())

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            over = self._failures - self._max_failures
            if over >= 0:
                duration = min(self._max, self._base * (2 ** min(over, 30)))
                self._locked_until = self._clock() + duration

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._locked_until = 0.0


# ---------------------------------------------------------------- 來源位址

# 目前這個請求的來源 IP；由 ClientAddressMiddleware 設定，登入函式讀取
client_address: ContextVar[str] = ContextVar("melody_gen_client_address", default="")


class ClientAddressMiddleware:
    """純 ASGI middleware：把連線的來源 IP 放進 client_address，讓登入函式可以分開鎖定。

    只看實際的 TCP 來源位址，不看 X-Forwarded-For 之類的標頭（那是 client 可以偽造的）。
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        client = scope.get("client") if scope.get("type") in ("http", "websocket") else None
        token = client_address.set(str(client[0]) if client else "")
        try:
            await self.app(scope, receive, send)
        finally:
            client_address.reset(token)


# ---------------------------------------------------------------- Gradio 用的登入函式


def _safe_name(username: object) -> str:
    """給 log 用：跳脫換行等控制字元並截短，避免偽造 log。"""
    return repr(str(username)[:32])


def make_auth(
    password_hash: str,
    new_throttle: Callable[[], LoginThrottle] = LoginThrottle,
    client: Callable[[], str] = client_address.get,
    max_clients: int = 1024,
) -> Callable[[str, str], bool]:
    """建立 Gradio 的登入函式。帳號可以隨意填（只用來在 log 辨識），只檢查共用密碼。

    每個來源位址有自己的 LoginThrottle；拿不到來源位址時全部算在同一個。
    最多追蹤 max_clients 個位址，超過時丟掉最久沒出現的。
    """
    throttles: OrderedDict[str, LoginThrottle] = OrderedDict()
    # 整個「檢查鎖定 → 比對密碼 → 記錄結果」用同一把鎖，同時送出的多個請求無法一起通過檢查
    guard = threading.Lock()

    def auth(username: str, password: str) -> bool:
        who = _safe_name(username)
        source = client() or "unknown"
        with guard:
            throttle = throttles.get(source)
            if throttle is None:
                throttle = throttles[source] = new_throttle()
                while len(throttles) > max_clients:
                    throttles.popitem(last=False)
            throttles.move_to_end(source)
            remaining = throttle.locked_remaining()
            if remaining > 0:
                log.warning("登入被拒：%s 鎖定中（還有 %.0f 秒），帳號 %s", source, remaining, who)
                return False
            if verify_password(password_hash, password):
                throttles.pop(source, None)
                log.info("登入成功：來源 %s，帳號 %s", source, who)
                return True
            throttle.record_failure()
            locked = throttle.locked_remaining()
        if locked > 0:
            log.warning(
                "登入失敗：來源 %s，帳號 %s；連續失敗過多，鎖定 %.0f 秒", source, who, locked
            )
        else:
            log.warning("登入失敗：來源 %s，帳號 %s", source, who)
        return False

    auth.throttles = throttles  # 給測試檢查用
    return auth
