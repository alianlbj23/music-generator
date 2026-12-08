import json
import logging

import pytest

from melody_gen import server_security as sec
from melody_gen.errors import InvalidInputError

GOOD_PASSWORD = "correct horse 電池"


# ---------------------------------------------------------------- 綁定位址


@pytest.mark.parametrize(
    ("addr", "kind"),
    [
        ("192.168.1.20", "lan"),
        ("10.0.0.5", "lan"),
        ("172.16.0.1", "lan"),
        ("172.31.255.254", "lan"),
        ("100.64.0.1", "vpn"),
        ("100.101.102.103", "vpn"),
        ("127.0.0.1", "loopback"),
        (" 192.168.1.20 ", "lan"),
    ],
)
def test_classify_bind_address_accepts_private_and_vpn(addr, kind):
    assert sec.classify_bind_address(addr) == kind


@pytest.mark.parametrize(
    "addr",
    [
        "8.8.8.8",  # 公開 IP
        "0.0.0.0",  # 所有介面（可能包含對外的網卡）
        "172.32.0.1",  # 超出 172.16/12
        "100.128.0.1",  # 超出 100.64/10
        "169.254.10.10",  # link-local
        "224.0.0.1",  # multicast
        "255.255.255.255",
        "fd7a:115c:a1e0::1",  # IPv6 目前不支援
        "example.com",
        "192.168.1",
        "",
        "192.168.1.20; rm -rf /",
    ],
)
def test_classify_bind_address_rejects_everything_else(addr):
    with pytest.raises(InvalidInputError):
        sec.classify_bind_address(addr)


def test_classify_bind_address_rejects_non_string():
    with pytest.raises(InvalidInputError):
        sec.classify_bind_address(None)


def test_filter_bindable_keeps_only_lan_and_vpn_sorted_unique():
    found = ["127.0.0.1", "8.8.8.8", "192.168.1.20", "100.70.1.2", "192.168.1.20", "bogus"]
    assert sec.filter_bindable(found) == [("192.168.1.20", "lan"), ("100.70.1.2", "vpn")]


# ---------------------------------------------------------------- 密碼


@pytest.mark.parametrize("pw", ["", "short", "a" * 9, "a" * 257, "          ", None, 12345678901])
def test_validate_password_rejects_weak_or_invalid(pw):
    with pytest.raises(InvalidInputError):
        sec.validate_password(pw)


def test_validate_password_accepts_reasonable_password():
    sec.validate_password(GOOD_PASSWORD)
    sec.validate_password("a1" * 5)  # 剛好 10 個字元


def test_hash_is_argon2id_and_does_not_contain_password():
    hashed = sec.hash_password(GOOD_PASSWORD)
    assert hashed.startswith("$argon2id$")
    assert GOOD_PASSWORD not in hashed


def test_same_password_hashes_differently_each_time():
    assert sec.hash_password(GOOD_PASSWORD) != sec.hash_password(GOOD_PASSWORD)


def test_verify_password():
    hashed = sec.hash_password(GOOD_PASSWORD)
    assert sec.verify_password(hashed, GOOD_PASSWORD) is True
    assert sec.verify_password(hashed, GOOD_PASSWORD + "x") is False
    assert sec.verify_password(hashed, "") is False


@pytest.mark.parametrize("bad_hash", ["", "not-a-hash", "$argon2id$broken", None])
def test_verify_password_with_corrupt_hash_is_false_not_crash(bad_hash):
    assert sec.verify_password(bad_hash, GOOD_PASSWORD) is False


def test_hash_password_refuses_weak_password():
    with pytest.raises(InvalidInputError):
        sec.hash_password("short")


# ---------------------------------------------------------------- 設定檔（data/server.json）


def test_state_roundtrip(tmp_path):
    path = tmp_path / "data" / "server.json"
    assert sec.load_state(path) == sec.ServerState()
    state = sec.ServerState(password_hash=sec.hash_password(GOOD_PASSWORD), bind_address="10.0.0.5")
    sec.save_state(state, path)
    assert sec.load_state(path) == state
    assert GOOD_PASSWORD not in path.read_text(encoding="utf-8")


def test_state_file_is_private_on_posix(tmp_path):
    import os
    import stat

    path = tmp_path / "server.json"
    sec.save_state(sec.ServerState(bind_address="10.0.0.5"), path)
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps({"password_hash": 123}),
        json.dumps({"bind_address": "8.8.8.8"}),
        json.dumps({"password_hash": "plain-text-password"}),
    ],
)
def test_corrupt_state_file_raises_chinese_error(tmp_path, content):
    path = tmp_path / "server.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(InvalidInputError, match="server.json"):
        sec.load_state(path)


# ---------------------------------------------------------------- 登入鎖定


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _throttle(clock):
    return sec.LoginThrottle(max_failures=3, base_lock_sec=30, max_lock_sec=100, clock=clock)


def test_throttle_not_locked_before_limit():
    t = _throttle(FakeClock())
    t.record_failure()
    t.record_failure()
    assert t.locked_remaining() == 0


def test_throttle_locks_at_limit_and_unlocks_after_time():
    clock = FakeClock()
    t = _throttle(clock)
    for _ in range(3):
        t.record_failure()
    assert t.locked_remaining() == pytest.approx(30)
    clock.now += 29
    assert t.locked_remaining() == pytest.approx(1)
    clock.now += 1.5
    assert t.locked_remaining() == 0


def test_throttle_lock_doubles_up_to_maximum():
    clock = FakeClock()
    t = _throttle(clock)
    for _ in range(3):
        t.record_failure()
    locks = []
    for _ in range(4):
        clock.now += t.locked_remaining() + 1
        t.record_failure()  # 鎖定解除後又錯一次
        locks.append(round(t.locked_remaining()))
    assert locks == [60, 100, 100, 100]


def test_throttle_success_resets():
    clock = FakeClock()
    t = _throttle(clock)
    t.record_failure()
    t.record_failure()
    t.record_success()
    t.record_failure()
    t.record_failure()
    assert t.locked_remaining() == 0


@pytest.mark.parametrize("kwargs", [{"max_failures": 0}, {"base_lock_sec": 0}, {"max_lock_sec": 1}])
def test_throttle_rejects_bad_settings(kwargs):
    settings = {"max_failures": 3, "base_lock_sec": 30, "max_lock_sec": 100, **kwargs}
    with pytest.raises(ValueError):
        sec.LoginThrottle(**settings)


# ---------------------------------------------------------------- Gradio 用的登入函式


@pytest.fixture(scope="module")
def good_hash():
    return sec.hash_password(GOOD_PASSWORD)


def test_auth_accepts_correct_password_any_username(good_hash):
    auth = sec.make_auth(good_hash, lambda: _throttle(FakeClock()))
    assert auth("alice", GOOD_PASSWORD) is True
    assert auth("", GOOD_PASSWORD) is True


def test_auth_rejects_wrong_or_malformed_input(good_hash):
    auth = sec.make_auth(good_hash, lambda: _throttle(FakeClock()))
    assert auth("alice", "wrong password") is False
    assert auth("alice", "") is False
    assert auth("alice", None) is False
    assert auth("alice", "x" * 100_000) is False


def test_auth_locks_out_even_the_correct_password_then_recovers(good_hash):
    clock = FakeClock()
    auth = sec.make_auth(good_hash, lambda: _throttle(clock))
    for _ in range(3):
        assert auth("mallory", "guess guess guess") is False
    assert auth("alice", GOOD_PASSWORD) is False  # 鎖定中
    clock.now += 31
    assert auth("alice", GOOD_PASSWORD) is True


def test_auth_log_never_contains_password_and_escapes_username(good_hash, caplog):
    auth = sec.make_auth(good_hash, lambda: _throttle(FakeClock()))
    with caplog.at_level(logging.INFO, logger="melody_gen.server_security"):
        auth("evil\nINFO fake log line", "my-secret-guess")
        auth("alice", GOOD_PASSWORD)
    text = caplog.text
    assert "my-secret-guess" not in text
    assert GOOD_PASSWORD not in text
    assert "evil\nINFO" not in text  # 換行被跳脫，無法偽造 log
    assert "登入失敗" in text and "登入成功" in text


def test_throttle_relocks_on_first_failure_after_lock_expires():
    clock = FakeClock()
    t = _throttle(clock)
    for _ in range(3):
        t.record_failure()
    clock.now += 31
    assert t.locked_remaining() == 0
    t.record_failure()
    assert t.locked_remaining() == pytest.approx(60)


# ---------------------------------------------------------------- 依來源位址分開鎖定


def test_lockout_is_per_client_address(good_hash):
    clock = FakeClock()
    who = {"addr": "192.168.1.66"}
    auth = sec.make_auth(good_hash, lambda: _throttle(clock), client=lambda: who["addr"])
    for _ in range(3):
        assert auth("mallory", "guess guess guess") is False
    assert auth("mallory", GOOD_PASSWORD) is False  # 亂猜的那台被鎖
    who["addr"] = "192.168.1.20"
    assert auth("alice", GOOD_PASSWORD) is True  # 其他裝置不受影響
    who["addr"] = "192.168.1.66"
    assert auth("mallory", GOOD_PASSWORD) is False  # 別人登入成功不會幫它解鎖


def test_unknown_client_address_shares_one_bucket(good_hash):
    clock = FakeClock()
    auth = sec.make_auth(good_hash, lambda: _throttle(clock), client=lambda: "")
    for _ in range(3):
        auth("x", "guess guess guess")
    assert auth("x", GOOD_PASSWORD) is False


def test_tracked_addresses_are_bounded(good_hash):
    clock = FakeClock()
    who = {"addr": ""}
    auth = sec.make_auth(
        good_hash, lambda: _throttle(clock), client=lambda: who["addr"], max_clients=4
    )
    for i in range(50):
        who["addr"] = f"10.0.0.{i}"
        auth("x", "guess guess guess")
    assert len(auth.throttles) <= 4


def test_log_includes_client_address(good_hash, caplog):
    auth = sec.make_auth(good_hash, lambda: _throttle(FakeClock()), client=lambda: "10.0.0.9")
    with caplog.at_level(logging.INFO, logger="melody_gen.server_security"):
        auth("alice", "wrong wrong wrong")
    assert "10.0.0.9" in caplog.text


def test_concurrent_wrong_guesses_cannot_exceed_limit(good_hash):
    import threading

    clock = FakeClock()
    verified = []
    real_verify = sec.verify_password

    def counting_verify(h, pw):
        verified.append(pw)
        return real_verify(h, pw)

    auth = sec.make_auth(good_hash, lambda: _throttle(clock), client=lambda: "10.0.0.9")
    import unittest.mock

    with unittest.mock.patch.object(sec, "verify_password", counting_verify):
        threads = [
            threading.Thread(target=auth, args=("m", f"guess-number-{i:03d}")) for i in range(12)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=60)
    assert len(verified) == 3  # 上限是 3 次，其餘在鎖定檢查就被拒，不會真的去比對密碼


def test_client_address_middleware_sets_and_resets_context():
    import asyncio

    seen = []

    async def inner(scope, receive, send):
        seen.append(sec.client_address.get())

    mw = sec.ClientAddressMiddleware(inner)
    asyncio.run(mw({"type": "http", "client": ("192.168.1.77", 5555)}, None, None))
    asyncio.run(mw({"type": "http", "client": None}, None, None))
    asyncio.run(mw({"type": "lifespan"}, None, None))
    assert seen == ["192.168.1.77", "", ""]
    assert sec.client_address.get() == ""


# ---------------------------------------------------------------- 設定檔的額外檢查


def test_state_with_truncated_hash_is_rejected(tmp_path):
    path = tmp_path / "server.json"
    good = sec.hash_password(GOOD_PASSWORD)
    path.write_text(json.dumps({"password_hash": good[:40]}), encoding="utf-8")
    with pytest.raises(InvalidInputError, match="server.json"):
        sec.load_state(path)


def test_state_bind_address_is_normalised(tmp_path):
    path = tmp_path / "server.json"
    path.write_text(json.dumps({"bind_address": " 192.168.1.5 "}), encoding="utf-8")
    assert sec.load_state(path).bind_address == "192.168.1.5"


def test_save_state_leaves_no_temp_file_when_writing_fails(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk exploded")

    monkeypatch.setattr(sec.json, "dump", boom)
    with pytest.raises(RuntimeError):
        sec.save_state(sec.ServerState(bind_address="10.0.0.5"), tmp_path / "server.json")
    assert list(tmp_path.iterdir()) == []


def test_restrict_to_owner_on_windows_calls_icacls(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))

        class R:
            returncode = 0
            stdout = stderr = ""

        return R()

    monkeypatch.setattr(sec.os, "name", "nt")
    monkeypatch.setattr(sec.shutil, "which", lambda name: r"C:\Windows\System32\icacls.exe")
    monkeypatch.setattr(sec.subprocess, "run", fake_run)
    monkeypatch.setenv("USERNAME", "alice")
    monkeypatch.setenv("USERDOMAIN", "PC")
    target = tmp_path / "secret.json"
    target.write_text("x", encoding="utf-8")
    assert sec.restrict_to_owner(target) is True
    cmd, kwargs = calls[0]
    assert cmd[1] == str(target) and "/inheritance:r" in cmd
    assert any(arg.startswith("PC\\alice:") or arg.startswith("PC\alice:") for arg in cmd)
    assert kwargs.get("timeout") and kwargs.get("shell") is not True


def test_restrict_to_owner_reports_failure_without_raising(tmp_path, monkeypatch):
    monkeypatch.setattr(sec.os, "name", "nt")
    monkeypatch.setattr(sec.shutil, "which", lambda name: None)
    assert sec.restrict_to_owner(tmp_path) is False
