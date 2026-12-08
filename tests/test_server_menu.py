import importlib.util
from pathlib import Path

import pytest

from melody_gen import server_mode
from melody_gen import server_security as sec

ROOT = Path(__file__).resolve().parents[1]
GOOD_PASSWORD = "correct horse 電池"


class _Answer:
    def __init__(self, value):
        self.value = value

    def ask(self):
        return self.value


@pytest.fixture
def menu(tmp_path, monkeypatch):
    monkeypatch.setattr(server_mode, "STATE_PATH", tmp_path / "data" / "server.json")
    monkeypatch.setattr(server_mode, "TLS_DIR", tmp_path / "data" / "tls")
    spec = importlib.util.spec_from_file_location("server_menu", ROOT / "scripts" / "server.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _answers(monkeypatch, menu, kind, values):
    it = iter(values)
    monkeypatch.setattr(menu.questionary, kind, lambda *a, **k: _Answer(next(it)))


def test_set_password_stores_hash(menu, monkeypatch, capsys):
    _answers(monkeypatch, menu, "password", [GOOD_PASSWORD, GOOD_PASSWORD])
    menu._set_password()
    state = sec.load_state(server_mode.STATE_PATH)
    assert sec.verify_password(state.password_hash, GOOD_PASSWORD)
    assert GOOD_PASSWORD not in capsys.readouterr().out


def test_set_password_mismatch_changes_nothing(menu, monkeypatch, capsys):
    _answers(monkeypatch, menu, "password", [GOOD_PASSWORD, GOOD_PASSWORD + "x"])
    menu._set_password()
    assert sec.load_state(server_mode.STATE_PATH).password_hash == ""
    assert "不一樣" in capsys.readouterr().out


def test_set_password_cancelled(menu, monkeypatch):
    _answers(monkeypatch, menu, "password", [None])
    menu._set_password()
    assert sec.load_state(server_mode.STATE_PATH).password_hash == ""


def test_choose_detected_address(menu, monkeypatch):
    monkeypatch.setattr(
        server_mode, "detect_addresses", lambda: [("192.168.1.20", "lan"), ("100.70.1.2", "vpn")]
    )
    monkeypatch.setattr(
        menu.questionary, "select", lambda msg, choices: _Answer(choices[1])
    )  # 第二個：VPN 位址
    menu._choose_address()
    assert sec.load_state(server_mode.STATE_PATH).bind_address == "100.70.1.2"


def test_manual_public_address_is_rejected(menu, monkeypatch):
    monkeypatch.setattr(server_mode, "detect_addresses", lambda: [])
    monkeypatch.setattr(menu.questionary, "select", lambda msg, choices: _Answer(menu.MANUAL))
    _answers(monkeypatch, menu, "text", ["8.8.8.8"])
    with pytest.raises(sec.InvalidInputError):
        menu._choose_address()
    assert sec.load_state(server_mode.STATE_PATH).bind_address == ""


def test_main_shows_errors_in_chinese_and_keeps_running(menu, monkeypatch, capsys):
    picks = iter(["啟動伺服器", "離開"])
    monkeypatch.setattr(menu.questionary, "select", lambda msg, choices: _Answer(next(picks)))
    assert menu.main() == 0
    out = capsys.readouterr().out
    assert "❌" in out and "密碼" in out  # 還沒設定密碼就啟動 → 中文說明，不是 traceback


def test_server_sh_uses_lf_and_passes_password_via_stdin():
    raw = (ROOT / "server.sh").read_bytes()
    text = raw.decode("utf-8")
    assert b"\r\n" not in raw  # bash 遇到 CRLF 會壞掉；.gitattributes 強制 LF
    assert text.startswith("#!/usr/bin/env bash")
    assert '| "${PY[@]}" -m melody_gen.server_mode set-password' in text
    assert 'set-password "$' not in text  # 密碼不能當成命令列參數
