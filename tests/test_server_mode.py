import io

import pytest

from melody_gen import server_mode
from melody_gen import server_security as sec
from melody_gen.config import ServerConfig
from melody_gen.errors import ProcessingError

GOOD_PASSWORD = "correct horse 電池"


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(server_mode, "STATE_PATH", tmp_path / "data" / "server.json")
    monkeypatch.setattr(server_mode, "TLS_DIR", tmp_path / "data" / "tls")
    return tmp_path


@pytest.fixture(scope="module")
def good_hash():
    return sec.hash_password(GOOD_PASSWORD)


def test_server_url():
    assert server_mode.server_url("192.168.1.20", 7860, https=True) == "https://192.168.1.20:7860"
    assert server_mode.server_url("100.70.1.2", 8000, https=False) == "http://100.70.1.2:8000"


def test_launch_refuses_without_password(paths):
    state = sec.ServerState(bind_address="192.168.1.20")
    with pytest.raises(ProcessingError, match="密碼"):
        server_mode.build_launch_kwargs(ServerConfig(), state)


def test_launch_refuses_without_address(paths, good_hash):
    state = sec.ServerState(password_hash=good_hash)
    with pytest.raises(ProcessingError, match="位址"):
        server_mode.build_launch_kwargs(ServerConfig(), state)


def test_launch_refuses_loopback_only_address(paths, good_hash):
    state = sec.ServerState(password_hash=good_hash, bind_address="127.0.0.1")
    with pytest.raises(ProcessingError, match="位址"):
        server_mode.build_launch_kwargs(ServerConfig(), state)


def test_launch_kwargs_with_https(paths, good_hash):
    state = sec.ServerState(password_hash=good_hash, bind_address="192.168.1.20")
    kw = server_mode.build_launch_kwargs(ServerConfig(port=7999, max_upload_mb=50), state)
    assert kw["server_name"] == "192.168.1.20"
    assert kw["server_port"] == 7999
    assert kw["share"] is False
    assert kw["max_file_size"] == 50 * 1024 * 1024
    assert kw["auth"]("anyone", GOOD_PASSWORD) is True
    assert kw["auth"]("anyone", "wrong password!") is False
    assert kw["ssl_certfile"].endswith(".pem") and kw["ssl_keyfile"].endswith(".pem")
    assert (paths / "data" / "tls").is_dir()


def test_launch_kwargs_without_https(paths, good_hash):
    state = sec.ServerState(password_hash=good_hash, bind_address="100.70.1.2")
    kw = server_mode.build_launch_kwargs(ServerConfig(https=False), state)
    assert "ssl_certfile" not in kw and "ssl_keyfile" not in kw
    assert not (paths / "data" / "tls").exists()


# ---------------------------------------------------------------- CLI（給 server.sh 用）


def test_cli_set_password_reads_stdin_and_stores_only_hash(paths, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(GOOD_PASSWORD + "\n"))
    assert server_mode.main(["set-password"]) == 0
    state = sec.load_state(server_mode.STATE_PATH)
    assert sec.verify_password(state.password_hash, GOOD_PASSWORD)
    assert GOOD_PASSWORD not in server_mode.STATE_PATH.read_text(encoding="utf-8")
    assert GOOD_PASSWORD not in capsys.readouterr().out


def test_cli_set_password_rejects_weak_password(paths, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("short\n"))
    assert server_mode.main(["set-password"]) == 1
    assert "❌" in capsys.readouterr().out
    assert sec.load_state(server_mode.STATE_PATH).password_hash == ""


def test_cli_set_address_validates(paths, capsys):
    assert server_mode.main(["set-address", "8.8.8.8"]) == 1
    assert sec.load_state(server_mode.STATE_PATH).bind_address == ""
    assert server_mode.main(["set-address", "192.168.1.20"]) == 0
    assert sec.load_state(server_mode.STATE_PATH).bind_address == "192.168.1.20"


def test_cli_set_address_keeps_password(paths, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(GOOD_PASSWORD + "\n"))
    server_mode.main(["set-password"])
    server_mode.main(["set-address", "192.168.1.20"])
    state = sec.load_state(server_mode.STATE_PATH)
    assert sec.verify_password(state.password_hash, GOOD_PASSWORD)


def test_cli_status_never_prints_hash(paths, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(GOOD_PASSWORD + "\n"))
    server_mode.main(["set-password"])
    server_mode.main(["set-address", "192.168.1.20"])
    capsys.readouterr()
    assert server_mode.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "argon2" not in out
    assert "192.168.1.20" in out and "已設定" in out


def test_cli_status_returns_1_when_not_ready(paths, capsys):
    assert server_mode.main(["status"]) == 1
    assert "尚未設定" in capsys.readouterr().out


def test_cli_run_without_setup_explains_and_fails(paths, capsys):
    assert server_mode.main(["run"]) == 1
    assert "密碼" in capsys.readouterr().out


def test_launch_kwargs_harden_gradio(paths, good_hash):
    state = sec.ServerState(password_hash=good_hash, bind_address="192.168.1.20")
    kw = server_mode.build_launch_kwargs(ServerConfig(https=False), state)
    assert kw["enable_monitoring"] is False
    assert kw["show_error"] is False
    middleware = kw["app_kwargs"]["middleware"]
    assert any(m.cls is sec.ClientAddressMiddleware for m in middleware)


def test_app_main_passes_server_settings_to_launch(paths, good_hash, monkeypatch):
    from melody_gen import app

    sec.save_state(
        sec.ServerState(password_hash=good_hash, bind_address="192.168.1.20"),
        server_mode.STATE_PATH,
    )
    captured = {}

    class FakeDemo:
        def queue(self, **kwargs):
            return self

        def launch(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(app, "build_ui", lambda: FakeDemo())
    monkeypatch.setattr(app, "_setup_logging", lambda: None)
    app.main(["--server"])
    assert captured["server_name"] == "192.168.1.20"
    assert captured["auth"]("x", GOOD_PASSWORD) is True
    assert captured["allowed_paths"] == [str(app.SESSIONS_DIR)]
    assert "ssl_certfile" in captured and captured["share"] is False
    assert captured["show_error"] is False


def test_app_main_local_mode_stays_on_loopback(monkeypatch):
    from melody_gen import app

    captured = {}

    class FakeDemo:
        def queue(self, **kwargs):
            return self

        def launch(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(app, "build_ui", lambda: FakeDemo())
    monkeypatch.setattr(app, "_setup_logging", lambda: None)
    app.main(["--port", "7999"])
    assert captured["server_name"] == "127.0.0.1" and captured["server_port"] == 7999
    assert "auth" not in captured
    assert captured["allowed_paths"] == [str(app.SESSIONS_DIR)]


def test_app_main_rejects_port_flag_in_server_mode(paths, monkeypatch):
    from melody_gen import app

    monkeypatch.setattr(app, "_setup_logging", lambda: None)
    with pytest.raises(SystemExit):
        app.main(["--server", "--port", "7999"])


def test_session_dir_names_are_unguessable(tmp_path, monkeypatch):
    from melody_gen import app

    monkeypatch.setattr(app, "SESSIONS_DIR", tmp_path)
    a, b = app._session_dir(), app._session_dir()
    assert a != b
    assert len(a.name.rsplit("-", 1)[-1]) >= 32  # 至少 128 bits 的隨機字串


def test_cli_run_handles_ctrl_c(paths, monkeypatch, capsys):
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(server_mode, "run_server", interrupted)
    assert server_mode.main(["run"]) == 0
    assert "已停止" in capsys.readouterr().out
