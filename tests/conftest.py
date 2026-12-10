import pytest


@pytest.fixture(autouse=True)
def _isolate_sessions_dir(tmp_path, monkeypatch):
    """測試產生的 session 檔案放到暫存資料夾，不要寫進專案的 outputs/sessions。"""
    from melody_gen import app

    monkeypatch.setattr(app, "SESSIONS_DIR", tmp_path / "sessions")
