import importlib.util
import subprocess
from pathlib import Path

from melody_gen import updater

ROOT = Path(__file__).resolve().parents[1]


def _load_menu():
    spec = importlib.util.spec_from_file_location("menu", ROOT / "scripts" / "menu.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_banner_shows_new_version(monkeypatch, capsys):
    menu = _load_menu()
    monkeypatch.setattr(menu.updater, "check_for_update", lambda repo, cur: "v9.9.9")
    menu._banner()
    assert "有新版本 v9.9.9" in capsys.readouterr().out


def test_banner_quiet_when_no_update(monkeypatch, capsys):
    menu = _load_menu()
    monkeypatch.setattr(menu.updater, "check_for_update", lambda repo, cur: None)
    menu._banner()
    assert "新版本" not in capsys.readouterr().out


def test_menu_has_required_choices():
    menu = _load_menu()
    labels = list(menu.CHOICES)
    assert [label.split(".")[0] for label in labels] == ["1", "2", "3", "4", "5", "6", "0"]


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=30)


def _repo_with_commit(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "x.txt").write_text("clean")
    _git(tmp_path, "add", "x.txt")
    _git(tmp_path, "commit", "-q", "--no-verify", "-m", "init")


def test_update_refuses_with_uncommitted_changes(tmp_path):
    _repo_with_commit(tmp_path)
    (tmp_path / "x.txt").write_text("dirty")
    ok, msg = updater.update_project(tmp_path)
    assert not ok
    assert "尚未 commit" in msg


def test_update_ignores_untracked_files(tmp_path):
    # 使用者自己的 config.local.toml、暫存檔等未追蹤檔案不應該擋住更新
    _repo_with_commit(tmp_path)
    (tmp_path / "config.local.toml").write_text("[similarity]\nwarn_threshold = 0.6\n")
    ok, msg = updater.update_project(tmp_path)
    assert "尚未 commit" not in msg  # 會在 git pull 失敗（沒有遠端），但不是因為未追蹤檔案


def test_update_reports_not_a_git_repo(tmp_path):
    ok, msg = updater.update_project(tmp_path)
    assert not ok
    assert "git" in msg
