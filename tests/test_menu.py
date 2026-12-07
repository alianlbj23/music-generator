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
    assert [label.split(".")[0] for label in labels] == ["1", "2", "3", "4", "5", "0"]


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=30)


def test_update_refuses_with_uncommitted_changes(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "x.txt").write_text("dirty")
    ok, msg = updater.update_project(tmp_path)
    assert not ok
    assert "尚未 commit" in msg


def test_update_reports_not_a_git_repo(tmp_path):
    ok, msg = updater.update_project(tmp_path)
    assert not ok
    assert "git" in msg
