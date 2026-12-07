"""scripts/hooks/ 的檢查邏輯（hook 只用標準函式庫，所以用路徑載入）。"""

import importlib.util
from pathlib import Path

import pytest

HOOKS = Path(__file__).resolve().parents[1] / "scripts" / "hooks"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HOOKS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


forbidden = _load("check_forbidden_files")
commit_msg = _load("check_commit_msg")


@pytest.mark.parametrize(
    "path",
    [
        "song.mp3", "a/b/c.WAV", "x.flac", "x.m4a", "x.ogg", "x.mid", "x.MIDI",
        "w.pt", "w.pth", "w.bin", "w.safetensors", "w.ckpt", "w.onnx", "font.sf2",
        ".env", "config/.env", ".env.local", "models/readme.txt", "external/yourmt3/app.py",
        "data/x.txt", "outputs/a.json", "soundfonts/LICENSE.txt",
    ],
)  # fmt: skip
def test_forbidden_paths(path):
    assert forbidden.is_forbidden(path)


@pytest.mark.parametrize(
    "path",
    [
        "src/melody_gen/app.py",
        "README.md",
        "config.toml",
        "tests/test_x.py",
        ".env.example",
        "docs/midi.md",
        "scripts/setup_audio.py",
    ],
)
def test_allowed_paths(path):
    assert not forbidden.is_forbidden(path)


def test_forbidden_main_reports_and_fails(capsys):
    assert forbidden.main(["ok.py", "bad.mp3"]) == 1
    assert "bad.mp3" in capsys.readouterr().out


def test_forbidden_main_passes():
    assert forbidden.main(["ok.py"]) == 0


@pytest.mark.parametrize(
    "msg",
    [
        "feat: 加入相似度計算",
        "fix(ui): 修正進度條",
        "chore!: 移除舊設定",
        "feat(core)!: 新的 API\n\n詳細說明",
        "docs: 更新 README",
        "Merge branch 'main' into feat/x",
        'Revert "feat: something"',
        "fixup! feat: x",
        "chore(main): release 0.2.0",
    ],
)
def test_valid_commit_messages(msg):
    assert commit_msg.validate(msg) is None


@pytest.mark.parametrize(
    "msg",
    [
        "加入功能",
        "feat 少了冒號",
        "feature: 不是允許的類型",
        "feat:沒有空格",
        "feat: ",
        "",
        "Feat: 大寫",
    ],
)
def test_invalid_commit_messages_explain_in_chinese(msg):
    err = commit_msg.validate(msg)
    assert err is not None
    assert "feat:" in err and "正確" in err


def test_commit_msg_ignores_comment_lines():
    assert commit_msg.validate("# 註解\nfeat: ok\n# more") is None


def test_commit_msg_main_reads_file(tmp_path):
    f = tmp_path / "COMMIT_EDITMSG"
    f.write_text("bad message", encoding="utf-8")
    assert commit_msg.main([str(f)]) == 1
    f.write_text("fix: good", encoding="utf-8")
    assert commit_msg.main([str(f)]) == 0


def test_hooks_do_not_crash_on_non_utf8_console(monkeypatch, tmp_path):
    # Windows 中文版的管線預設編碼是 cp950，印不出 ❌ 這類字元
    import io
    import sys

    for mod, args in [(forbidden, ["bad.mp3"]), (commit_msg, None)]:
        stream = io.TextIOWrapper(io.BytesIO(), encoding="cp950")
        monkeypatch.setattr(sys, "stdout", stream)
        if args is None:
            f = tmp_path / "msg"
            f.write_text("壞訊息", encoding="utf-8")
            args = [str(f)]
        assert mod.main(args) == 1
