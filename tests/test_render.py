import sys
import wave
from pathlib import Path

import pytest

from melody_gen import render
from melody_gen.samples import write_sample


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "TOOLS_DIR", tmp_path / "tools")
    monkeypatch.setattr(render, "SOUNDFONTS_DIR", tmp_path / "soundfonts")
    monkeypatch.setattr(render.shutil, "which", lambda name: None)
    monkeypatch.setattr(render, "EXTRA_BIN_DIRS", [])  # 不要找到這台電腦真的裝在系統裡的版本
    return tmp_path


def test_find_fluidsynth_prefers_bin_executable_over_config_file(fake_tools):
    exe = "fluidsynth.exe" if sys.platform == "win32" else "fluidsynth"
    cfg = fake_tools / "tools" / "fluidsynth" / "etc" / "default" / exe
    real = fake_tools / "tools" / "fluidsynth" / "usr" / "bin" / exe
    for p in (cfg, real):
        p.parent.mkdir(parents=True)
        p.write_text("x")
    assert render.find_fluidsynth() == real


def test_find_fluidsynth_missing_explains_in_chinese(fake_tools):
    with pytest.raises(render.AudioToolMissing, match="安裝／修復音訊工具"):
        render.find_fluidsynth()


def test_find_soundfont_missing_explains(fake_tools):
    with pytest.raises(render.AudioToolMissing, match="音色庫"):
        render.find_soundfont()


def test_find_soundfont_falls_back_to_any_sf2(fake_tools):
    sf = fake_tools / "soundfonts" / "Other.sf2"
    sf.parent.mkdir()
    sf.write_bytes(b"x")
    assert render.find_soundfont() == sf


def test_render_missing_midi_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        render.render_wav(tmp_path / "nope.mid", tmp_path / "out.wav")


def _tools_installed() -> bool:
    try:
        render.find_fluidsynth()
        render.find_soundfont()
    except render.AudioToolMissing:
        return False
    return True


@pytest.mark.slow
@pytest.mark.skipif(not _tools_installed(), reason="FluidSynth 或音色庫未安裝")
def test_render_real_wav(tmp_path: Path):
    midi = write_sample("twinkle", tmp_path / "t.mid")
    wav = render.render_wav(midi, tmp_path / "t.wav")
    with wave.open(str(wav)) as w:
        seconds = w.getnframes() / w.getframerate()
        assert w.getframerate() == render.SAMPLE_RATE
    assert seconds > 20  # 小星星 48 拍 × 0.5 秒


def test_find_fluidsynth_checks_homebrew_dirs_when_not_on_path(tmp_path, monkeypatch):
    """從 Finder 雙擊啟動時，PATH 可能沒有 Homebrew 的資料夾。"""
    from melody_gen import render

    name = "fluidsynth.exe" if sys.platform == "win32" else "fluidsynth"
    exe = tmp_path / "homebrew" / "bin" / name
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setattr(render, "TOOLS_DIR", tmp_path / "no-tools")
    monkeypatch.setattr(render.shutil, "which", lambda name: None)
    monkeypatch.setattr(render, "EXTRA_BIN_DIRS", [tmp_path / "nowhere", exe.parent])
    assert render.find_fluidsynth() == exe
    monkeypatch.setattr(render, "EXTRA_BIN_DIRS", [tmp_path / "nowhere"])
    with pytest.raises(render.AudioToolMissing):
        render.find_fluidsynth()
