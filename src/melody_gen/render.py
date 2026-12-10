"""MIDI → WAV（FluidSynth + General MIDI SoundFont）。

FluidSynth 以命令列方式呼叫（subprocess），不需要 Python 綁定：
- Windows：scripts/setup_audio.py 會把官方 release 解壓縮到 tools/fluidsynth/
- Linux：使用系統的 fluidsynth，或 setup_audio.py 解出來的 tools/fluidsynth/
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from melody_gen.config import SOUNDFONTS_DIR, TOOLS_DIR
from melody_gen.errors import InvalidInputError, ProcessingError
from melody_gen.midi_utils import read_notes, write_notes

log = logging.getLogger(__name__)

DEFAULT_SOUNDFONT = "GeneralUser-GS.sf2"
SAMPLE_RATE = 44100
RENDER_TIMEOUT_SEC = 120


# PATH 找不到時再看這些資料夾：macOS 的 Homebrew（Apple 晶片／Intel）。
# 從 Finder 雙擊啟動時，PATH 可能沒有包含 Homebrew。
EXTRA_BIN_DIRS = [Path("/opt/homebrew/bin"), Path("/usr/local/bin")]


class AudioToolMissing(ProcessingError):
    """FluidSynth 或 SoundFont 沒裝好。"""


def find_fluidsynth() -> Path:
    """找 fluidsynth 執行檔：先找 tools/fluidsynth/，再找 PATH。"""
    exe = "fluidsynth.exe" if sys.platform == "win32" else "fluidsynth"
    local = TOOLS_DIR / "fluidsynth"
    if local.is_dir():
        # 只接受 bin/ 底下的檔案（Linux 解壓後 etc/default/fluidsynth 是同名設定檔）
        for cand in sorted(local.rglob(exe)):
            if cand.is_file() and cand.parent.name == "bin":
                return cand
    found = shutil.which("fluidsynth")
    if found:
        return Path(found)
    for d in EXTRA_BIN_DIRS:
        cand = d / exe
        if cand.is_file():
            return cand
    raise AudioToolMissing(
        "找不到 FluidSynth。請在選單選「安裝／修復音訊工具」，或執行 scripts/setup_audio.py"
    )


def find_soundfont() -> Path:
    """找 soundfonts/ 裡的 SoundFont：預設 GeneralUser GS，否則取第一個 .sf2。"""
    default = SOUNDFONTS_DIR / DEFAULT_SOUNDFONT
    if default.is_file():
        return default
    others = sorted(SOUNDFONTS_DIR.glob("*.sf2")) if SOUNDFONTS_DIR.is_dir() else []
    if others:
        return others[0]
    raise AudioToolMissing("找不到 SoundFont 音色庫。請在選單選「安裝／修復音訊工具」下載音色庫")


def _fluidsynth_env(fluidsynth: Path) -> dict[str, str]:
    env = dict(os.environ)
    local = TOOLS_DIR / "fluidsynth"
    # 解壓縮到 tools/ 的 Linux fluidsynth 需要指定它自帶的 .so 目錄
    if sys.platform != "win32" and local in fluidsynth.parents:
        libdirs = sorted({str(p.parent) for p in local.rglob("*.so*")})
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libdirs + [env.get("LD_LIBRARY_PATH", "")])
    return env


def render_wav(
    midi_path: str | Path,
    wav_path: str | Path,
    program: int = 0,
    soundfont: Path | None = None,
    gain: float = 0.8,
) -> Path:
    """把 MIDI 轉成 WAV。program 是 General MIDI 音色編號（0 = 鋼琴）。"""
    midi_path, wav_path = Path(midi_path), Path(wav_path)
    if not midi_path.is_file():
        raise FileNotFoundError(f"找不到 MIDI 檔：{midi_path}")
    if not 0 <= program <= 127:
        raise InvalidInputError("音色編號必須介於 0～127")
    fluidsynth = find_fluidsynth()
    sf2 = soundfont or find_soundfont()
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    # 統一改成指定音色：重寫一份只含單一音色的 MIDI 再渲染
    notes = read_notes(midi_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_midi = Path(tmp) / "render.mid"
        write_notes(notes, tmp_midi, program=program)
        _run_fluidsynth(fluidsynth, sf2, tmp_midi, wav_path, gain)
    return wav_path


def render_arrangement(
    midi_path: str | Path, wav_path: str | Path, soundfont: Path | None = None, gain: float = 0.6
) -> Path:
    """照 MIDI 裡原本的音色渲染（旋律＋伴奏的試聽版用）。"""
    midi_path, wav_path = Path(midi_path), Path(wav_path)
    if not midi_path.is_file():
        raise FileNotFoundError(f"找不到 MIDI 檔：{midi_path}")
    fluidsynth = find_fluidsynth()
    sf2 = soundfont or find_soundfont()
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    _run_fluidsynth(fluidsynth, sf2, midi_path, wav_path, gain)
    return wav_path


def _run_fluidsynth(fluidsynth: Path, sf2: Path, midi: Path, wav_path: Path, gain: float) -> None:
    cmd = [
        str(fluidsynth), "-ni", "-q",
        "-g", str(gain),
        "-r", str(SAMPLE_RATE),
        "-T", "wav",
        "-F", str(wav_path),
        str(sf2), str(midi),
    ]  # fmt: skip
    log.debug("render: %s", cmd)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=RENDER_TIMEOUT_SEC,
            env=_fluidsynth_env(fluidsynth),
        )
    except subprocess.TimeoutExpired as exc:
        raise ProcessingError("FluidSynth 轉檔逾時") from exc
    if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
        log.error("fluidsynth 失敗 rc=%s stderr=%s", proc.returncode, proc.stderr[-2000:])
        raise ProcessingError(f"FluidSynth 轉檔失敗（代碼 {proc.returncode}）")
