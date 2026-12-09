"""歌曲音檔 → 單旋律 MIDI：人聲分離（RoFormer）→ 轉譜（YourMT3+）→ 單旋律整理。

YourMT3 是 GPL-3.0，所以主程式「不 import」它：它裝在 external/yourmt3/ 自己的 uv 環境，
這裡只用 subprocess 呼叫 external/yourmt3/yourmt3_runner.py。

中間檔放在 outputs/cache/<檔案雜湊>/，同一首歌（內容相同）不會重複處理。
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from melody_gen.config import CACHE_DIR, EXTERNAL_DIR
from melody_gen.device import best_device
from melody_gen.errors import InvalidInputError, ProcessingError
from melody_gen.melody_cleanup import clean_melody
from melody_gen.midi_utils import read_notes, to_monophonic, write_notes
from melody_gen.separate import separate_vocals

log = logging.getLogger(__name__)

# 人聲分離或轉譜的做法改版時調高，讓舊快取整個失效（要重跑模型，很慢）
PIPELINE_VERSION = "1"
# 只有最後的旋律整理改版時調高：舊快取的人聲和原始轉譜會留用，只重做整理
MELODY_VERSION = 2
YOURMT3_HOME = EXTERNAL_DIR / "yourmt3"
TRANSCRIBE_TIMEOUT_SEC = 30 * 60
AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}

Progress = Callable[[float, str], None]


# yourmt3_runner.py 的結束代碼
_RUNNER_EXIT_MESSAGES = {
    2: "轉譜工具讀不到這個音檔，檔案可能損壞或格式不支援",
    3: "轉譜工具安裝不完整（可能缺少模型權重）。請在選單選「5. 安裝／修復轉譜工具」重新安裝。",
    4: "轉譜失敗，可能是顯示卡記憶體不足或音檔太長。詳細記錄在 outputs/logs/app.log",
}


class TranscriberMissing(ProcessingError):
    """轉譜工具（YourMT3+）沒有安裝。"""


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:20]


def cache_dir_for(audio: Path) -> Path:
    return CACHE_DIR / f"{file_hash(audio)}-v{PIPELINE_VERSION}"


def yourmt3_python() -> Path:
    venv = YOURMT3_HOME / ".venv"
    return venv / "Scripts" / "python.exe" if sys.platform == "win32" else venv / "bin" / "python"


def yourmt3_runner() -> Path:
    return YOURMT3_HOME / "yourmt3_runner.py"


def is_transcriber_installed() -> bool:
    return yourmt3_python().is_file() and yourmt3_runner().is_file()


def run_yourmt3(audio: Path, out_midi: Path) -> Path:
    """以 subprocess 呼叫 YourMT3+ 轉譜（不 import GPL 程式碼）。"""
    if not is_transcriber_installed():
        raise TranscriberMissing(
            "轉譜工具 YourMT3+ 還沒安裝。請在選單選「5. 安裝／修復轉譜工具」。"
        )
    out_midi.parent.mkdir(parents=True, exist_ok=True)
    device = best_device()
    proc = _run_runner(audio, out_midi, device)
    if proc.returncode != 0 and device == "mps":
        # Apple GPU（MPS）還有不支援的運算；失敗時改用 CPU 再試一次（比較慢但能完成）
        log.warning("YourMT3 在 Apple GPU 上失敗，改用 CPU 重試：%s", proc.stderr.strip()[-300:])
        proc = _run_runner(audio, out_midi, "cpu")
    if proc.returncode != 0 or not out_midi.is_file():
        tail = "\n".join(proc.stderr.strip().splitlines()[-20:])
        log.error("YourMT3 失敗 rc=%s\n%s", proc.returncode, tail)
        raise ProcessingError(
            _RUNNER_EXIT_MESSAGES.get(proc.returncode, f"轉譜失敗（代碼 {proc.returncode}）")
        )
    return out_midi


def _run_runner(audio: Path, out_midi: Path, device: str) -> subprocess.CompletedProcess:
    cmd = [
        # -I：隔離模式（不吃外部 PYTHONPATH）；它會忽略 PYTHONIOENCODING，所以另外用 -X utf8
        str(yourmt3_python()), "-I", "-X", "utf8", str(yourmt3_runner()),
        "--input", str(audio), "--output", str(out_midi), "--device", device,
    ]  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    env["PYTHONIOENCODING"] = "utf-8"
    if device == "mps":
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        return subprocess.run(
            cmd,
            cwd=YOURMT3_HOME,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TRANSCRIBE_TIMEOUT_SEC,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProcessingError("轉譜逾時（超過 30 分鐘），歌曲可能太長") from exc


def audio_to_melody_midi(audio_path: str | Path, progress: Progress | None = None) -> Path:
    """mp3/wav 等音檔 → 單旋律 MIDI 路徑（有快取）。"""
    audio = Path(audio_path)
    if not audio.is_file():
        raise FileNotFoundError(f"找不到音檔：{audio.name}")
    if audio.suffix.lower() not in AUDIO_SUFFIXES:
        raise InvalidInputError(
            f"不支援的音檔格式：{audio.suffix}（支援 mp3、wav、flac、m4a、ogg）"
        )

    def report(frac: float, msg: str) -> None:
        if progress:
            progress(frac, msg)

    work = cache_dir_for(audio)
    melody = work / f"melody-v{MELODY_VERSION}.mid"
    if melody.is_file():
        report(1.0, "使用快取的轉譜結果")
        return melody

    work.mkdir(parents=True, exist_ok=True)
    vocals = work / "vocals.wav"
    if not vocals.is_file():
        report(0.05, "分離人聲中…")
        # 先寫到暫存資料夾，成功才搬成 vocals.wav；中途中斷的半成品不會被當成快取
        partial = work / "_separating"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        produced = separate_vocals(audio, partial)
        produced.replace(vocals)
        shutil.rmtree(partial, ignore_errors=True)
    raw = work / "transcribed.mid"
    if not raw.is_file():
        report(0.45, "轉譜中（YourMT3+）…")
        tmp_raw = work / "_transcribing.mid"
        tmp_raw.unlink(missing_ok=True)
        run_yourmt3(vocals, tmp_raw)
        tmp_raw.replace(raw)
    report(0.95, "整理旋律（接回斷掉的音、去掉雜音）…")
    notes = clean_melody(to_monophonic(read_notes(raw)))
    if not notes:
        raise ProcessingError("轉譜結果沒有任何音符，這首歌可能沒有明顯的人聲旋律")
    write_notes(notes, melody)
    report(1.0, "轉譜完成")
    return melody
