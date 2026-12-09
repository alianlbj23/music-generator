"""種子範圍選擇：預設起點、範圍修正、說明文字，以及切出選定範圍的試聽檔。"""

from __future__ import annotations

import logging
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path

from melody_gen.errors import ProcessingError
from melody_gen.ffmpeg import ensure_ffmpeg
from melody_gen.midi_utils import Note

log = logging.getLogger("melody_gen.seed_range")

STEP_SEC = 0.5  # 滑桿的最小單位
MIN_LENGTH_SEC = 1.0
CUT_TIMEOUT_SEC = 60


def first_note_start(notes: Sequence[Note]) -> float:
    """第一個音的時間（往前取到 0.5 秒）：前奏沒有旋律的歌，預設起點直接跳到這裡。"""
    if not notes:
        return 0.0
    first = min(n.start for n in notes)
    return max(0.0, math.floor(first / STEP_SEC) * STEP_SEC)


def _number(value, default: float) -> float:
    """外部輸入（滑桿、數字框）轉成有限的非負數；不合法時用預設值。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number) or number < 0:
        return default
    return number


def clamp_range(start, length, duration: float, max_seed: float) -> tuple[float, float]:
    """把（起點, 長度）修正到歌曲範圍內：不超過歌曲結尾，長度不超過種子上限。"""
    start = _number(start, 0.0)
    length = _number(length, min(10.0, max_seed))
    length = max(MIN_LENGTH_SEC, min(length, max_seed))
    start = min(start, max(0.0, duration - MIN_LENGTH_SEC))
    if start + length > duration:
        length = max(MIN_LENGTH_SEC, duration - start)
    return float(start), float(length)


def range_summary(notes: Sequence[Note], start: float, length: float) -> str:
    """選定範圍的說明：時間、長度、裡面有幾個音；沒有音符時提醒。"""
    end = start + length
    count = sum(1 for n in notes if n.start < end and n.end > start)
    where = f"選定範圍：**{start:g}～{end:g} 秒**（長度 {length:g} 秒）"
    if count == 0:
        return f"⚠️ {where}，這段沒有音符，請移到圖上有橘色音符的地方。"
    return f"{where}，裡面有 {count} 個音。"


def cut_audio(src: str | Path, start: float, length: float, dst: str | Path) -> Path:
    """用 ffmpeg 從 src 切出 [start, start+length) 存成 WAV。失敗時丟出 ProcessingError。"""
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise ProcessingError("找不到試聽用的音檔，請重新上傳這首歌。")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ensure_ffmpeg()),
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{length:.3f}",
        "-i",
        str(src),
        "-vn",
        str(dst),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=CUT_TIMEOUT_SEC, check=False)
    except subprocess.TimeoutExpired as exc:
        dst.unlink(missing_ok=True)
        raise ProcessingError("切出試聽片段花太久，已取消。請再試一次。") from exc
    except OSError as exc:
        raise ProcessingError("無法執行 ffmpeg，切不出試聽片段。") from exc
    if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        dst.unlink(missing_ok=True)
        log.error(
            "ffmpeg 切出試聽片段失敗 rc=%s：%s",
            proc.returncode,
            proc.stderr.decode("utf-8", "replace")[-500:],
        )
        raise ProcessingError("切出試聽片段失敗，這個音檔可能已損壞。")
    return dst
