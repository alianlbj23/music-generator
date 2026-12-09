"""確保 PATH 上有 ffmpeg（audio-separator 需要）。

系統沒有 ffmpeg 時，把 imageio-ffmpeg 套件內附的靜態執行檔複製成 tools/ffmpeg/ffmpeg(.exe)，
並加到這個行程的 PATH 最前面。不需要使用者手動安裝。
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import sys
from pathlib import Path

from melody_gen.config import TOOLS_DIR
from melody_gen.errors import ProcessingError

log = logging.getLogger(__name__)

FFMPEG_DIR = TOOLS_DIR / "ffmpeg"


def ensure_ffmpeg() -> Path:
    """回傳可用的 ffmpeg 路徑；必要時從 imageio-ffmpeg 準備一份並加入 PATH。"""
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    exe = FFMPEG_DIR / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    if not exe.is_file():
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise ProcessingError(
                "找不到 ffmpeg，請重新執行啟動檔（Windows：start.bat；Mac：start.command）安裝相依套件"
            ) from exc
        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
        FFMPEG_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, exe)
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        log.info("已準備 ffmpeg：%s", exe)
    os.environ["PATH"] = str(FFMPEG_DIR) + os.pathsep + os.environ.get("PATH", "")
    return exe
