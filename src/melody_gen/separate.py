"""人聲分離：用 audio-separator（MIT，nomadkaraoke/python-audio-separator）跑 RoFormer 人聲模型。

模型：Mel-Band RoFormer 人聲模型（Kimberley Jensen，`vocals_mel_band_roformer.ckpt`），
HuggingFace 模型卡 KimberleyJSN/melbandroformer 標示 MIT。第一次使用時由 audio-separator
自動下載到 models/audio-separator/。
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from melody_gen.config import MODELS_DIR
from melody_gen.errors import ProcessingError
from melody_gen.ffmpeg import ensure_ffmpeg

log = logging.getLogger(__name__)

VOCAL_MODEL = "vocals_mel_band_roformer.ckpt"
SEPARATOR_MODEL_DIR = MODELS_DIR / "audio-separator"

_lock = threading.Lock()
_separator = None


def _get_separator(out_dir: Path):
    global _separator
    from audio_separator.separator import Separator

    if _separator is None:
        ensure_ffmpeg()
        SEPARATOR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(SEPARATOR_MODEL_DIR),
            output_dir=str(out_dir),
            output_format="WAV",
            output_single_stem="Vocals",
        )
        sep.load_model(model_filename=VOCAL_MODEL)
        _separator = sep
    _separator.output_dir = str(out_dir)
    if getattr(_separator, "model_instance", None) is not None:
        _separator.model_instance.output_dir = str(out_dir)
    return _separator


def separate_vocals(audio_path: str | Path, out_dir: str | Path) -> Path:
    """把歌曲的人聲分離出來，回傳 vocals.wav 路徑。"""
    audio_path, out_dir = Path(audio_path), Path(out_dir)
    if not audio_path.is_file():
        raise FileNotFoundError(f"找不到音檔：{audio_path.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with _lock:
        sep = _get_separator(out_dir)
        outputs = sep.separate(str(audio_path), {"Vocals": "vocals"})
    for name in outputs:
        p = Path(name)
        if not p.is_absolute():
            p = out_dir / p
        if p.is_file() and "vocals" in p.name.lower():
            return p
    log.error("audio-separator 輸出沒有人聲檔：%s", outputs)
    raise ProcessingError("人聲分離失敗：沒有產生人聲音檔")
