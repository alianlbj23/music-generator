"""讀取 config.toml 與專案路徑。"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from functools import lru_cache
from pathlib import Path

from melody_gen.errors import InvalidInputError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.toml"
# 使用者自己的設定（不進 git，選單更新時不會被覆蓋，也不會擋住更新）
LOCAL_CONFIG_PATH = PROJECT_ROOT / "config.local.toml"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = OUTPUTS_DIR / "cache"
SOUNDFONTS_DIR = PROJECT_ROOT / "soundfonts"
TOOLS_DIR = PROJECT_ROOT / "tools"
EXTERNAL_DIR = PROJECT_ROOT / "external"


@dataclass(frozen=True)
class SimilarityConfig:
    warn_threshold: float = 0.5
    window_sec: float = 8.0
    hop_sec: float = 4.0
    reference_hop_sec: float = 1.0
    time_grid_sec: float = 0.05
    min_notes: int = 6


@dataclass(frozen=True)
class GenerationConfig:
    length_sec: float = 20.0
    top_p: float = 0.90
    n_candidates: int = 3
    oversample: int = 3  # 每個候選實際生成幾段，再挑分數高的
    align_keys: bool = True  # 多首歌的種子先移到同一個調
    max_seed_sec: float = 30.0
    min_pitch: int = 48
    max_pitch: int = 84
    mode: str = "song"  # 預設的長度：song = 整首歌、clip = 片段
    song_drafts: int = 6  # 整首歌模式：每個段落生成幾版、挑一版
    song_target_sec: float = 200.0  # 整首歌模式：目標長度（實際長度依速度和曲式而定）


@dataclass(frozen=True)
class UpdateConfig:
    github_repo: str = ""


@dataclass(frozen=True)
class ServerConfig:
    """伺服器模式（讓區網／VPN 內的其他裝置用瀏覽器連線）。"""

    port: int = 7860
    https: bool = True
    max_upload_mb: int = 200


@dataclass(frozen=True)
class Config:
    similarity: SimilarityConfig
    generation: GenerationConfig
    update: UpdateConfig
    server: ServerConfig = ServerConfig()


def _build(cls, raw: object, section: str):
    """依 dataclass 欄位型別驗證並建立設定；型別錯誤時丟出 ValueError（中文說明）。"""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise InvalidInputError(f"config.toml 的 [{section}] 格式不正確")
    kwargs = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        value = raw[f.name]
        expected = type(f.default)
        if expected is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        # bool 是 int 的子類別：只有欄位本身是 bool 時才接受 true／false
        if not isinstance(value, expected) or (isinstance(value, bool) and expected is not bool):
            raise InvalidInputError(
                f"config.toml 的 [{section}] {f.name} 應該是 {expected.__name__}，現在是 {value!r}"
            )
        kwargs[f.name] = value
    return cls(**kwargs)


def parse_config(data: dict) -> Config:
    cfg = Config(
        similarity=_build(SimilarityConfig, data.get("similarity"), "similarity"),
        generation=_build(GenerationConfig, data.get("generation"), "generation"),
        update=_build(UpdateConfig, data.get("update"), "update"),
        server=_build(ServerConfig, data.get("server"), "server"),
    )
    s = cfg.similarity
    if not 0.0 < s.warn_threshold <= 1.0:
        raise InvalidInputError("config.toml 的 warn_threshold 必須介於 0 和 1 之間")
    if s.window_sec <= 0 or s.hop_sec <= 0 or s.reference_hop_sec <= 0 or s.time_grid_sec <= 0:
        raise InvalidInputError("config.toml 的視窗長度、步進與時間格都必須大於 0")
    if s.min_notes < 2:
        raise InvalidInputError("config.toml 的 min_notes 至少要 2")
    g = cfg.generation
    if not 5 <= g.length_sec <= 60:
        raise InvalidInputError("config.toml 的 length_sec 必須介於 5 到 60 秒")
    if not 0.8 <= g.top_p <= 1.0:
        raise InvalidInputError("config.toml 的 top_p 必須介於 0.8 到 1.0")
    if not 1 <= g.n_candidates <= 5:
        raise InvalidInputError("config.toml 的 n_candidates 必須介於 1 到 5")
    if not 1 <= g.oversample <= 5:
        raise InvalidInputError("config.toml 的 oversample 必須介於 1 到 5")
    if not 0 < g.max_seed_sec <= 60:
        raise InvalidInputError("config.toml 的 max_seed_sec 必須大於 0 且不超過 60 秒")
    if g.mode not in ("song", "clip"):
        raise InvalidInputError('config.toml 的 mode 必須是 "song" 或 "clip"')
    if not 1 <= g.song_drafts <= 8:
        raise InvalidInputError("config.toml 的 song_drafts 必須介於 1 到 8")
    if not 90 <= g.song_target_sec <= 300:
        raise InvalidInputError("config.toml 的 song_target_sec 必須介於 90 到 300 秒")
    if not 0 <= g.min_pitch < g.max_pitch <= 127:
        raise InvalidInputError("config.toml 的 min_pitch / max_pitch 必須在 0～127 且 min < max")
    srv = cfg.server
    if not 1024 <= srv.port <= 65535:
        raise InvalidInputError("config.toml 的 [server] port 必須介於 1024 到 65535")
    if not 1 <= srv.max_upload_mb <= 2048:
        raise InvalidInputError("config.toml 的 [server] max_upload_mb 必須介於 1 到 2048")
    return cfg


def _read_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        try:
            return tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise InvalidInputError(f"{path.name} 格式錯誤：{exc}") from exc


@lru_cache(maxsize=1)
def load_config(path: Path = CONFIG_PATH, local_path: Path = LOCAL_CONFIG_PATH) -> Config:
    """讀 config.toml，再用 config.local.toml 逐欄覆寫；檔案不存在時使用預設值。"""
    data = _read_toml(path)
    for section, values in _read_toml(local_path).items():
        if isinstance(values, dict) and isinstance(data.get(section), dict):
            data[section] = {**data[section], **values}
        else:
            data[section] = values
    return parse_config(data)
