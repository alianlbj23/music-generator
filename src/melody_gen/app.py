"""旋律生成器的 Gradio 介面。

啟動：uv run python -m melody_gen.app [--inbrowser]（只綁 127.0.0.1）
伺服器模式（區網／VPN、需登入）請從選單或 server.sh 啟動，見 melody_gen.server_mode。
"""

from __future__ import annotations

import argparse
import functools
import logging
import math
import random
import secrets
import time
from collections.abc import Sequence
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

import gradio as gr

from melody_gen.config import OUTPUTS_DIR, load_config
from melody_gen.errors import InvalidInputError, ProcessingError, UserFacingError
from melody_gen.midi_utils import read_notes, to_monophonic, write_notes
from melody_gen.similarity import SimilarityResult

log = logging.getLogger("melody_gen.app")

MAX_SONGS = 8
MAX_CANDIDATES = 5
CAND_WIDTH = 7  # 每個候選在介面上的元件數（群組、試聽、MIDI、WAV、伴奏 MIDI、卷軸、說明）
MODE_SONG = "整首歌（約 3 分鐘，試聽附簡單伴奏）"
MODE_CLIP = "片段（5～60 秒）"
MIDI_SUFFIXES = {".mid", ".midi"}
AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
LOG_PATH = OUTPUTS_DIR / "logs" / "app.log"
SESSIONS_DIR = OUTPUTS_DIR / "sessions"
# 每首歌一列的元件數：群組、標題、整首試聽、起點、長度、範圍說明、旋律圖、範圍試聽
ROW_WIDTH = 8
RANGE_FILE_KEEP_SEC = 120


@dataclass
class Song:
    name: str
    melody_midi: str  # 單旋律 MIDI
    preview: str | None  # 試聽音檔
    duration: float
    work_dir: str = ""  # 這首歌的暫存資料夾（範圍圖、範圍試聽檔）
    source: str = ""  # 使用者上傳的原始檔（整首歌模式用來抓拍點）


# ---------------------------------------------------------------- 可測試的小工具


def friendly_error(exc: BaseException) -> str:
    """把例外轉成給使用者看的繁體中文白話訊息（不含 traceback 或英文技術細節）。

    只有專案自己丟出的 UserFacingError 會原樣顯示；函式庫（torch、numpy、transformers…）
    的訊息是英文技術細節，一律換成中文說明，細節寫在 log。
    """
    if isinstance(exc, UserFacingError):
        return str(exc)
    if isinstance(exc, FileNotFoundError):
        return "找不到檔案，請重新上傳一次。"
    name = type(exc).__name__
    if "OutOfMemory" in name or "out of memory" in str(exc).lower():
        return "顯示卡記憶體不足。請縮短生成長度、減少候選數量，或關閉其他使用顯卡的程式後再試。"
    if isinstance(exc, ConnectionError | TimeoutError | OSError) or "HTTPError" in name:
        return (
            "下載模型或讀寫檔案失敗。第一次使用需要網路下載模型，請確認網路連線和硬碟空間後再試一次。"
            f"詳細記錄在 {LOG_PATH}"
        )
    return f"發生未預期的錯誤，詳細記錄在 {LOG_PATH}，可以把這個檔案提供給開發者。"


def similarity_markdown(results: Sequence[SimilarityResult], threshold: float) -> str:
    """相似度表格；超過門檻顯示 ⚠️。"""
    if not results:
        return "（沒有參考曲可比較）"
    lines = ["| 參考曲 | 相似度 | 最相似片段 |", "|---|---|---|"]
    for r in results:
        warn = " ⚠️" if r.score >= threshold else ""
        if r.generated_start_sec is None:
            where = "（音符太少，無法比較）"
        else:
            g, ref = r.generated_start_sec, r.reference_start_sec or 0.0
            where = f"生成 {g:.0f}–{g + r.window_sec:.0f} 秒 ↔ 原曲 {ref:.0f}–{ref + r.window_sec:.0f} 秒"
        lines.append(f"| {r.name} | {r.score:.2f}{warn} | {where} |")
    lines.append(
        f"\n相似度 0～1，越高越像；≥ {threshold:.2f} 顯示 ⚠️。"
        "這只是旋律相似度的參考數值，不代表任何法律判斷。"
    )
    return "\n".join(lines)


def classify_upload(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in MIDI_SUFFIXES:
        return "midi"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    raise InvalidInputError(
        f"不支援的檔案格式「{suffix}」：請上傳 mp3、wav、flac、m4a、ogg 或 MIDI"
    )


GENERATE_LABEL = "✨ 生成旋律"
GENERATING_PREFIX = "⏳"


def stage_label(index: int, total: int, name: str, msg: str) -> str:
    """進度條上的說明：第幾首、哪首歌、目前在哪個階段。"""
    return f"第 {index + 1}/{total} 首「{name}」：{msg}"


def upload_status_text(files, songs) -> str:
    """「② 選擇種子片段」上方的狀態列（處理結束後顯示）。"""
    if not files:
        return "尚未上傳歌曲。上傳後這裡會顯示處理進度。"
    if not songs:
        return "❌ 歌曲處理失敗，原因請看右上角的訊息。請修正後重新上傳。"
    return f"✅ 已處理完成 {len(songs)} 首。請在下面選好種子片段，再按「{GENERATE_LABEL}」。"


def lock_for_uploads(files):
    """開始處理上傳檔：顯示處理中，並鎖住生成按鈕。"""
    if not files:
        return upload_status_text(files, []), gr.update(interactive=True, value=GENERATE_LABEL)
    n = min(len(files), MAX_SONGS)
    return (
        f"⏳ 歌曲處理中（共 {n} 首），進度顯示在這裡。處理完成後才能按生成。",
        gr.update(interactive=False, value="⏳ 歌曲處理中，請稍候…"),
    )


def unlock_after_uploads(files, songs):
    return upload_status_text(files, songs), gr.update(interactive=True, value=GENERATE_LABEL)


def unlock_after_upload_failure(songs):
    """處理失敗：歌曲清單維持上一次成功的內容，要明講這次沒有成功。"""
    status = "❌ 這次上傳的歌曲處理失敗，原因請看右上角的訊息。請移除有問題的檔案後重新上傳。"
    if songs:
        status += f"下面仍是上一次處理好的 {len(songs)} 首。"
    return status, gr.update(interactive=True, value=GENERATE_LABEL)


def lock_for_generation():
    return (
        f"{GENERATING_PREFIX} 生成中，進度顯示在這裡。第一次使用要載入模型，會比較久。",
        gr.update(interactive=False, value="⏳ 生成中，請稍候…"),
    )


def unlock_after_generation(status: str | None):
    """生成結束（成功或失敗）後恢復按鈕；狀態列還停在「生成中」代表中途失敗。"""
    if not status or status.startswith(GENERATING_PREFIX):
        status = "❌ 生成沒有完成，原因請看右上角的訊息。"
    return status, gr.update(interactive=True, value=GENERATE_LABEL)


def tolerate_missing_ffprobe() -> None:
    """讓 Gradio 在「有 ffmpeg、沒有 ffprobe」時仍能顯示試聽音檔。

    人聲分離會把 tools/ffmpeg 加進 PATH（imageio-ffmpeg 只附 ffmpeg，沒有 ffprobe）。
    之後 Gradio 的 gr.Audio 一看到 ffmpeg 就會呼叫 ffprobe 檢查音檔格式，找不到時丟出
    FFExecutableNotFoundError，整個事件失敗、歌曲清單變成空的。Gradio 自己對其他 ffprobe
    錯誤的處理是「當成可以播放」，這裡把找不到執行檔的情況也比照辦理。
    本專案給 gr.Audio 的都是瀏覽器能直接播放的格式（mp3、wav、flac、m4a、ogg）。
    """
    from gradio import processing_utils
    from gradio._vendor.ffmpy.ffmpy import FFExecutableNotFoundError

    original = processing_utils.audio_is_playable
    if getattr(original, "_melody_gen_wrapped", False):
        return

    def audio_is_playable(audio_filepath: str) -> bool:
        try:
            return original(audio_filepath)
        except FFExecutableNotFoundError:
            log.warning("找不到 ffprobe，略過音檔格式檢查：%s", Path(audio_filepath).name)
            return True

    audio_is_playable._melody_gen_wrapped = True  # type: ignore[attr-defined]
    processing_utils.audio_is_playable = audio_is_playable


def _session_dir() -> Path:
    # 資料夾名稱帶 128 bits 的隨機字串：伺服器模式下其他登入者無法猜到別人的結果路徑
    d = SESSIONS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(16)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _try_render(midi: Path, wav: Path) -> str | None:
    from melody_gen.render import AudioToolMissing, render_wav

    try:
        return str(render_wav(midi, wav))
    except AudioToolMissing as exc:
        gr.Warning(str(exc))
    except (RuntimeError, OSError) as exc:
        log.exception("WAV 轉檔失敗")
        gr.Warning(f"WAV 轉檔失敗：{exc}")
    return None


# ---------------------------------------------------------------- 事件處理


def process_uploads(files, progress=gr.Progress()):
    """上傳後：MIDI 直接整理成單旋律；音檔做人聲分離＋轉譜（有快取）。"""
    if not files:
        return [], *_song_row_updates([])
    paths = [f if isinstance(f, str) else f.name for f in files]
    if len(paths) > MAX_SONGS:
        gr.Warning(f"最多一次處理 {MAX_SONGS} 首，只會使用前 {MAX_SONGS} 首。")
        paths = paths[:MAX_SONGS]
    work = _session_dir()
    songs: list[Song] = []
    try:
        for i, p in enumerate(paths):
            name = unique_name(Path(p).stem, {x.name for x in songs})
            base = i / len(paths)
            span = 1 / len(paths)
            progress(base, desc=stage_label(i, len(paths), name, "開始處理"))
            kind = classify_upload(p)
            if kind == "midi":
                notes = to_monophonic(read_notes(p))
                if not notes:
                    raise InvalidInputError(f"「{name}」裡找不到任何音符")
                # 檔名只用 ASCII，避免外部工具（FluidSynth）不支援中文路徑
                melody = write_notes(notes, work / f"{i}_melody.mid")
                preview = _try_render(melody, work / f"{i}_preview.wav")
            else:
                from melody_gen.transcribe import audio_to_melody_midi

                def sub(frac: float, msg: str, base=base, span=span, name=name, i=i) -> None:
                    progress(base + span * frac, desc=stage_label(i, len(paths), name, msg))

                melody = audio_to_melody_midi(p, progress=sub)
                notes = read_notes(melody)
                preview = p
            duration = max(n.end for n in notes)
            songs.append(Song(name, str(melody), preview, duration, str(work), source=p))
    except Exception as exc:  # noqa: BLE001 - 轉成中文訊息顯示給使用者
        log.exception("處理上傳檔案失敗")
        raise gr.Error(friendly_error(exc)) from exc
    progress(1.0, desc="完成")
    return songs, *_song_row_updates(songs)


def default_seed_length(n_songs: int, gen_length: float, max_seed: float) -> float:
    """預設種子長度：最多 15 秒（給模型多一點前文），且所有種子加上預設生成長度不超過模型上限。"""
    from melody_gen.generate import MAX_TOTAL_SEC, SEED_GAP_SEC

    budget = MAX_TOTAL_SEC - gen_length - SEED_GAP_SEC * n_songs
    per_song = math.floor(budget / max(n_songs, 1) * 2) / 2  # 取到 0.5 秒
    return max(1.0, min(15.0, max_seed, per_song))


def unique_name(name: str, taken: set[str]) -> str:
    """同名歌曲加上（2）、（3）…，避免相似度表格把兩首歌合併。"""
    if name not in taken:
        return name
    k = 2
    while f"{name}（{k}）" in taken:
        k += 1
    return f"{name}（{k}）"


def _drop_old_range_files(work: Path, index: int) -> None:
    """刪掉這首歌較舊的範圍圖與範圍試聽檔（保留最近的，瀏覽器可能還在讀）。"""
    cutoff = time.time() - RANGE_FILE_KEEP_SEC
    for pattern in (f"{index}_range_*.png", f"{index}_clip_*.wav"):
        for old in work.glob(pattern):
            try:
                if old.stat().st_mtime < cutoff:
                    old.unlink()
            except OSError as exc:
                log.warning("清不掉舊的範圍檔 %s：%s", old.name, exc)


def range_preview(song: Song, index: int, start, length):
    """修正範圍，並產生說明、標出範圍的旋律圖、只含選定範圍的試聽檔。

    回傳（起點, 長度, 說明, 旋律圖路徑, 試聽檔路徑或 None）。
    """
    from melody_gen.pianoroll import plot_pianoroll
    from melody_gen.seed_range import clamp_range, cut_audio, range_summary

    max_seed = load_config().generation.max_seed_sec
    start, length = clamp_range(start, length, song.duration, max_seed)
    notes = to_monophonic(read_notes(song.melody_midi))
    work = Path(song.work_dir) if song.work_dir else _session_dir()
    _drop_old_range_files(work, index)
    # 每次用新檔名：同一個路徑會被瀏覽器快取，畫面上會停在舊的圖和舊的聲音
    tag = secrets.token_hex(4)
    roll = plot_pianoroll(
        notes, work / f"{index}_range_{tag}.png", highlight=(start, start + length)
    )
    clip = None
    if song.preview:
        try:
            clip = str(cut_audio(song.preview, start, length, work / f"{index}_clip_{tag}.wav"))
        except ProcessingError as exc:
            gr.Warning(str(exc))
    return start, length, range_summary(notes, start, length), str(roll), clip


def update_range(index: int, songs, start, length):
    """拖動起點／長度滑桿後：更新說明、旋律圖上的範圍、範圍試聽。"""
    if not songs or index >= len(songs):
        return "", None, None
    try:
        _, _, info, roll, clip = range_preview(songs[index], index, start, length)
    except Exception as exc:  # noqa: BLE001 - 轉成中文訊息顯示給使用者
        log.exception("更新種子範圍失敗")
        raise gr.Error(friendly_error(exc)) from exc
    return info, roll, clip


def _song_row_updates(songs: list[Song]):
    from melody_gen.seed_range import MIN_LENGTH_SEC, STEP_SEC, first_note_start

    gen_cfg = load_config().generation
    default_len = default_seed_length(len(songs), gen_cfg.length_sec, gen_cfg.max_seed_sec)
    updates = []
    for i in range(MAX_SONGS):
        if i < len(songs):
            s = songs[i]
            # 預設從第一個音開始：很多歌的前奏沒有旋律，從 0 秒開始會選到一段空白
            first = first_note_start(to_monophonic(read_notes(s.melody_midi)))
            start, length, info, roll, clip = range_preview(s, i, first, default_len)
            max_start = max(0.0, math.floor((s.duration - MIN_LENGTH_SEC) / STEP_SEC) * STEP_SEC)
            updates += [
                gr.Group(visible=True),
                gr.Markdown(f"**🎵 {s.name}**　（旋律約 {s.duration:.0f} 秒）"),
                gr.Audio(value=s.preview),
                gr.Slider(value=start, maximum=max_start),
                gr.Slider(value=length),
                gr.Markdown(info),
                gr.Image(value=roll),
                gr.Audio(value=clip),
            ]
        else:
            updates += [
                gr.Group(visible=False),
                gr.Markdown(""),
                gr.Audio(value=None),
                gr.Slider(value=0),
                gr.Slider(value=min(10.0, gen_cfg.max_seed_sec)),
                gr.Markdown(""),
                gr.Image(value=None),
                gr.Audio(value=None),
            ]
    return updates


def generation_failed_status(message: str) -> str:
    """生成失敗時，按鈕下方狀態列顯示的文字（跟右上角跳出的訊息相同）。"""
    return f"❌ 生成沒有完成：{message}"


# progress 必須放在 *seed_ranges 前面（位置參數），Gradio 才會注入進度條並追蹤 AMT 的 tqdm
def run_generation(songs, mode, length_sec, top_p, n_candidates, rand_seed, progress=gr.Progress(track_tqdm=True), *seed_ranges):  # fmt: skip
    """生成並更新狀態列與候選結果。

    失敗時不丟 gr.Error：丟出例外的話輸出不會更新，狀態列就看不到原因。改成把原因
    寫進狀態列、候選結果維持原樣，另外在右上角跳出同樣的訊息。
    """
    try:
        if mode == MODE_SONG:
            return _run_song_generation(songs, top_p, n_candidates, rand_seed, progress, *seed_ranges)  # fmt: skip
        return _run_generation(songs, length_sec, top_p, n_candidates, rand_seed, progress, *seed_ranges)  # fmt: skip
    except gr.Error as exc:
        message = str(exc.message)
    except Exception as exc:  # noqa: BLE001 - 轉成中文訊息顯示給使用者
        log.exception("生成失敗")
        message = friendly_error(exc)
    gr.Warning(message)
    return [
        generation_failed_status(message),
        *(gr.skip() for _ in range(MAX_CANDIDATES * CAND_WIDTH)),
    ]


def _run_generation(songs, length_sec, top_p, n_candidates, rand_seed, progress, *seed_ranges):
    from melody_gen.generate import MAX_DRAFTS, generate, load_seed
    from melody_gen.key import align_seeds, describe_shifts
    from melody_gen.pianoroll import plot_pianoroll
    from melody_gen.similarity import compare

    if not songs:
        raise gr.Error("請先上傳至少一首歌（mp3 或 MIDI），等它處理完成後再按生成。")
    cfg = load_config()
    n_candidates = int(n_candidates)
    seed_value = int(rand_seed) if rand_seed else random.randint(1, 1_000_000)
    seeds = []
    for i, s in enumerate(songs):
        start, length = seed_ranges[2 * i], seed_ranges[2 * i + 1]
        if start is None or length is None:
            raise InvalidInputError(f"請填寫「{s.name}」的種子起點和長度")
        seeds.append(load_seed(s.melody_midi, float(start), float(length), name=s.name))

    key_note = ""
    if cfg.generation.align_keys:
        seeds, shifts = align_seeds(seeds)
        key_note = describe_shifts([s.name for s in songs], shifts)
        if key_note:
            log.info("種子移調：%s", shifts)

    work = _session_dir()
    progress(0.02, desc="載入模型（第一次會下載，請稍候）")

    def gen_progress(frac: float, msg: str) -> None:
        progress(0.05 + 0.75 * frac, desc=msg)

    results = generate(
        seeds,
        length_sec=float(length_sec),
        top_p=float(top_p),
        seed=seed_value,
        n_candidates=n_candidates,
        oversample=cfg.generation.oversample,
        out_dir=work,
        progress=gen_progress,
    )
    references = {s.name: to_monophonic(read_notes(s.melody_midi)) for s in songs}
    outputs = []
    for i in range(MAX_CANDIDATES):
        if i >= len(results):
            outputs += [gr.Group(visible=False), None, None, None, gr.DownloadButton(visible=False), None, ""]  # fmt: skip
            continue
        r = results[i]
        progress(0.8 + 0.2 * i / len(results), desc=f"試聽檔與相似度：候選 {i + 1}")
        if not r.notes or r.midi_path is None:
            outputs += [gr.Group(visible=True), None, None, None, gr.DownloadButton(visible=False), None, "這個候選沒有生成出音符，請再試一次。"]  # fmt: skip
            continue
        wav = _try_render(r.midi_path, r.midi_path.with_suffix(".wav"))
        sims = compare(r.notes, references, cfg.similarity)
        top = max(sims, key=lambda x: x.score, default=None)
        highlight = None
        if top and top.generated_start_sec is not None:
            highlight = (top.generated_start_sec, top.generated_start_sec + top.window_sec)
        roll = plot_pianoroll(
            r.notes, r.midi_path.with_suffix(".png"), title=f"Candidate {i + 1}",
            highlight=highlight,
        )  # fmt: skip
        outputs += [
            gr.Group(visible=True),
            wav,
            str(r.midi_path),
            wav,
            gr.DownloadButton(visible=False),
            str(roll),
            similarity_markdown(sims, cfg.similarity.warn_threshold),
        ]
    progress(1.0, desc="完成")
    log.info("生成完成：%s（seed=%s）", work, seed_value)
    drafts = min(n_candidates * cfg.generation.oversample, MAX_DRAFTS)
    picked = f"（從 {drafts} 段裡自動挑出的 {n_candidates} 段）" if drafts > n_candidates else ""
    return [
        f"✅ 生成完成，結果在下面的「④ 結果」{picked}。{key_note}"
        f"亂數種子：{seed_value}（填入「進階設定」可重現同樣結果）",
        *outputs,
    ]


def _song_inputs(songs, seed_ranges):
    """整首歌模式的輸入：每首歌的完整旋律、拍點、種子範圍。"""
    from melody_gen.fullsong import SongInput, beats_for_audio, beats_for_midi
    from melody_gen.generate import load_seed
    from melody_gen.transcribe import cache_dir_for

    inputs = []
    for i, s in enumerate(songs):
        start, length = seed_ranges[2 * i], seed_ranges[2 * i + 1]
        if start is None or length is None:
            raise InvalidInputError(f"請填寫「{s.name}」的種子起點和長度")
        load_seed(s.melody_midi, float(start), float(length), name=s.name)  # 範圍有問題時說明原因
        notes = to_monophonic(read_notes(s.melody_midi))
        source = Path(s.source) if s.source else None
        if source and source.is_file() and classify_upload(str(source)) == "audio":
            beats = beats_for_audio(source, cache_dir_for(source))
        elif source and source.is_file():
            beats = beats_for_midi(source, notes)
        elif s.preview and Path(s.preview).is_file():
            beats = beats_for_audio(s.preview)
        else:
            from melody_gen.rhythm import beats_from_notes

            beats = beats_from_notes(notes)
        inputs.append(SongInput(s.name, notes, beats, float(start), float(length)))
    return inputs


def _run_song_generation(songs, top_p, n_candidates, rand_seed, progress, *seed_ranges):
    from melody_gen.fullsong import bars_text, compose
    from melody_gen.generate import load_model
    from melody_gen.pianoroll import plot_pianoroll
    from melody_gen.render import AudioToolMissing, render_arrangement
    from melody_gen.similarity import compare
    from melody_gen.song import SongSettings

    if not songs:
        raise gr.Error("請先上傳至少一首歌（mp3 或 MIDI），等它處理完成後再按生成。")
    cfg = load_config()
    n_candidates = int(n_candidates)
    seed_value = int(rand_seed) if rand_seed else random.randint(1, 1_000_000)
    progress(0.01, desc="分析節拍")
    inputs = _song_inputs(songs, seed_ranges)
    work = _session_dir()
    progress(0.03, desc="載入模型（第一次會下載，請稍候）")
    model = load_model()
    settings = SongSettings(
        top_p=float(top_p),
        drafts=cfg.generation.song_drafts,
        min_pitch=cfg.generation.min_pitch,
        max_pitch=cfg.generation.max_pitch,
        target_sec=cfg.generation.song_target_sec,
    )
    references = {s.name: to_monophonic(read_notes(s.melody_midi)) for s in songs}
    outputs = []
    summary = ""
    for i in range(MAX_CANDIDATES):
        if i >= n_candidates:
            outputs += [gr.Group(visible=False), None, None, None, gr.DownloadButton(visible=False), None, ""]  # fmt: skip
            continue
        base, span = 0.05 + 0.9 * i / n_candidates, 0.9 / n_candidates

        def sub(frac: float, msg: str, base=base, span=span, i=i) -> None:
            progress(base + span * 0.9 * frac, desc=f"候選 {i + 1}/{n_candidates}：{msg}")

        res = compose(
            inputs, settings, seed=seed_value + i, out_dir=work, model=model, progress=sub,
            name=f"candidate_{i + 1}",
        )  # fmt: skip
        summary = res.summary
        progress(base + span * 0.95, desc=f"候選 {i + 1}/{n_candidates}：試聽檔與相似度")
        wav = None
        try:
            wav = str(render_arrangement(res.arrangement_path, work / f"candidate_{i + 1}.wav"))
        except AudioToolMissing as exc:
            log.warning("沒有試聽檔：%s", exc)
        # 原曲量化到和生成結果同一個速度再比，時間軸才對得上（速度可能差幾 %）
        sims = compare(res.notes, res.references or references, cfg.similarity)
        top = max(sims, key=lambda x: x.score, default=None)
        highlight = None
        if top and top.generated_start_sec is not None:
            highlight = (top.generated_start_sec, top.generated_start_sec + top.window_sec)
        roll = plot_pianoroll(
            res.notes, work / f"candidate_{i + 1}.png", title=f"Candidate {i + 1}",
            highlight=highlight,
        )  # fmt: skip
        sections = "<br>".join(bars_text(res.song))
        info = (
            f"{res.summary}\n\n<details><summary>各段落的位置</summary>{sections}</details>\n\n"
            + similarity_markdown(sims, cfg.similarity.warn_threshold)
        )
        outputs += [
            gr.Group(visible=True),
            wav,
            str(res.midi_path),
            wav,
            gr.DownloadButton(value=str(res.arrangement_path), visible=True),
            str(roll),
            info,
        ]
    progress(1.0, desc="完成")
    log.info("整首歌生成完成：%s（seed=%s）", work, seed_value)
    return [
        f"✅ 生成完成，結果在下面的「④ 結果」。{summary.splitlines()[0] if summary else ''}　"
        f"亂數種子：{seed_value}（填入「進階設定」可重現同樣結果）",
        *outputs,
    ]


# ---------------------------------------------------------------- 版面


def build_ui() -> gr.Blocks:
    gen_cfg = load_config().generation
    tolerate_missing_ffprobe()
    with gr.Blocks(title="旋律生成器 melody-gen") as demo:
        gr.Markdown(
            "# 🎵 旋律生成器\n"
            "上傳幾首喜歡的歌，選出每首歌的種子片段，AI 會生成一段**全新的單旋律**，"
            "並列出它和每首原曲的相似度，方便你避開太像的結果。"
        )
        songs_state = gr.State([])

        with gr.Group():
            gr.Markdown("### ① 上傳歌曲")
            uploads = gr.File(
                label="拖放或點選檔案（可多選）：mp3、wav、flac、m4a、ogg、MIDI",
                file_count="multiple",
                file_types=sorted(MIDI_SUFFIXES | AUDIO_SUFFIXES),
                height=140,
            )
            gr.Markdown(
                "<small>mp3 等音檔會先分離人聲再轉成旋律，每首約需 1～3 分鐘；"
                "同一首歌第二次上傳會直接使用快取。</small>"
            )

        gr.Markdown("### ② 選擇每首歌的種子片段")
        # 進度條畫在這個元件上：歌曲列在處理完成前是隱藏的，畫在那裡使用者看不到
        upload_status = gr.Markdown(upload_status_text([], []), min_height=90, container=True)
        song_rows = []
        for i in range(MAX_SONGS):
            with gr.Group(visible=False) as row_group:
                title = gr.Markdown("")
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, min_width=320):
                        audio = gr.Audio(label="整首試聽", interactive=False)
                        roll = gr.Image(
                            label="旋律圖：橘色是音符，黃色底是選定的種子範圍",
                            type="filepath",
                            interactive=False,
                        )
                    with gr.Column(scale=2, min_width=260):
                        start = gr.Slider(
                            0, 600, value=0, step=0.5, label="種子起點（秒）", key=f"s{i}",
                            info="預設已跳到第一個音；拖動後左邊的圖和下面的試聽會跟著更新",
                        )  # fmt: skip
                        length = gr.Slider(
                            min(1.0, gen_cfg.max_seed_sec), gen_cfg.max_seed_sec,
                            value=min(10.0, gen_cfg.max_seed_sec), step=0.5,
                            label=f"種子長度（秒，最多 {gen_cfg.max_seed_sec:g}）", key=f"l{i}",
                        )  # fmt: skip
                        range_info = gr.Markdown("")
                        clip = gr.Audio(label="試聽選定範圍", interactive=False)
            song_rows.append((row_group, title, audio, start, length, range_info, roll, clip))
            for slider in (start, length):
                # input 只在使用者操作時觸發；拖動中只保留最後一次，不會排一長串
                slider.input(
                    functools.partial(update_range, i),
                    inputs=[songs_state, start, length],
                    outputs=[range_info, roll, clip],
                    show_progress="hidden",
                    trigger_mode="always_last",
                )

        with gr.Group():
            gr.Markdown("### ③ 生成設定")
            mode = gr.Radio(
                [MODE_SONG, MODE_CLIP],
                value=MODE_SONG if gen_cfg.mode == "song" else MODE_CLIP,
                label="長度",
                info="整首歌：依原曲速度排成主歌、導歌、副歌、橋段，副歌會反覆出現；"
                "每個候選在 Apple M1 上約需 1～3 分鐘",
            )
            with gr.Row():
                length_sec = gr.Slider(
                    5, 60, value=gen_cfg.length_sec, step=1, label="生成長度（秒）",
                    visible=gen_cfg.mode != "song",
                )  # fmt: skip
                top_p = gr.Slider(
                    0.80, 1.0, value=gen_cfg.top_p, step=0.01,
                    label="創意程度：保守 ←→ 大膽",
                    info="數值越大越有變化，越小越穩定保守",
                )  # fmt: skip
                n_cand = gr.Slider(
                    1, MAX_CANDIDATES, value=gen_cfg.n_candidates, step=1, label="候選數量"
                )
            with gr.Accordion("進階設定", open=False):
                rand_seed = gr.Number(
                    label="亂數種子（0 = 每次隨機；填固定數字可重現結果）", value=0, precision=0
                )
        gen_btn = gr.Button(GENERATE_LABEL, variant="primary", size="lg")
        # 生成進度畫在這裡（候選結果在生成完成前是隱藏的）
        seed_info = gr.Markdown("", min_height=90, container=True)

        gr.Markdown("### ④ 結果")
        cand_outputs = []
        for i in range(MAX_CANDIDATES):
            with gr.Group(visible=False) as cg:
                gr.Markdown(f"#### 候選 {i + 1}")
                with gr.Row():
                    with gr.Column(scale=3):
                        c_roll = gr.Image(label="鋼琴卷軸（黃色底 = 最相似片段）", type="filepath", interactive=False)  # fmt: skip
                        c_audio = gr.Audio(label="試聽", interactive=False)
                    with gr.Column(scale=2):
                        c_sim = gr.Markdown("")
                        c_midi = gr.DownloadButton("⬇️ 下載 MIDI（單旋律）")
                        c_wav = gr.DownloadButton("⬇️ 下載 WAV")
                        c_band = gr.DownloadButton("⬇️ 下載伴奏版 MIDI", visible=False)
            cand_outputs += [cg, c_audio, c_midi, c_wav, c_band, c_roll, c_sim]

        mode.change(
            lambda m: gr.Slider(visible=m != MODE_SONG), inputs=mode, outputs=length_sec,
            show_progress="hidden",
        )  # fmt: skip
        row_outputs = [c for row in song_rows for c in row]
        # 三段式：先鎖住生成按鈕並顯示「處理中」→ 處理 → 恢復按鈕並更新狀態。
        # 恢復要在成功和失敗各接一次：實測處理失敗時 .then 不會被觸發，按鈕會一直鎖住。
        upload_event = uploads.change(
            lock_for_uploads, inputs=uploads, outputs=[upload_status, gen_btn],
            show_progress="hidden",
        ).then(
            process_uploads, inputs=uploads, outputs=[songs_state, *row_outputs],
            show_progress="full", show_progress_on=upload_status,
        )  # fmt: skip
        upload_event.success(
            unlock_after_uploads, inputs=[uploads, songs_state],
            outputs=[upload_status, gen_btn], show_progress="hidden",
        )  # fmt: skip
        upload_event.failure(
            unlock_after_upload_failure, inputs=songs_state,
            outputs=[upload_status, gen_btn], show_progress="hidden",
        )  # fmt: skip
        seed_inputs = [c for row in song_rows for c in row[3:5]]
        gen_event = gen_btn.click(
            lock_for_generation, outputs=[seed_info, gen_btn], show_progress="hidden"
        ).then(
            run_generation,
            inputs=[songs_state, mode, length_sec, top_p, n_cand, rand_seed, *seed_inputs],
            outputs=[seed_info, *cand_outputs],
            show_progress="full",
            show_progress_on=seed_info,
        )
        for after in (gen_event.success, gen_event.failure):
            after(
                unlock_after_generation,
                inputs=seed_info,
                outputs=[seed_info, gen_btn],
                show_progress="hidden",
            )
    return demo


def _setup_logging() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(LOG_PATH, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="旋律生成器介面")
    parser.add_argument("--inbrowser", action="store_true", help="啟動後自動開瀏覽器")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument(
        "--server",
        action="store_true",
        help="伺服器模式：綁定區網／VPN 位址並要求登入（設定見 melody_gen.server_mode）",
    )
    args = parser.parse_args(argv)
    _setup_logging()
    if args.server:
        from melody_gen.server_mode import STATE_PATH, build_launch_kwargs
        from melody_gen.server_security import load_state

        if args.port is not None:
            raise SystemExit("❌ 伺服器模式的連線埠請在 config.local.toml 的 [server] port 設定")
        try:
            launch_kwargs = build_launch_kwargs(load_config().server, load_state(STATE_PATH))
        except UserFacingError as exc:
            raise SystemExit(f"❌ {exc}") from exc
        log.info(
            "以伺服器模式啟動：%s:%s", launch_kwargs["server_name"], launch_kwargs["server_port"]
        )
    else:
        # 只綁本機
        launch_kwargs = {"server_name": "127.0.0.1", "server_port": args.port, "show_error": True}
    demo = build_ui()
    demo.queue(default_concurrency_limit=1).launch(
        inbrowser=args.inbrowser,
        theme=gr.themes.Soft(primary_hue="orange", secondary_hue="amber"),
        # 只開放生成結果的資料夾：log、轉譜快取等其他 outputs 內容不能經由介面讀取
        allowed_paths=[str(SESSIONS_DIR)],
        **launch_kwargs,
    )


if __name__ == "__main__":
    main()
