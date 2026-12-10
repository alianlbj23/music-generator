"""用 Anticipatory Music Transformer（AMT）從種子片段生成新的單旋律。

## 多個種子怎麼組合（設計決定）

AMT 有兩種條件化方式（見論文 arXiv:2306.08620 與 repo README）：

1. **history prompt**：把事件放在 start_time 之前，模型以自回歸方式「接著寫」。
2. **anticipation controls**：把事件當成未來的控制訊號，模型會在那些音「周圍」生成
   伴奏或填空，而且 `generate` 的輸出會把 controls 原封不動合併回去
   （README 的伴奏範例就是這樣用 `ops.combine` 還原旋律）。

我們要的是「全新的旋律」而且要避免抄襲，若把種子當 controls，種子的音符本身會出現在
輸出時間軸上，等於把原曲片段直接放進結果；因此本專案選擇 **依序把各種子串成 history
prompt**（種子之間留一小段休止），從 prompt 結尾開始讓模型續寫，最後只保留
start_time 之後「新生成」的部分。注意 AMT 的上下文是 1024 token（約 340 個音），
排在越後面的種子對結果影響越大。

## 單旋律整理

- 種子先整理成單旋律（同時只留最高音），全部放在同一個樂器（鋼琴，program 0）。
- 生成時用 logits 遮罩只允許這個樂器、且在設定音域內的音，避免模型把篇幅花在鼓或貝斯。
- 輸出再做一次單旋律整理（同時間只留最高音）。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from melody_gen.config import MODELS_DIR, load_config
from melody_gen.device import best_device
from melody_gen.errors import InvalidInputError
from melody_gen.midi_utils import Note, clip_notes, read_notes, to_monophonic, write_notes
from melody_gen.ranking import pick_best

log = logging.getLogger(__name__)

MODEL_ID = "stanford-crfm/music-medium-800k"
# 固定模型版本，避免上游更新改變結果
MODEL_REVISION = "93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6"
MELODY_INSTRUMENT = 0  # General MIDI 0 = Acoustic Grand Piano
SEED_GAP_SEC = 0.5  # 種子之間的休止
# AMT 詞彙表最多 100 秒，保留一點緩衝
MAX_TOTAL_SEC = 95.0
# 一次最多實際生成幾段（候選數量 × oversample 的上限），避免等太久
MAX_DRAFTS = 15

_model_lock = threading.Lock()
_model_cache: dict[str, object] = {}


@dataclass(frozen=True)
class Seed:
    """一個種子片段：單旋律、從 0 秒開始。"""

    notes: list[Note]
    length_sec: float
    name: str = ""


@dataclass(frozen=True)
class GeneratedMelody:
    notes: list[Note]
    midi_path: Path | None


# ---------------------------------------------------------------- 種子與事件轉換


def load_seed(midi: str | Path, start_sec: float, length_sec: float, name: str = "") -> Seed:
    """從 MIDI 檔讀出 [start_sec, start_sec+length_sec) 的片段，整理成單旋律。"""
    max_seed = load_config().generation.max_seed_sec
    if not (isinstance(start_sec, int | float) and start_sec >= 0):
        raise InvalidInputError("種子起點必須是 0 或正數（秒）")
    if not (isinstance(length_sec, int | float) and 0 < length_sec <= max_seed):
        raise InvalidInputError(f"種子長度必須大於 0 且不超過 {max_seed:g} 秒")
    name = name or Path(midi).stem
    notes = to_monophonic(read_notes(midi))
    if not notes:
        raise InvalidInputError(f"「{name}」裡找不到任何旋律音符，請換一首歌或換一個檔案。")
    seg = clip_notes(notes, float(start_sec), float(start_sec) + float(length_sec))
    if not seg:
        raise InvalidInputError(
            _empty_range_message(notes, float(start_sec), float(length_sec), name)
        )
    return Seed(notes=seg, length_sec=float(length_sec), name=name)


def _empty_range_message(notes: Sequence[Note], start: float, length: float, name: str) -> str:
    """種子範圍裡沒有音符時的說明：哪首歌、哪一段，以及建議改成的起點。"""
    end = start + length
    last = max(n.end for n in notes)
    head = (
        f"「{name}」的種子範圍 {round(start, 2):g}～{round(end, 2):g} 秒之間沒有音符"
        f"（這首歌的旋律約 {last:.0f} 秒）。"
    )
    after = [n.start for n in notes if n.start >= end]
    before = [n.end for n in notes if n.end <= start]
    if after:
        nxt = min(after)
        # 往前取到 0.5 秒，跟滑桿的單位一致，也讓第一個音完整落在範圍內
        suggest = max(0.0, (nxt // 0.5) * 0.5)
        tip = f"最近的音從 {nxt:.1f} 秒開始，建議把起點改成 {suggest:g} 秒左右"
        if not before:  # 選在第一個音之前：多半是前奏
            tip += "（前奏常常沒有人聲旋律，從主歌開始選效果通常比較好）"
    else:
        prev = max(before)
        suggest = max(0.0, ((prev - length) // 0.5) * 0.5)
        tip = f"最後一個音在 {prev:.1f} 秒結束，建議把起點往前移到 {suggest:g} 秒左右"
    return f"{head}{tip}；或對照這首歌旋律圖上的橘色音符，選一段有音的範圍。"


def notes_to_events(notes: Sequence[Note], instrument: int = MELODY_INSTRUMENT) -> list[int]:
    """Note 串列 → AMT 的 arrival-time 事件 token（每個音 3 個 token）。"""
    from anticipation.config import MAX_DUR, MAX_TIME, TIME_RESOLUTION
    from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, TIME_OFFSET

    events: list[int] = []
    for n in sorted(notes, key=lambda x: (x.start, x.pitch)):
        t = round(n.start * TIME_RESOLUTION)
        d = max(1, min(round((n.end - n.start) * TIME_RESOLUTION), MAX_DUR - 1))
        if t >= MAX_TIME:
            break
        events.extend([TIME_OFFSET + t, DUR_OFFSET + d, NOTE_OFFSET + instrument * 128 + n.pitch])
    return events


def events_to_notes(events: Sequence[int], instrument: int | None = None) -> list[Note]:
    """AMT 事件 token → Note 串列；instrument 不為 None 時只留該樂器。"""
    from anticipation.config import MAX_NOTE, TIME_RESOLUTION
    from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, TIME_OFFSET

    notes: list[Note] = []
    for i in range(0, len(events) - 2, 3):
        tm, dur, note = events[i : i + 3]
        note -= NOTE_OFFSET
        if not 0 <= note < MAX_NOTE:  # REST 等非音符 token
            continue
        instr, pitch = divmod(note, 128)
        if instr == 128 or (instrument is not None and instr != instrument):
            continue  # 128 = 鼓
        start = (tm - TIME_OFFSET) / TIME_RESOLUTION
        end = start + (dur - DUR_OFFSET) / TIME_RESOLUTION
        notes.append(Note(start, end, pitch))
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def build_prompt(seeds: Sequence[Seed]) -> tuple[list[Note], float]:
    """把多個種子依序串接成一條時間軸，回傳（音符, prompt 結束秒數）。"""
    if not seeds:
        raise InvalidInputError("至少需要一個種子片段")
    out: list[Note] = []
    offset = 0.0
    for s in seeds:
        out.extend(Note(n.start + offset, n.end + offset, n.pitch, n.velocity) for n in s.notes)
        offset += s.length_sec + SEED_GAP_SEC
    return out, offset


# ---------------------------------------------------------------- 模型


def load_model(device: str | None = None):
    """載入 AMT 模型（第一次會下載到 models/huggingface/，之後直接用快取）。"""
    from transformers import AutoModelForCausalLM

    if device is None:
        device = best_device()
    with _model_lock:
        if device not in _model_cache:
            log.info("載入模型 %s 到 %s", MODEL_ID, device)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID, revision=MODEL_REVISION, cache_dir=MODELS_DIR / "huggingface"
            )
            _model_cache[device] = model.to(device).eval()
        return _model_cache[device]


class _MelodyOnlyModel:
    """包住 AMT 模型：把「指定樂器＋音域以外」的音符 token 機率設成 0。

    AMT 的 `generate` 只會呼叫 `model(input_ids).logits` 與 `model.device`，
    所以在這裡加遮罩就能限制輸出，不需要修改上游程式碼。
    """

    def __init__(self, model, instrument: int, min_pitch: int, max_pitch: int):
        import torch
        from anticipation.config import MAX_NOTE
        from anticipation.vocab import NOTE_OFFSET

        self._model = model
        self.device = model.device
        vocab = model.config.vocab_size
        mask = torch.zeros(vocab, device=model.device)
        mask[NOTE_OFFSET : NOTE_OFFSET + MAX_NOTE] = -float("inf")
        lo = NOTE_OFFSET + instrument * 128 + min_pitch
        mask[lo : lo + (max_pitch - min_pitch + 1)] = 0.0
        self._mask = mask

    def __call__(self, input_ids):
        out = self._model(input_ids)
        return SimpleNamespace(logits=out.logits + self._mask)


def generate(
    seeds: Sequence[Seed],
    length_sec: float,
    top_p: float = 0.90,
    seed: int = 0,
    n_candidates: int = 3,
    oversample: int = 1,
    out_dir: Path | None = None,
    model=None,
    progress: Callable[[float, str], None] | None = None,
) -> list[GeneratedMelody]:
    """從種子生成 n_candidates 段新的單旋律。

    oversample > 1 時實際生成 n_candidates × oversample 段（最多 MAX_DRAFTS），
    用 ranking.pick_best 留下分數最高的 n_candidates 段，分數高的排前面。

    回傳每個候選的音符（從 0 秒開始）；給 out_dir 時同時寫出 candidate_{i}.mid。
    progress(比例, 說明) 會在每一段開始生成時被呼叫。
    """
    import torch
    from anticipation.sample import generate as amt_generate

    gen_cfg = load_config().generation
    if not 0 < length_sec <= 60:
        raise InvalidInputError("生成長度必須介於 0 到 60 秒之間")
    if not 0 < top_p <= 1:
        raise InvalidInputError("創意程度（top_p）必須介於 0 和 1 之間")
    if not 1 <= n_candidates <= 10:
        raise InvalidInputError("候選數量必須介於 1 到 10")
    if not 1 <= oversample <= 5:
        raise InvalidInputError("多生成的倍數（oversample）必須介於 1 到 5")

    prompt_notes, start = build_prompt(seeds)
    if start + length_sec > MAX_TOTAL_SEC:
        raise InvalidInputError(
            f"種子總長 {start:.0f} 秒加上生成長度 {length_sec:.0f} 秒超過模型上限 "
            f"{MAX_TOTAL_SEC:.0f} 秒，請縮短種子或生成長度"
        )
    prompt = notes_to_events(prompt_notes)

    if model is None:
        model = load_model()
    masked = _MelodyOnlyModel(model, MELODY_INSTRUMENT, gen_cfg.min_pitch, gen_cfg.max_pitch)

    total = min(n_candidates * oversample, MAX_DRAFTS)
    drafts: list[list[Note]] = []
    for i in range(total):
        if progress:
            progress(i / total, f"生成第 {i + 1}/{total} 段旋律")
        notes: list[Note] = []
        for attempt in range(3):  # 偶爾會生成不出音符，換個亂數重試
            torch.manual_seed(seed + i + 1000 * attempt)
            events = amt_generate(
                masked,
                start_time=start,
                end_time=start + length_sec,
                inputs=list(prompt),
                top_p=top_p,
            )
            # 只保留 start 之後新生成的音（prompt 裡的種子不算），並平移到 0 秒
            generated = [
                n for n in events_to_notes(events, MELODY_INSTRUMENT) if n.start >= start - 1e-6
            ]
            notes = to_monophonic(clip_notes(generated, start, start + length_sec))
            if notes:
                break
            log.warning("第 %d 段第 %d 次生成沒有音符，重試", i + 1, attempt + 1)
        drafts.append(notes)

    if total > n_candidates:
        if progress:
            progress(0.99, f"從 {total} 段裡挑選 {n_candidates} 段")
        # 疏密和種子比較：種子每秒幾個音（不含種子之間的休止）
        seed_sec = sum(s.length_sec for s in seeds)
        seed_density = len(prompt_notes) / seed_sec if seed_sec > 0 else None
        chosen = pick_best(drafts, length_sec, n_candidates, seed_density)
        log.info("生成 %d 段，留下第 %s 段", total, [i + 1 for i in chosen])
    else:
        chosen = list(range(total))

    results: list[GeneratedMelody] = []
    for rank, index in enumerate(chosen):
        notes = drafts[index]
        midi_path = None
        if out_dir is not None and notes:
            out_dir.mkdir(parents=True, exist_ok=True)
            midi_path = out_dir / f"candidate_{rank + 1}.mid"
            write_notes(notes, midi_path)
        results.append(GeneratedMelody(notes=notes, midi_path=midi_path))
    if progress:
        progress(1.0, "生成完成")
    return results
