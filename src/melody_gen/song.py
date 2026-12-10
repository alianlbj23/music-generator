"""整首歌長度的旋律：AMT 只寫每一段的樂句，曲式、反覆、句尾由程式決定。

## 為什麼這樣做

AMT 是「接著寫」的模型，不懂曲式；直接讓它續寫三分鐘會一路漂移，沒有會回來的副歌，
聽起來像即興亂彈。流行歌好聽的關鍵（依重要性）是：拍點清楚、動機反覆、樂句有收尾、
段落有對比。所以：

1. 種子先量化到 16 分音符格線（`rhythm`），取樣時起音、時值只能落在格線上，音高只能用調內音。
2. 每段 8 小節由 4 個 2 小節樂句組成（例如副歌 a a′ b a″）：a′、a″ 照抄 a 的開頭，只讓
   模型重寫句尾，這樣動機一定會反覆。
3. 每個樂句的最後一個音由程式限制：時值夠長、落在穩定音（段落結尾落在主音或三音），
   後面留換氣的休止。
4. 副歌用比主歌高的音區，並多生成幾版、挑對比明顯的。
5. 程式把段落排成曲式（主歌 → 導歌 → 副歌 → … → 最後一次副歌），重複的副歌照抄，
   第二段主歌保留節奏、改幾個音。

真正要模型生成的只有約 30 小節，其餘都是反覆，8 GB 的 M1 也跑得動。
"""

from __future__ import annotations

import logging
import math
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from melody_gen.rhythm import STEPS_PER_BEAT, Grid, QuantizedSeed
from melody_gen.sampler import MAX_CONTEXT_EVENTS, MAX_CONTEXT_TICKS, AmtSampler, Event, NoteRule

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- 調性

_MAJOR_STEPS = (0, 2, 4, 5, 7, 9, 11)
_MINOR_STEPS = (0, 2, 3, 5, 7, 8, 10)
# 音級（1～7）→ 相對主音的半音數
_DEGREE = {
    "major": {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11},
    "minor": {1: 0, 2: 2, 3: 3, 4: 5, 5: 7, 6: 8, 7: 10},
}


@dataclass(frozen=True)
class Tonality:
    tonic: int  # 0 = C
    mode: str  # "major" / "minor"

    def scale_pcs(self) -> frozenset[int]:
        steps = _MAJOR_STEPS if self.mode == "major" else _MINOR_STEPS
        pcs = {(self.tonic + s) % 12 for s in steps}
        if self.mode == "minor":
            pcs.add((self.tonic + 11) % 12)  # 和聲小調的導音
        return frozenset(pcs)

    def degree_pcs(self, degrees: Sequence[int]) -> frozenset[int]:
        table = _DEGREE[self.mode]
        return frozenset((self.tonic + table[d]) % 12 for d in degrees)


# ---------------------------------------------------------------- 段落與曲式


@dataclass(frozen=True)
class SectionPlan:
    """一個段落：名稱、樂句結構（每個字母 2 小節）、音區、各樂句句尾允許的音級。"""

    name: str  # 給使用者看的名稱
    key: str  # 內部代號：verse / pre / chorus / bridge
    phrases: str  # 例如 "aaba"：相同字母照抄開頭、只重寫句尾
    band: tuple[int, int]  # 相對種子中位音高的音區（半音）
    endings: tuple[tuple[int, ...], ...]  # 每個樂句句尾允許的音級
    phrase_bars: int = 2

    @property
    def bars(self) -> int:
        return len(self.phrases) * self.phrase_bars


_INNER = (1, 2, 3, 5, 6)  # 段落中間的句尾：穩定音或常見的暫停音

VERSE = SectionPlan("主歌", "verse", "aabc", (-8, 5), (_INNER, (2, 5, 1, 3), _INNER, (1, 3, 5)))
PRE = SectionPlan("導歌", "pre", "de", (-5, 7), (_INNER, (5, 2)))
CHORUS = SectionPlan("副歌", "chorus", "aaba", (-3, 9), (_INNER, (2, 5, 1, 3), _INNER, (1, 3)))
BRIDGE = SectionPlan("橋段", "bridge", "aabc", (-6, 7), (_INNER, _INNER, _INNER, (5, 2)))


@dataclass(frozen=True)
class FormSlot:
    """曲式裡的一格：用哪個段落、是不是變奏版、給使用者看的標籤。"""

    section: str  # verse / pre / chorus / bridge
    label: str
    variant: str = ""  # "" = 原樣；"v2" = 節奏不變、改幾個音；"final" = 結尾收在主音


def song_form(bar_sec: float, target_sec: float = 200.0) -> list[FormSlot]:
    """依一小節幾秒，排出長度接近 target_sec 的曲式。"""
    core = [
        FormSlot("verse", "主歌 1"),
        FormSlot("verse", "主歌 1（反覆）", "v2"),
        FormSlot("pre", "導歌"),
        FormSlot("chorus", "副歌"),
        FormSlot("verse", "主歌 2", "v2"),
        FormSlot("pre", "導歌"),
        FormSlot("chorus", "副歌"),
        FormSlot("bridge", "橋段"),
        FormSlot("chorus", "副歌"),
        FormSlot("chorus", "最後的副歌", "final"),
    ]
    bars = {"verse": 8, "pre": 4, "chorus": 8, "bridge": 8}

    def length(form):
        return sum(bars[s.section] for s in form) * bar_sec

    form = list(core)
    # 速度慢、太長：先拿掉主歌 1 的反覆，再拿掉橋段後的一次副歌
    if length(form) > target_sec * 1.2:
        form.pop(1)
    if length(form) > target_sec * 1.2:
        form.pop(7)
    # 速度快、太短：在最後多一次副歌
    while length(form) < target_sec * 0.8:
        form.insert(-1, FormSlot("chorus", "副歌"))
    return form


PLANS = {"verse": VERSE, "pre": PRE, "chorus": CHORUS, "bridge": BRIDGE}


# ---------------------------------------------------------------- 生成


@dataclass
class SongSettings:
    top_p: float = 0.95
    drafts: int = 4  # 每個段落生成幾版，挑最好的
    min_pitch: int = 48
    max_pitch: int = 84
    target_sec: float = 200.0


@dataclass
class GeneratedSong:
    events: list[Event]  # 整首歌的單旋律（tick）
    grid: Grid
    tonality: Tonality
    form: list[tuple[FormSlot, int, int]]  # （段落, 起點 tick, 終點 tick）
    sections: dict[str, list[Event]] = field(default_factory=dict)  # 不重複的段落（從 0 開始）

    @property
    def seconds(self) -> float:
        return self.form[-1][2] * 0.01 if self.form else 0.0


_DURATION_STEPS = (1, 2, 3, 4, 6, 8)  # 16 分、8 分、附點 8 分、4 分、附點 4 分、2 分
MAX_GAP_BEATS = 1.5  # 樂句中間最長的休止


def _shift(events: Sequence[Event], ticks: int) -> list[Event]:
    return [Event(e.onset + ticks, e.dur, e.pitch) for e in events]


def _context(
    history: Sequence[list[Event]], grid: Grid, room_events: int
) -> tuple[list[Event], int]:
    """把之前的材料（依序、各自從 0 開始、長度為整小節）接起來，只保留最後放得下的部分。

    回傳（音, 上下文結束的 tick）；時間從 0 開始，平移量是整小節，拍點位置不變。
    """
    out: list[Event] = []
    offset = 0
    for chunk in history:
        if not chunk:
            continue
        length = math.ceil((chunk[-1].onset + chunk[-1].dur) / grid.bar) * grid.bar
        out.extend(_shift(chunk, offset))
        offset += length
    # 時間上限：生成這一段也要放得進 95 秒
    limit_ticks = MAX_CONTEXT_TICKS - 8 * grid.bar
    limit_events = MAX_CONTEXT_EVENTS - room_events
    start = 0
    while out and (
        offset - start > limit_ticks or sum(1 for e in out if e.onset >= start) * 1.3 > limit_events
    ):
        start += grid.bar
    kept = [e for e in out if e.onset >= start]
    return _shift(kept, -start), offset - start


def _band_pitches(
    tonality: Tonality, center: int, band: tuple[int, int], settings: SongSettings
) -> frozenset[int]:
    lo = max(settings.min_pitch, center + band[0])
    hi = min(settings.max_pitch, center + band[1])
    pcs = tonality.scale_pcs()
    return frozenset(p for p in range(lo, hi + 1) if p % 12 in pcs)


def _sample_phrase(
    sampler: AmtSampler,
    grid: Grid,
    start: int,
    end: int,
    pitches: frozenset[int],
    cadence: frozenset[int],
    rest_steps: int,
    copy: Sequence[Event] = (),
) -> list[Event]:
    """在 [start, end) 寫一個樂句：先照抄 copy（已平移好的音），再由模型寫到句尾。

    最後一個音（句尾）的起音落在「句尾區」（換氣休止前的最後兩拍）裡，時值延長到換氣前，
    音高限制在 cadence 裡。保證一定會有句尾音：之前的音都不能長到蓋過句尾區。
    """
    beat = grid.beat
    stop = end - rest_steps * grid.step  # 句尾音在這裡結束，之後是換氣
    min_last = 2 * grid.step if rest_steps <= 2 else beat
    latest = stop - min_last
    zone = stop - 2 * beat
    notes: list[Event] = []
    for e in copy:
        if e.onset >= zone:
            break
        sampler.force(e)
        notes.append(e)
    durations = [s * grid.step for s in _DURATION_STEPS]
    while True:
        prev_end = sampler.last_note_end if notes else start
        earliest = max(start, prev_end)
        # 樂句中間不要停太久；句首可以晚一點進（最多一拍半）
        gap = int(MAX_GAP_BEATS * beat)
        rule = NoteRule(
            earliest=earliest,
            latest=min(latest, earliest + gap),
            grid=grid.step,
            pitches=pitches,
            durations=durations,
        )

        def dur_rule(onset: int) -> list[int]:
            if onset >= zone:
                return [stop - onset]
            return [d for d in durations if onset + d <= latest]

        def pitch_rule(onset: int, dur: int) -> frozenset[int] | None:
            if onset >= zone:
                return frozenset(p for p in pitches if p % 12 in cadence) or None
            return None

        e = sampler.sample_note(rule, pitch_rule=pitch_rule, dur_rule=dur_rule)
        if e is None:
            break
        notes.append(e)
        if e.onset >= zone:
            break
    return notes


def _vary_pitches(
    sampler: AmtSampler,
    source: Sequence[Event],
    offset: int,
    pitches: frozenset[int],
    rng: random.Random,
    ratio: float = 0.2,
    keep_last: bool = True,
) -> list[Event]:
    """節奏照抄，讓模型重選約 ratio 比例的音高（句尾音不動）：第二段主歌、反覆用。"""
    out: list[Event] = []
    candidates = list(range(len(source) - (1 if keep_last else 0)))
    chosen = set(rng.sample(candidates, k=min(len(candidates), round(len(source) * ratio))))
    for i, e in enumerate(source):
        moved = Event(e.onset + offset, e.dur, e.pitch)
        if i in chosen and e.pitch is not None:
            near = frozenset(p for p in pitches if abs(p - e.pitch) <= 4 and p != e.pitch)
            if near:
                pitch = sampler.resample_pitch(moved.onset, moved.dur, near)
                out.append(Event(moved.onset, moved.dur, pitch))
                continue
        sampler.force(moved)
        out.append(moved)
    return out


@dataclass(frozen=True)
class _SectionResult:
    events: list[Event]  # 從 0 開始
    score: float


def section_score(events: Sequence[Event], grid: Grid, bars: int) -> float:
    """段落的品質分數（0～1）：給「同一段多生成幾版、挑一版」用。

    看的是製作人會在意、又算得出來的東西：音的疏密、級進比例、大跳後有沒有反向、
    節奏型在段落內的重複程度、音域。
    """
    notes = [e for e in events if e.pitch is not None]
    if len(notes) < bars * 2:
        return 0.0
    per_bar = len(notes) / bars
    density = 1.0 - min(1.0, abs(per_bar - 6.0) / 6.0)
    steps = [abs(b.pitch - a.pitch) for a, b in zip(notes, notes[1:], strict=False)]
    stepwise = sum(1 for s in steps if s <= 2) / len(steps)
    step_score = 1.0 - min(1.0, abs(stepwise - 0.65) / 0.4)
    big = [i for i, s in enumerate(steps) if s >= 5]
    recovered = 0
    for i in big:
        if i + 1 < len(steps):
            a, b, c = notes[i].pitch, notes[i + 1].pitch, notes[i + 2].pitch
            if (b - a) * (c - b) < 0 and abs(c - b) <= 3:
                recovered += 1
    leap_score = recovered / len(big) if big else 1.0
    huge = sum(1 for s in steps if s > 7) / len(steps)
    leap_score *= 1.0 - min(1.0, huge / 0.1)
    # 每小節的節奏型（起音位置）在段落內重複的比例
    patterns = []
    for b in range(bars):
        lo, hi = b * grid.bar, (b + 1) * grid.bar
        patterns.append(tuple((e.onset - lo) // grid.step for e in notes if lo <= e.onset < hi))
    repeats = sum(1 for i, p in enumerate(patterns) if p and p in patterns[:i]) / bars
    rhythm = 1.0 - min(1.0, abs(repeats - 0.5) / 0.5)
    pitches = [e.pitch for e in notes]
    span = max(pitches) - min(pitches)
    span_score = 1.0 if 5 <= span <= 14 else 0.5
    repeated = sum(1 for s in steps if s == 0) / len(steps)
    stuck = 1.0 - min(1.0, max(0.0, repeated - 0.45) / 0.3)
    return (
        0.2 * density
        + 0.2 * step_score
        + 0.2 * leap_score
        + 0.15 * rhythm
        + 0.1 * span_score
        + 0.15 * stuck
    ) * (0.4 + 0.6 * stuck)


def _bar_shapes(events: Sequence[Event], grid: Grid) -> list[tuple]:
    """每小節的「形狀」：起音位置＋相對該小節第一個音的音程（移調後照抄也認得出來）。"""
    bars: dict[int, list[Event]] = {}
    for e in events:
        if e.pitch is not None:
            bars.setdefault(e.onset // grid.bar, []).append(e)
    shapes = []
    for b, notes in bars.items():
        if len(notes) < 2:
            continue
        base = notes[0].pitch
        shapes.append(tuple(((e.onset - b * grid.bar) // grid.step, e.pitch - base) for e in notes))
    return shapes


def novelty(events: Sequence[Event], earlier: Sequence[Sequence[Event]], grid: Grid) -> float:
    """1 = 每一小節都是新的；0 = 每一小節都和之前的段落（或種子）一模一樣。"""
    mine = _bar_shapes(events, grid)
    if not mine:
        return 1.0
    seen = {shape for old in earlier for shape in _bar_shapes(old, grid)}
    return 1.0 - sum(1 for shape in mine if shape in seen) / len(mine)


def _inner_contrast(events: Sequence[Event], plan: SectionPlan, grid: Grid) -> float:
    """段落裡「不同字母」的樂句（例如 aaba 的 b）要和前面的樂句不一樣。"""
    phrase_len = plan.phrase_bars * grid.bar
    phrases = [
        [e for e in events if i * phrase_len <= e.onset < (i + 1) * phrase_len]
        for i in range(len(plan.phrases))
    ]
    scores = []
    for i, letter in enumerate(plan.phrases):
        if letter in plan.phrases[:i]:
            continue  # 照抄開頭的樂句本來就該一樣
        earlier = [p for j, p in enumerate(phrases[:i]) if plan.phrases[j] != letter]
        if earlier:
            scores.append(novelty(phrases[i], earlier, grid))
    return min(scores, default=1.0)


def _median_pitch(events: Sequence[Event]) -> float:
    pitches = [e.pitch for e in events if e.pitch is not None]
    return statistics.median(pitches) if pitches else 0.0


def _mean_dur(events: Sequence[Event]) -> float:
    durs = [e.dur for e in events if e.pitch is not None]
    return statistics.mean(durs) if durs else 0.0


def generate_section(
    sampler: AmtSampler,
    plan: SectionPlan,
    context: list[Event],
    context_end: int,
    grid: Grid,
    tonality: Tonality,
    center: int,
    settings: SongSettings,
) -> list[Event]:
    """用 sampler 接在 context 後面寫一段（回傳從 0 開始的音）。"""
    pitches = _band_pitches(tonality, center, plan.band, settings)
    sampler.start(context)
    phrase_len = plan.phrase_bars * grid.bar
    out: list[Event] = []
    first_of: dict[str, tuple[int, list[Event]]] = {}
    for i, letter in enumerate(plan.phrases):
        start = context_end + i * phrase_len
        end = start + phrase_len
        last = i == len(plan.phrases) - 1
        rest = STEPS_PER_BEAT if (i % 2 == 1 or last) else 2
        cadence = tonality.degree_pcs(plan.endings[i])
        copy: list[Event] = []
        if letter in first_of:
            src_start, src_notes = first_of[letter]
            copy = _shift(src_notes, start - src_start)
        notes = _sample_phrase(sampler, grid, start, end, pitches, cadence, rest, copy)
        if letter not in first_of:
            first_of[letter] = (start, notes)
        out.extend(notes)
    return _shift(out, -context_end)


def _best_section(
    sampler: AmtSampler,
    plan: SectionPlan,
    history: Sequence[list[Event]],
    grid: Grid,
    tonality: Tonality,
    center: int,
    settings: SongSettings,
    accept: Callable[[list[Event]], float] | None = None,
    avoid: Sequence[Sequence[Event]] = (),
) -> list[Event]:
    """同一段生成 settings.drafts 版，挑分數最高的。

    accept 可以再乘上額外的分數（例如副歌的對比）；avoid 是之前的段落和種子：
    小節照抄它們的版本會被扣分（段落之間要有區別，也不要抄原曲）。
    """
    context, context_end = _context(history, grid, room_events=plan.bars * 12)
    best: _SectionResult | None = None
    for _ in range(settings.drafts):
        events = generate_section(
            sampler, plan, context, context_end, grid, tonality, center, settings
        )
        score = section_score(events, grid, plan.bars)
        score *= 0.4 + 0.6 * _inner_contrast(events, plan, grid)
        if avoid:
            score *= 0.3 + 0.7 * novelty(events, avoid, grid)
        if accept is not None:
            score *= accept(events)
        if best is None or score > best.score:
            best = _SectionResult(events, score)
    log.info("%s：挑出分數 %.2f", plan.name, best.score)
    return best.events


def generate_song(
    model,
    seeds: Sequence[QuantizedSeed],
    tonality: Tonality,
    settings: SongSettings | None = None,
    seed: int = 0,
    progress: Callable[[float, str], None] | None = None,
) -> GeneratedSong:
    """從量化好的種子生成一首歌的旋律。seeds 必須用同一個 grid、已經移到同一個調。"""
    settings = settings or SongSettings()
    grid = seeds[0].grid
    rng = random.Random(seed)
    sampler = AmtSampler(model, seed=seed, top_p=settings.top_p)
    seed_events = [s.events for s in seeds if s.events]
    center = round(_median_pitch([e for s in seed_events for e in s]))

    def seed_for(i: int) -> list[Event]:
        return seed_events[i % len(seed_events)]

    def report(frac: float, msg: str) -> None:
        if progress:
            progress(frac, msg)

    sections: dict[str, list[Event]] = {}
    report(0.0, "寫主歌")
    all_seeds = list(seed_events)
    sections["verse"] = _best_section(
        sampler, VERSE, [seed_for(0)], grid, tonality, center, settings, avoid=all_seeds
    )
    report(0.25, "寫導歌")
    sections["pre"] = _best_section(
        sampler,
        PRE,
        [seed_for(0), sections["verse"]],
        grid,
        tonality,
        center,
        settings,
        avoid=[*all_seeds, sections["verse"]],
    )
    verse_median = _median_pitch(sections["verse"])
    verse_dur = _mean_dur(sections["verse"])

    def chorus_contrast(events: list[Event]) -> float:
        lift = _median_pitch(events) - verse_median
        longer = _mean_dur(events) / verse_dur if verse_dur else 1.0
        return min(1.0, 0.4 + 0.2 * max(0.0, lift)) * min(1.0, 0.6 + 0.4 * longer)

    report(0.45, "寫副歌")
    sections["chorus"] = _best_section(
        sampler,
        CHORUS,
        [seed_for(1), sections["verse"], sections["pre"]],
        grid,
        tonality,
        # 副歌的音區以主歌實際的高度為準往上抬
        max(center, round(verse_median) + 2),
        settings,
        accept=chorus_contrast,
        avoid=[*all_seeds, sections["verse"], sections["pre"]],
    )
    report(0.7, "寫橋段")
    sections["bridge"] = _best_section(
        sampler,
        BRIDGE,
        [seed_for(2), sections["chorus"]],
        grid,
        tonality,
        center,
        settings,
        avoid=[*all_seeds, sections["verse"], sections["pre"], sections["chorus"]],
    )

    report(0.9, "排成整首歌")
    form = song_form(grid.bar * 0.01, settings.target_sec)
    events: list[Event] = []
    slots: list[tuple[FormSlot, int, int]] = []
    cursor = 0
    for slot in form:
        plan = PLANS[slot.section]
        source = sections[slot.section]
        length = plan.bars * grid.bar
        if slot.variant == "v2":
            pitches = _band_pitches(tonality, center, plan.band, settings)
            context, context_end = _context([seed_for(0), source], grid, len(source) + 8)
            sampler.start(context)
            varied = _vary_pitches(sampler, source, context_end, pitches, rng)
            body = _shift(varied, -context_end)
        elif slot.variant == "final":
            body = _final_ending(source, tonality, grid, length)
        else:
            body = list(source)
        events.extend(_shift(body, cursor))
        slots.append((slot, cursor, cursor + length))
        cursor += length
    report(1.0, "完成")
    return GeneratedSong(events, grid, tonality, slots, sections)


def _final_ending(
    source: Sequence[Event], tonality: Tonality, grid: Grid, length: int
) -> list[Event]:
    """最後一次副歌：最後一個音改成最近的主音，延長到小節結束前一拍。"""
    body = list(source)
    if not body:
        return body
    last = body[-1]
    tonic_pcs = tonality.degree_pcs([1])
    candidates = [p for p in range(last.pitch - 6, last.pitch + 7) if p % 12 in tonic_pcs]
    pitch = min(candidates, key=lambda p: abs(p - last.pitch))
    end = length - grid.beat
    body[-1] = Event(last.onset, max(last.dur, end - last.onset), pitch)
    return body
