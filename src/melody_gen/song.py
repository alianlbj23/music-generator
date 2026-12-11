"""整首歌長度的旋律：AMT 只寫每一段的樂句，曲式、反覆、句尾由程式決定。

## 為什麼這樣做

AMT 是「接著寫」的模型，不懂曲式；直接讓它續寫三分鐘會一路漂移，沒有會回來的副歌，
聽起來像即興亂彈。流行歌好聽的關鍵（依重要性）是：拍點清楚、動機反覆、樂句有收尾、
段落有對比、副歌有抬升。做法分三層：

1. **取樣時就禁止的寫法**（`_pitch_filter`、`_onset_filter`、`_dur_filter`）：只能落在
   16 分音符格線與調內音；同音最多連 3 個、不能只在兩個音之間來回、跳進後要反向級進、
   不能整拍空掉強拍、16 分音符不能一直連下去。句尾音落在穩定音並靠近前一個音。
2. **同一段多生成幾版再挑**（`section_metrics`）：音高變化、同音比例、16 分音符比例、
   強拍有沒有音、跳進後有沒有收回；副歌必須比主歌高、全曲最高音在副歌；
   段落之間不能照抄，也不能和原曲太像（用相似度計算檢查）。
3. **程式排曲式**（`song_form`）：前奏 → 主歌 → 導歌 → 副歌 → 間奏 → 主歌 2（節奏照舊、
   後半改寫）→ 導歌 → 副歌 → 橋段 → 最後的副歌（升調）→ 尾句 → 尾奏。

每段 8 小節由 4 個 2 小節樂句組成（例如副歌 a a′ b a″）：a′、a″ 照抄 a 的開頭，
只讓模型重寫句尾，動機一定會反覆。真正要模型生成的只有約 30 小節。
這些規則和門檻來自多位審查者（製作人、旋律寫作、聽眾角度）對生成結果的逐小節意見。
"""

from __future__ import annotations

import logging
import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from melody_gen.midi_utils import Note
from melody_gen.rhythm import Grid, QuantizedSeed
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

    def shifted(self, semitones: int) -> Tonality:
        return Tonality((self.tonic + semitones) % 12, self.mode)


# ---------------------------------------------------------------- 段落與曲式


@dataclass(frozen=True)
class SectionPlan:
    """一個段落：名稱、樂句結構（每個字母 2 小節）、音區、各樂句句尾允許的音級。

    句尾音級：二級、五級只當「問句」（第 2 句），段落最後一句收在一級或三級
    （導歌、橋段收在五級，讓下一段接得上）。
    """

    name: str  # 給使用者看的名稱
    key: str  # 內部代號：verse / pre / chorus / bridge
    phrases: str  # 例如 "aaba"：相同字母照抄開頭、只重寫句尾
    band: tuple[int, int]  # 相對中心音高的音區（半音）
    endings: tuple[tuple[int, ...], ...]  # 每個樂句句尾允許的音級
    phrase_bars: int = 2

    @property
    def bars(self) -> int:
        return len(self.phrases) * self.phrase_bars


VERSE = SectionPlan("主歌", "verse", "aabc", (-7, 4), ((1, 3, 5), (2, 5), (3, 5, 6), (1, 3)))
PRE = SectionPlan("導歌", "pre", "de", (-4, 3), ((3, 5, 6), (5,)))
CHORUS = SectionPlan("副歌", "chorus", "aaba", (-1, 10), ((1, 3, 5), (2, 5), (3, 5, 6), (1, 3)))
BRIDGE = SectionPlan("橋段", "bridge", "aabc", (-5, 6), ((3, 5, 6), (2, 5), (3, 6), (5,)))
PLANS = {"verse": VERSE, "pre": PRE, "chorus": CHORUS, "bridge": BRIDGE}
# 只有伴奏、沒有旋律的段落，以及尾句
FRAME_BARS = {"intro": 4, "inter": 2, "tag": 2, "outro": 2}


@dataclass(frozen=True)
class FormSlot:
    """曲式裡的一格。

    section：verse / pre / chorus / bridge，或沒有旋律的 intro / inter / outro，以及 tag（尾句）。
    variant：""＝原樣；"v2"＝節奏照舊、後半改寫；"final"＝最後的副歌（結尾收在主音）。
    transpose：這一格整段升幾個半音（最後的副歌升調）。
    """

    section: str
    label: str
    variant: str = ""
    transpose: int = 0
    bars: int = 0  # 0 = 用預設的小節數

    def length_bars(self) -> int:
        if self.bars:
            return self.bars
        if self.section in PLANS:
            return PLANS[self.section].bars
        return FRAME_BARS[self.section]


def song_form(bar_sec: float, target_sec: float = 200.0) -> list[FormSlot]:
    """依一小節幾秒，排出長度接近 target_sec 的曲式。"""
    form = [
        FormSlot("intro", "前奏"),
        FormSlot("verse", "主歌 1"),
        FormSlot("pre", "導歌"),
        FormSlot("chorus", "副歌"),
        FormSlot("inter", "間奏"),
        FormSlot("verse", "主歌 2", "v2"),
        FormSlot("pre", "導歌"),
        FormSlot("chorus", "副歌"),
        FormSlot("bridge", "橋段"),
        FormSlot("chorus", "最後的副歌", "final"),
        FormSlot("tag", "尾句"),
        FormSlot("outro", "尾奏"),
    ]

    def seconds(f: list[FormSlot]) -> float:
        return sum(s.length_bars() for s in f) * bar_sec

    # 速度快、太短：主歌 1 唱兩遍（第二遍後半改寫），再不夠就在橋段後多一次副歌
    if seconds(form) < target_sec * 0.85:
        form.insert(2, FormSlot("verse", "主歌 1（第二段）", "v2"))
    while seconds(form) < target_sec * 0.85:
        idx = next(i for i, s in enumerate(form) if s.section == "bridge") + 1
        form.insert(idx, FormSlot("chorus", "副歌"))
    # 速度慢、太長：前奏縮成 2 小節、拿掉間奏
    if seconds(form) > target_sec * 1.15:
        form[0] = replace(form[0], bars=2)
    if seconds(form) > target_sec * 1.15:
        form = [s for s in form if s.section != "inter"]
    return form


# ---------------------------------------------------------------- 生成設定與結果


@dataclass
class SongSettings:
    top_p: float = 0.95
    drafts: int = 6  # 每個段落生成幾版，挑最好的
    min_pitch: int = 48
    max_pitch: int = 84
    target_sec: float = 200.0
    copy_limit: float = 0.45  # 段落和原曲的相似度到這裡就不要（介面的警告門檻是 0.5）


@dataclass
class GeneratedSong:
    events: list[Event]  # 整首歌的單旋律（tick）
    grid: Grid
    tonality: Tonality
    form: list[tuple[FormSlot, int, int]]  # （段落, 起點 tick, 終點 tick）
    sections: dict[str, list[Event]] = field(default_factory=dict)  # 不重複的段落（從 0 開始）
    checks: dict[str, list[str]] = field(default_factory=dict)  # 段落名稱 → 沒通過的門檻

    @property
    def seconds(self) -> float:
        return self.form[-1][2] * 0.01 if self.form else 0.0


# 16 分、8 分、附點 8 分、4 分、附點 4 分、2 分
_DURATION_STEPS = (1, 2, 3, 4, 6, 8)
MAX_LEAP = 7  # 一般最大跳進（半音）
LEAP = 5  # 這麼大以上算跳進：前後兩個音都要至少 8 分音符，之後要反向級進
BIG_LEAP = 6  # 這麼大以上的跳進，之後只能反向走 2 個半音以內
MAX_SAME_RUN = 3  # 同一個音最多連續幾次（16 分音符時再少一次）
MAX_SIXTEENTH_RUN = 4  # 副歌是 2
MAX_OFFBEAT_RUN = 2  # 落在 16 分反拍（e、a）的起音最多連續幾個
MAX_NOTES_PER_BAR = 10
MAX_TURNS_PER_BAR = 4  # 一小節裡旋律方向轉折最多幾次（再多就像器樂琶音）


def _shift(events: Sequence[Event], ticks: int) -> list[Event]:
    return [Event(e.onset + ticks, e.dur, e.pitch) for e in events]


def _transpose(events: Sequence[Event], semitones: int) -> list[Event]:
    return [Event(e.onset, e.dur, None if e.pitch is None else e.pitch + semitones) for e in events]


def _notes(events: Sequence[Event]) -> list[Event]:
    return [e for e in events if e.pitch is not None]


def to_seconds(events: Sequence[Event]) -> list[Note]:
    return [Note(e.onset * 0.01, (e.onset + e.dur) * 0.01, e.pitch) for e in _notes(events)]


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


# ---------------------------------------------------------------- 取樣時的限制


def _keep(current: set[int], narrowed: set[int]) -> set[int]:
    """限制太多、一個音都不剩時，退回上一層（寧可放寬，也不要卡死）。"""
    return narrowed if narrowed else current


def _same_bar(history: Sequence[Event], onset: int, grid: Grid) -> list[Event]:
    bar = onset // grid.bar
    return [e for e in _notes(history) if e.onset // grid.bar == bar]


def _pitch_filter(
    history: Sequence[Event],
    candidates: frozenset[int],
    dur: int,
    grid: Grid,
    cadence: frozenset[int] | None = None,
    stable: frozenset[int] | None = None,
    onset: int | None = None,
    leaps_per_bar: int = 1,
) -> frozenset[int]:
    """依前面的旋律，刪掉聽起來不像人聲旋律的下一個音。重要性高的限制先套用。

    cadence：句尾音允許的音級；stable：找不到夠近的 cadence 音時，退而求其次的穩定音級。
    onset：這個音的起音（用來檢查同一小節裡的跳進與轉折次數）。
    leaps_per_bar：一小節最多幾次跳進（副歌是 2，讓它有空間跳到高點）。
    """
    prev = _notes(history)[-8:]
    allowed = set(candidates)
    if not prev:
        if cadence is not None:
            allowed = _keep(allowed, {p for p in allowed if p % 12 in cadence})
        return frozenset(allowed)
    last = prev[-1]
    allowed = _keep(allowed, {p for p in allowed if abs(p - last.pitch) <= MAX_LEAP})
    # 跳進要像人聲：前後兩個音都夠長，而且一小節最多 leaps_per_bar 次
    in_bar = _same_bar(prev, onset, grid) if onset is not None else []
    bar_leaps = sum(
        1 for a, b in zip(in_bar, in_bar[1:], strict=False) if abs(b.pitch - a.pitch) >= LEAP
    )
    if dur < 2 * grid.step or last.dur < 2 * grid.step or bar_leaps >= leaps_per_bar:
        allowed = _keep(allowed, {p for p in allowed if abs(p - last.pitch) < LEAP})
    if len(prev) >= 2:
        step = last.pitch - prev[-2].pitch
        if abs(step) >= LEAP:  # 跳進之後：反方向、級進
            reach = 2 if abs(step) >= BIG_LEAP else 3
            allowed = _keep(
                allowed,
                {
                    p
                    for p in allowed
                    if (p - last.pitch) * step < 0 and abs(p - last.pitch) <= reach
                },
            )
    # 一小節裡方向轉折太多次：這一步順著上一步的方向走（或停在原音）
    if len(in_bar) >= 3:
        moves = [b.pitch - a.pitch for a, b in zip(in_bar, in_bar[1:], strict=False)]
        moves = [m for m in moves if m]
        turns = sum(1 for a, b in zip(moves, moves[1:], strict=False) if a * b < 0)
        if turns >= MAX_TURNS_PER_BAR and moves:
            allowed = _keep(allowed, {p for p in allowed if (p - last.pitch) * moves[-1] >= 0})
    run = 0
    for e in reversed(prev):
        if e.pitch != last.pitch:
            break
        run += 1
    limit = MAX_SAME_RUN - (1 if dur <= grid.step else 0)
    stuck = run >= limit
    if stuck:
        allowed = _keep(allowed, allowed - {last.pitch})
    recent = [e.pitch for e in prev[-4:]]
    if len(recent) == 4 and len(set(recent)) <= 2:  # 只在兩個音之間打轉：換第三個音
        allowed = _keep(allowed, allowed - set(recent))
    if cadence is not None:
        # 句尾音：先找靠近前一個音的目標音級，再放寬距離，再換成其他穩定音，絕不大跳
        options = [(cadence, 4), (cadence, MAX_LEAP)]
        if stable:
            options.append((stable, MAX_LEAP))
        pool = allowed | {p for p in candidates if abs(p - last.pitch) <= MAX_LEAP}
        if stuck:  # 句尾音也不能讓同一個音連續太多次
            pool = _keep(pool, pool - {last.pitch})
        for pcs, reach in options:
            near = {p for p in pool if p % 12 in pcs and abs(p - last.pitch) <= reach}
            if near:
                return frozenset(near)
    return frozenset(allowed)


def _onset_filter(
    times: list[int],
    history: Sequence[Event],
    grid: Grid,
    in_phrase: bool,
    cadence_zone: int,
    max_per_bar: int = MAX_NOTES_PER_BAR,
) -> list[int]:
    """刪掉會讓節奏「落拍」或太擠的起音位置。"""
    prev = _notes(history)
    out = times
    eighth = 2 * grid.step

    def offbeat(t: int) -> bool:
        return t % eighth != 0

    if len(prev) >= MAX_OFFBEAT_RUN and all(offbeat(e.onset) for e in prev[-MAX_OFFBEAT_RUN:]):
        out = [t for t in out if not offbeat(t)] or out
    if in_phrase and prev:
        # 樂句中間：休止蓋過第 1、3 拍時，最晚要在那一拍後一個 8 分音符內進來
        end = prev[-1].onset + prev[-1].dur
        half = grid.bar // 2

        def swallows_strong_beat(t: int) -> bool:
            first = -(-end // half) * half
            return any(t - h > eighth for h in range(first, t, half))

        out = [t for t in out if not swallows_strong_beat(t)] or out
    # 一小節最多 max_per_bar 個音：滿了就跳到下一小節
    out = [t for t in out if len(_same_bar(prev, t, grid)) < max_per_bar] or out
    # 句尾音落在 8 分音符的位置（不要在 16 分反拍上收尾）
    return [t for t in out if t < cadence_zone or not offbeat(t)] or out


def _dur_filter(
    durations: Sequence[int], history: Sequence[Event], grid: Grid, max_run: int
) -> list[int]:
    prev = _notes(history)[-max_run:]
    if len(prev) == max_run and all(e.dur <= grid.step for e in prev):
        return [d for d in durations if d > grid.step] or list(durations)
    return list(durations)


@dataclass(frozen=True)
class _Phrase:
    start: int
    end: int
    pitches: frozenset[int]
    cadence: frozenset[int]
    rest_steps: int  # 句尾換氣的休止（16 分音符數）
    zone_beats: float  # 句尾音最早在換氣前幾拍開始
    stable: frozenset[int] = frozenset()  # 句尾找不到夠近的 cadence 音時改用的穩定音級
    max_sixteenth_run: int = MAX_SIXTEENTH_RUN
    max_per_bar: int = MAX_NOTES_PER_BAR
    leaps_per_bar: int = 1
    min_dur_steps: int = 1  # 最短的音（16 分音符為單位）；副歌是 8 分音符
    # 樂句的高點（一個指定的音）：前一個音在它下方 4～7 個半音，跳上去
    peak: Event | None = None


def _sample_phrase(
    sampler: AmtSampler, grid: Grid, ph: _Phrase, copy: Sequence[Event] = ()
) -> list[Event]:
    """在 [start, end) 寫一個樂句：先照抄 copy（已平移好的音），再由模型寫到句尾。

    最後一個音（句尾）的起音落在「句尾區」裡，時值延長到換氣前，音高限制在 cadence 裡。
    保證一定會有句尾音：之前的音都不能長到蓋過句尾區。
    """
    beat = grid.beat
    stop = ph.end - ph.rest_steps * grid.step  # 句尾音在這裡結束，之後是換氣
    min_last = beat
    latest = stop - min_last
    zone = stop - round(ph.zone_beats * beat / grid.step) * grid.step
    zone = min(zone, latest)
    notes: list[Event] = []
    for e in copy:
        if e.onset >= zone:
            break
        sampler.force(e)
        notes.append(e)
    durations = [s * grid.step for s in _DURATION_STEPS if s >= ph.min_dur_steps]
    peak = ph.peak if ph.peak and ph.peak.onset + ph.peak.dur <= latest else None
    if peak and notes and notes[-1].onset >= peak.onset - 2 * grid.step:
        peak = None  # 照抄的開頭已經包含高點
    while True:
        if notes:
            earliest = max(ph.start, sampler.last_note_end)
            gap = int(1.5 * beat)
        else:
            earliest = ph.start
            gap = beat  # 句首最晚在第 2 拍進來
        until = latest
        if peak:
            until = peak.onset - 2 * grid.step  # 高點前一個 8 分音符內不再起新的音
            if max(earliest, sampler.last_note_end) > until:
                e = peak
                sampler.force(e)
                notes.append(e)
                peak = None
                continue
        rule = NoteRule(
            earliest=earliest,
            latest=min(until, earliest + gap),
            grid=grid.step,
            pitches=ph.pitches,
            durations=durations,
        )
        in_phrase = bool(notes)
        target = peak

        def onset_rule(times: list[int], in_phrase=in_phrase) -> list[int]:
            return _onset_filter(times, sampler.events, grid, in_phrase, zone, ph.max_per_bar)

        def dur_rule(onset: int, target=target) -> list[int]:
            if onset >= zone:
                return [stop - onset]
            end = target.onset if target else latest
            fits = [d for d in durations if onset + d <= end]
            if target and onset >= target.onset - beat:  # 跳上高點前的音至少 8 分音符
                fits = [d for d in fits if d >= 2 * grid.step] or fits
            return _dur_filter(fits, sampler.events, grid, ph.max_sixteenth_run)

        def pitch_rule(onset: int, dur: int, target=target) -> frozenset[int]:
            cadence = ph.cadence if onset >= zone else None
            if target and onset >= target.onset - beat:
                # 高點前的一個音：在高點下方 4～7 個半音，準備跳上去
                below = {p for p in ph.pitches if 4 <= target.pitch - p <= MAX_LEAP}
                return frozenset(below) or ph.pitches
            return _pitch_filter(
                sampler.events,
                ph.pitches,
                dur,
                grid,
                cadence,
                ph.stable or None,
                onset,
                ph.leaps_per_bar,
            )

        e = sampler.sample_note(
            rule, pitch_rule=pitch_rule, dur_rule=dur_rule, onset_rule=onset_rule
        )
        if e is None:
            if peak:  # 高點前已經放不下音：直接放高點
                e = peak
                sampler.force(e)
                notes.append(e)
                peak = None
                continue
            break
        notes.append(e)
        if e.onset >= zone:
            break
    return notes


# ---------------------------------------------------------------- 挑選用的評分


def _bar_shapes(events: Sequence[Event], grid: Grid) -> list[tuple]:
    """每小節的「形狀」：相對該小節第一個音的起音與音程。

    以第一個音為基準，所以移調、或整句提早／延後幾個 16 分音符的照抄也認得出來。
    """
    bars: dict[int, list[Event]] = {}
    for e in _notes(events):
        bars.setdefault(e.onset // grid.bar, []).append(e)
    shapes = []
    for notes in bars.values():
        if len(notes) < 2:
            continue
        t0, p0 = notes[0].onset, notes[0].pitch
        shapes.append(tuple(((e.onset - t0) // grid.step, e.pitch - p0) for e in notes))
    return shapes


def novelty(events: Sequence[Event], earlier: Sequence[Sequence[Event]], grid: Grid) -> float:
    """1 = 每一小節都是新的；0 = 每一小節都和之前的段落一樣（可以移調、錯開幾個 16 分）。"""
    mine = _bar_shapes(events, grid)
    if not mine:
        return 1.0
    seen = {shape for old in earlier for shape in _bar_shapes(old, grid)}
    return 1.0 - sum(1 for shape in mine if shape in seen) / len(mine)


def _phrases(events: Sequence[Event], plan: SectionPlan, grid: Grid) -> list[list[Event]]:
    length = plan.phrase_bars * grid.bar
    return [
        [e for e in _notes(events) if i * length <= e.onset < (i + 1) * length]
        for i in range(len(plan.phrases))
    ]


def _inner_contrast(events: Sequence[Event], plan: SectionPlan, grid: Grid) -> float:
    """段落裡「不同字母」的樂句（例如 aaba 的 b）要和前面的樂句不一樣。"""
    phrases = _phrases(events, plan, grid)
    scores = []
    for i, letter in enumerate(plan.phrases):
        if letter in plan.phrases[:i]:
            continue  # 照抄開頭的樂句本來就該一樣
        earlier = [p for j, p in enumerate(phrases[:i]) if plan.phrases[j] != letter]
        if earlier:
            scores.append(novelty(phrases[i], earlier, grid))
    return min(scores, default=1.0)


def _ramp(value: float, bad: float, good: float) -> float:
    """value 在 bad 那一側 0 分、到 good 1 分，中間線性（bad > good 代表越小越好）。"""
    if bad == good:
        return 1.0 if value >= good else 0.0
    return max(0.0, min(1.0, (value - bad) / (good - bad)))


def _coverage(notes: Sequence[Event], grid: Grid, bars: int) -> float:
    """每 2 小節裡，有音在響的時間比例的最小值（找出「幾乎空掉」的地方）。"""
    worst = 1.0
    window = 2 * grid.bar
    for b in range(0, bars - 1, 2):
        lo, hi = b * grid.bar, b * grid.bar + window
        sounding = sum(max(0, min(e.onset + e.dur, hi) - max(e.onset, lo)) for e in notes)
        worst = min(worst, sounding / window)
    return worst


def section_metrics(events: Sequence[Event], grid: Grid, plan: SectionPlan) -> dict[str, float]:
    """段落的各項分數（0～1）。門檻來自審查意見（製作人、旋律寫作、聽眾角度）。"""
    notes = _notes(events)
    bars = plan.bars
    if len(notes) < bars * 2:
        return {"notes": 0.0}
    chorus = plan.key == "chorus"
    pitches = [e.pitch for e in notes]
    steps = [b - a for a, b in zip(pitches, pitches[1:], strict=False)]
    repeated = sum(1 for s in steps if s == 0) / len(steps)
    stepwise = sum(1 for s in steps if 0 < abs(s) <= 2) / len(steps)
    sixteenths = sum(1 for e in notes if e.dur <= grid.step) / len(notes)
    offbeats = sum(1 for e in notes if e.onset % (2 * grid.step)) / len(notes)
    half = grid.bar // 2
    anchored = 0
    for b in range(bars * 2):
        t = b * half
        if any(e.onset <= t < e.onset + e.dur or 0 <= e.onset - t <= 2 * grid.step for e in notes):
            anchored += 1
    leaps = [i for i, s in enumerate(steps) if abs(s) >= LEAP and i + 1 < len(steps)]
    recovered = sum(
        1
        for i in leaps
        if steps[i] * steps[i + 1] < 0
        and abs(steps[i + 1]) <= (2 if abs(steps[i]) >= BIG_LEAP else 3)
    )
    phrase_pitch_counts = [len({e.pitch for e in p}) for p in _phrases(events, plan, grid) if p]
    per_bar = len(notes) / bars
    sixteenth_cap = 0.35 if chorus else 0.45
    metrics = {
        "variety": _ramp(len(set(pitches)), 3, 5),
        "range": _ramp(max(pitches) - min(pitches), 4, 7 if chorus else 5),
        "phrase_variety": _ramp(min(phrase_pitch_counts, default=0), 2, 4),
        "repeats": _ramp(repeated, 0.45, 0.30),
        "stepwise": _ramp(stepwise, 0.25, 0.40),
        "sixteenths": _ramp(sixteenths, sixteenth_cap + 0.2, sixteenth_cap),
        "offbeats": _ramp(offbeats, 0.55, 0.40),
        "anchored": _ramp(anchored / (bars * 2), 0.5, 0.8),
        "leaps": _ramp(recovered / len(leaps), 0.3, 0.7) if leaps else 1.0,
        "density": _ramp(per_bar, *((2.5, 4.0) if plan.key == "verse" else (1.5, 3.0)))
        * _ramp(per_bar, 9.0 if chorus else 9.5, 6.5 if chorus else 7.0),
        "coverage": _ramp(_coverage(notes, grid, bars), 0.2, 0.4),
        "contrast": _ramp(_inner_contrast(events, plan, grid), 0.2, 0.6),
    }
    if chorus:  # 副歌要有長音：1 拍以上的音至少占三成時間
        long_time = sum(e.dur for e in notes if e.dur >= grid.beat)
        metrics["long_notes"] = _ramp(long_time / (bars * grid.bar), 0.15, 0.30)
    return metrics


def section_score(events: Sequence[Event], grid: Grid, plan: SectionPlan) -> float:
    """各項分數的幾何平均：任何一項很差，總分就低（不會被其他項目救回來）。"""
    m = section_metrics(events, grid, plan)
    product = 1.0
    for v in m.values():
        product *= 0.05 + 0.95 * v
    return product ** (1 / len(m))


def _mean_pitch(events: Sequence[Event]) -> float:
    pitches = [e.pitch for e in _notes(events)]
    return statistics.mean(pitches) if pitches else 0.0


def _peak(events: Sequence[Event]) -> int:
    return max((e.pitch for e in _notes(events)), default=0)


def chorus_lift(
    chorus: Sequence[Event],
    verse: Sequence[Event],
    grid: Grid,
    pre: Sequence[Event] = (),
) -> float:
    """副歌要是全曲的高潮：比主歌高、比導歌高，最高音落在強拍而且是長音，音不比主歌密。"""
    mean_lift = _mean_pitch(chorus) - _mean_pitch(verse)
    top = _peak(chorus)
    score = (
        _ramp(mean_lift, 0.0, 3.0)
        * _ramp(mean_lift, 10.0, 8.0)  # 也不要一下子跳太遠
        * _ramp(top - _peak(verse), -1.0, 2.0)
    )
    if pre:
        score *= _ramp(top - _peak(pre), -1.0, 1.0) * _ramp(
            _mean_pitch(chorus) - _mean_pitch(pre), -1.0, 2.0
        )
    peaks = [e for e in _notes(chorus) if e.pitch == top]
    if any(e.dur >= grid.beat and e.onset % (2 * grid.beat) == 0 for e in peaks):
        held = 1.0  # 第 1 或第 3 拍、至少 1 拍
    elif any(e.dur >= grid.beat and e.onset % grid.beat == 0 for e in peaks):
        held = 0.8
    else:
        held = 0.5
    verse_density = len(_notes(verse)) / VERSE.bars
    chorus_density = len(_notes(chorus)) / CHORUS.bars
    calmer = _ramp(0.85 * verse_density - chorus_density, -2.0, 0.0)
    return score * held * (0.4 + 0.6 * calmer)


# ---------------------------------------------------------------- 硬性門檻


def _rhythms(events: Sequence[Event], grid: Grid) -> list[tuple[int, ...]]:
    """每小節的節奏型：小節裡每個音的起音位置（16 分音符為單位）。"""
    bars: dict[int, list[int]] = {}
    for e in _notes(events):
        bars.setdefault(e.onset // grid.bar, []).append((e.onset % grid.bar) // grid.step)
    return [tuple(v) for v in bars.values()]


def rhythm_overlap(events: Sequence[Event], other: Sequence[Event], grid: Grid) -> float:
    """events 有幾成的小節，節奏型和 other 某一小節完全一樣。"""
    mine = _rhythms(events, grid)
    seen = set(_rhythms(other, grid))
    return sum(1 for r in mine if r in seen) / len(mine) if mine else 0.0


def _grams(events: Sequence[Event], grid: Grid, n: int = 4) -> list[tuple]:
    notes = _notes(events)
    return [
        (
            tuple(e.pitch for e in notes[i : i + n]),
            tuple(
                (b.onset - a.onset) // grid.step
                for a, b in zip(notes[i : i + n], notes[i + 1 : i + n], strict=False)
            ),
        )
        for i in range(len(notes) - n + 1)
    ]


def phrase_overlap(events: Sequence[Event], other: Sequence[Event], grid: Grid) -> float:
    """events 裡連續 4 個音（音高和間隔都一樣）出現在 other 的比例。"""
    mine = _grams(events, grid)
    seen = set(_grams(other, grid))
    return sum(1 for g in mine if g in seen) / len(mine) if mine else 0.0


CHORUS_DENSITY = 0.85  # 副歌每小節的音數最多是主歌的幾倍


def chorus_fails(
    chorus: Sequence[Event], verse: Sequence[Event], pre: Sequence[Event], grid: Grid
) -> list[str]:
    """副歌必須通過的門檻（審查意見：副歌要是全曲的高潮，而且要有記憶點）。"""
    notes = _notes(chorus)
    if not notes:
        return ["沒有音"]
    fails = []
    mean, top = _mean_pitch(chorus), _peak(chorus)
    if mean < _mean_pitch(verse) + 3 or (pre and mean < _mean_pitch(pre) + 2):
        fails.append("音區沒有比主歌、導歌高")
    if top < _peak(verse) + 3 or (pre and top < _peak(pre) + 2):
        fails.append("最高音沒有比主歌、導歌高")
    pitches = [e.pitch for e in notes]
    if max(pitches) - min(pitches) < 7 or len(set(pitches)) < 5:
        fails.append("音域太窄")
    if not any(
        e.pitch == top and e.dur >= grid.beat and e.onset % (2 * grid.beat) == 0 for e in notes
    ):
        fails.append("最高音沒有落在第 1、3 拍的長音")
    if not any(
        b.pitch - a.pitch >= 4 and b.dur >= grid.beat and b.pitch >= top - 2
        for a, b in zip(notes, notes[1:], strict=False)
    ):
        fails.append("沒有跳上高點的長音")
    if len(notes) / CHORUS.bars > CHORUS_DENSITY * len(_notes(verse)) / VERSE.bars:
        fails.append("音比主歌密")
    if sum(e.dur for e in notes if e.dur >= grid.beat) < 0.3 * CHORUS.bars * grid.bar:
        fails.append("長音太少")
    if sum(1 for e in notes if e.dur <= grid.step) > 0.3 * len(notes):
        fails.append("16 分音符太多")
    if rhythm_overlap(chorus, verse, grid) > 0.5:
        fails.append("節奏型和主歌一樣")
    return fails


def section_fails(
    events: Sequence[Event],
    plan: SectionPlan,
    grid: Grid,
    verse: Sequence[Event] = (),
    pre: Sequence[Event] = (),
    chorus: Sequence[Event] = (),
) -> list[str]:
    """段落必須通過的門檻；回傳沒通過的項目（空的就是全部通過）。"""
    if not _notes(events):
        return ["沒有音"]
    fails = []
    if _inner_contrast(events, plan, grid) < 0.5:
        fails.append("段內不同的樂句聽起來一樣")
    counts: dict[tuple, int] = {}
    for r in _rhythms(events, grid):
        counts[r] = counts.get(r, 0) + 1
    if max(counts.values()) > max(2, 3 * plan.bars // 8):
        fails.append("同一個節奏型用太多次")
    if plan.key == "pre" and verse:
        if rhythm_overlap(events, verse, grid) > 0.5:
            fails.append("節奏型和主歌一樣")
        if phrase_overlap(events, verse, grid) >= 0.4:
            fails.append("重複主歌的句子")
    if plan.key == "bridge" and chorus:
        if phrase_overlap(events, chorus, grid) >= 0.4 or novelty(events, [chorus], grid) < 0.5:
            fails.append("重複副歌的句子")
    if plan.key == "chorus" and verse:
        fails += chorus_fails(events, verse, pre, grid)
    return fails


# ---------------------------------------------------------------- 和原曲比較


class CopyCheck:
    """檢查一段旋律和原曲像不像。兩種檢查：

    1. cardinality 相似度（和介面上顯示的一樣），看 8 秒窗口裡有多少音對得上。
    2. 連續 5 個音的音程序列和原曲某處相同、節奏也相近（每個間隔差 1 個 16 分音符以內）。
       窗口相似度會被前後不同的音稀釋，抓不到「一小句照抄」，所以另外檢查。
       只算至少有 3 個不同音高的句子（同音反覆、兩音來回到處都有，不算抄）。
    """

    N = 5

    def __init__(self, references: Mapping[str, Sequence[Note]], grid: Grid):
        from melody_gen.similarity import compare

        self._compare = compare
        self.references = references
        self.grid = grid
        self._index: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for notes in references.values():
            for key, iois in self._grams(
                [(round(n.start * 100), n.pitch) for n in sorted(notes, key=lambda n: n.start)]
            ):
                self._index.setdefault(key, []).append(iois)

    def _grams(self, onsets_pitches: Sequence[tuple[int, int]]):
        step = self.grid.step
        for i in range(len(onsets_pitches) - self.N + 1):
            window = onsets_pitches[i : i + self.N]
            pitches = [p for _, p in window]
            if len(set(pitches)) < 3:
                continue
            intervals = tuple(b - a for a, b in zip(pitches, pitches[1:], strict=False))
            iois = tuple(
                round((b - a) / step) for (a, _), (b, _) in zip(window, window[1:], strict=False)
            )
            yield intervals, iois

    def phrase_copies(self, events: Sequence[Event]) -> int:
        hits = 0
        for key, iois in self._grams([(e.onset, e.pitch) for e in _notes(events)]):
            for ref in self._index.get(key, ()):
                if all(abs(a - b) <= 1 for a, b in zip(iois, ref, strict=True)):
                    hits += 1
                    break
        return hits

    def similarity(self, events: Sequence[Event]) -> float:
        results = self._compare(to_seconds(events), self.references)
        return max((r.score for r in results), default=0.0)

    def penalty(self, events: Sequence[Event], limit: float) -> float:
        """1 = 沒問題；越像原曲越接近 0。"""
        factor = 0.35 ** self.phrase_copies(events)
        sim = self.similarity(events)
        if sim >= limit:
            factor *= 0.02
        else:
            factor *= 0.5 + 0.5 * _ramp(sim, limit, limit - 0.15)
        return max(factor, 0.001)


# ---------------------------------------------------------------- 寫一段


@dataclass(frozen=True)
class _Draft:
    events: list[Event]
    score: float
    fails: tuple[str, ...] = ()


VOCAL_TOP = 79  # G5：含最後升調，旋律不超過這裡
FINAL_LIFT = 2  # 最後的副歌升幾個半音
DEFAULT_HEADROOM = 5  # 不知道原曲全曲音域時：副歌最高比種子高幾個半音


@dataclass(frozen=True)
class Voice:
    """旋律的音域，由上往下規劃：最後的副歌碰到 top，副歌低 2 個半音，導歌、主歌再低。"""

    low: int
    top: int

    @property
    def chorus_top(self) -> int:
        return self.top - FINAL_LIFT

    @property
    def pre_top(self) -> int:
        return self.chorus_top - 3

    @property
    def verse_top(self) -> int:
        return self.chorus_top - 5


def _percentile(values: Sequence[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[int(q * (len(ordered) - 1))]


def voice_for(
    seed_pitches: Sequence[int], settings: SongSettings, headroom: int | None = None
) -> Voice:
    """依種子規劃音域。

    headroom 是原曲整首旋律的高音（第 98 百分位）比種子片段高幾個半音：種子常常是主歌，
    只看種子會把副歌壓得太低。副歌最高音 = 種子高音 + headroom（3～9），全曲最高 G5。
    用百分位，避免轉譜的八度誤判把範圍撐大。
    """
    hi_seed = _percentile(seed_pitches, 0.95)
    lo_seed = _percentile(seed_pitches, 0.05)
    room = DEFAULT_HEADROOM if headroom is None else max(3, min(9, headroom))
    top = min(hi_seed + room + FINAL_LIFT, VOCAL_TOP, settings.max_pitch)
    low = max(lo_seed - 2, top - 19, settings.min_pitch)
    return Voice(low, top)


GOOD_ENOUGH = 0.55  # 段落分數到這裡、而且門檻都過了，就不用再多生成


def _band(
    tonality: Tonality, center: int, band: tuple[int, int], voice: Voice, top: int
) -> frozenset[int]:
    """center + band 的音區，限制在 voice.low～top 之間。"""
    lo = max(voice.low, center + band[0])
    hi = min(top, center + band[1])
    if hi - lo < 7:  # 音區被上下限壓得太窄：往有空間的那一側放寬
        lo, hi = max(voice.low, hi - 9), min(top, lo + 9)
    pcs = tonality.scale_pcs()
    return frozenset(p for p in range(lo, hi + 1) if p % 12 in pcs)


def generate_section(
    sampler: AmtSampler,
    plan: SectionPlan,
    context: list[Event],
    context_end: int,
    grid: Grid,
    tonality: Tonality,
    pitches: frozenset[int],
    rng: random.Random,
    max_per_bar: int = MAX_NOTES_PER_BAR,
    peaks: Mapping[str, int] | None = None,
) -> list[Event]:
    """用 sampler 接在 context 後面寫一段（回傳從 0 開始的音）。

    重複的樂句（同一個字母）照抄第一次的開頭；第三次出現只抄半小節，讓段落的結尾有變化。
    peaks：樂句字母 → 高點音高。這個字母第一次出現時，在第 3 拍或第 2 小節第 1 拍
    從下方 4～7 個半音跳上這個音、撐 1～2 拍（副歌的記憶點）。
    """
    sampler.start(context)
    phrase_len = plan.phrase_bars * grid.bar
    out: list[Event] = []
    first_of: dict[str, tuple[int, list[Event]]] = {}
    chorus = plan.key == "chorus"
    stable = tonality.degree_pcs((1, 3, 5))
    for i, letter in enumerate(plan.phrases):
        start = context_end + i * phrase_len
        last = i == len(plan.phrases) - 1
        if last and plan.key == "pre":
            rest = rng.choice((6, 8))  # 進副歌前多一點空間
        elif last and plan.key == "bridge":
            rest = rng.choice((8, 12))  # 最後的副歌升調前留白
        elif last or i % 2 == 1:
            rest = rng.choice((4, 6))
        else:
            rest = rng.choice((2, 4))
        ph = _Phrase(
            start=start,
            end=start + phrase_len,
            pitches=pitches,
            cadence=tonality.degree_pcs(plan.endings[i]),
            rest_steps=rest,
            zone_beats=rng.choice((1.0, 1.5, 2.0)),
            stable=stable,
            max_sixteenth_run=2 if chorus else MAX_SIXTEENTH_RUN,
            max_per_bar=max_per_bar,
            leaps_per_bar=2 if chorus else 1,
            min_dur_steps=2 if chorus else 1,
        )
        if peaks and letter in peaks and letter not in first_of:
            at_beats, held = rng.choice(((2, 2), (4, 1), (2, 1)))
            peak = Event(start + at_beats * grid.beat, held * grid.beat, peaks[letter])
            ph = replace(ph, peak=peak)
        copy: list[Event] = []
        if letter in first_of:
            src_start, src_notes = first_of[letter]
            copy = _shift(src_notes, start - src_start)
            if plan.phrases[:i].count(letter) >= 2:
                copy = [e for e in copy if e.onset < start + grid.bar // 2]
        notes = _sample_phrase(sampler, grid, ph, copy)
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
    pitches: frozenset[int],
    settings: SongSettings,
    rng: random.Random,
    accept: Callable[[list[Event]], float] | None = None,
    avoid: Sequence[Sequence[Event]] = (),
    copycheck: CopyCheck | None = None,
    gate: Callable[[list[Event]], list[str]] | None = None,
    max_per_bar: int = MAX_NOTES_PER_BAR,
    peaks: Mapping[str, int] | None = None,
) -> _Draft:
    """同一段先生成 settings.drafts 版，挑分數最高的。

    accept 可以再乘上額外的分數（例如副歌的抬升）；avoid 是之前的段落：小節照抄的版本
    會被重扣；copycheck 檢查和原曲像不像，太像的版本幾乎不會被選；gate 回傳沒通過的
    硬性門檻，每少過一項分數就打很大的折扣。最好的版本分數不夠或門檻沒全過，就再多
    生成，最多到 4 倍。回傳的 _Draft.fails 是最後仍沒通過的門檻。
    """
    context, context_end = _context(history, grid, room_events=plan.bars * 14)
    best: _Draft | None = None
    tries = 0
    while tries < settings.drafts or (
        (best.score < GOOD_ENOUGH or best.fails) and tries < 4 * settings.drafts
    ):
        tries += 1
        events = generate_section(
            sampler, plan, context, context_end, grid, tonality, pitches, rng, max_per_bar, peaks
        )
        score = section_score(events, grid, plan)
        if avoid:
            score *= 0.1 + 0.9 * novelty(events, avoid, grid)
        if accept is not None:
            score *= accept(events)
        fails = tuple(gate(events)) if gate is not None else ()
        score *= 0.25 ** len(fails)
        if copycheck is not None and score > (best.score if best else 0.0):
            score *= copycheck.penalty(events, settings.copy_limit)
        if best is None or score > best.score:
            best = _Draft(events, score, fails)
    log.info(
        "%s：%d 版裡挑出分數 %.2f%s",
        plan.name,
        tries,
        best.score,
        f"（沒過：{'、'.join(best.fails)}）" if best.fails else "",
    )
    return best


def _rewrite(
    sampler: AmtSampler,
    source: Sequence[Event],
    offset: int,
    plan: SectionPlan,
    grid: Grid,
    pitches: frozenset[int],
    stable: frozenset[int],
) -> list[Event]:
    """節奏照舊，只保留第一小節（動機）和每句的句尾音，其他音由模型重選音高。

    用在主歌 2：聽起來是同一段主歌的第二段歌詞，但旋律有新的走向，不是原樣重播。
    """
    phrase_len = plan.phrase_bars * grid.bar
    notes = _notes(source)
    ends = set()
    for i in range(len(plan.phrases)):
        in_phrase = [e for e in notes if i * phrase_len <= e.onset < (i + 1) * phrase_len]
        if in_phrase:
            ends.add(in_phrase[-1].onset)
    out: list[Event] = []
    for e in notes:
        moved = Event(e.onset + offset, e.dur, e.pitch)
        if e.onset < grid.bar:
            sampler.force(moved)
            out.append(moved)
            continue
        cadence = frozenset({e.pitch % 12}) if e.onset in ends else None
        allowed = _pitch_filter(sampler.events, pitches, e.dur, grid, cadence, stable, moved.onset)
        if cadence is None:
            allowed = (allowed - {e.pitch}) or allowed
        pitch = sampler.resample_pitch(moved.onset, moved.dur, allowed)
        out.append(Event(moved.onset, moved.dur, pitch))
    return _shift(out, -offset)


def _land_on(body: list[Event], pcs: frozenset[int], end_tick: int, high: int) -> list[Event]:
    """最後一個音改成 pcs 裡最近的音（不超過 high），延長到 end_tick。"""
    if not body:
        return body
    last = body[-1]
    candidates = [p for p in range(last.pitch - 6, last.pitch + 7) if p % 12 in pcs and p <= high]
    pitch = min(candidates, key=lambda p: abs(p - last.pitch)) if candidates else last.pitch
    body = list(body)
    body[-1] = Event(last.onset, max(last.dur, end_tick - last.onset), pitch)
    return body


def generate_song(
    model,
    seeds: Sequence[QuantizedSeed],
    tonality: Tonality,
    settings: SongSettings | None = None,
    seed: int = 0,
    progress: Callable[[float, str], None] | None = None,
    references: Mapping[str, Sequence[Note]] | None = None,
    headroom: int | None = None,
) -> GeneratedSong:
    """從量化好的種子生成一首歌的旋律。

    seeds 必須用同一個 grid、已經移到同一個調。references 是原曲的完整旋律（已量化到
    同一個 grid 的秒數），用來淘汰和原曲太像的段落。headroom 見 voice_for。
    """
    settings = settings or SongSettings()
    grid = seeds[0].grid
    rng = random.Random(seed)
    sampler = AmtSampler(model, seed=seed, top_p=settings.top_p)
    seed_events = [s.events for s in seeds if s.events]
    seed_pitches = [e.pitch for s in seed_events for e in _notes(s)]
    center = round(statistics.median(seed_pitches))
    voice = voice_for(seed_pitches, settings, headroom)
    stable = tonality.degree_pcs((1, 3, 5))

    def seed_for(i: int) -> list[Event]:
        return seed_events[i % len(seed_events)]

    def report(frac: float, msg: str) -> None:
        if progress:
            progress(frac, msg)

    copycheck = CopyCheck(references, grid) if references else None
    common = dict(settings=settings, rng=rng, copycheck=copycheck)
    sections: dict[str, list[Event]] = {}
    checks: dict[str, list[str]] = {}

    def keep(plan: SectionPlan, draft: _Draft) -> list[Event]:
        sections[plan.key] = draft.events
        if draft.fails:
            checks[plan.name] = list(draft.fails)
        return draft.events

    report(0.0, "寫主歌")
    # 音域由上往下規劃：主歌最高、導歌最高都壓在副歌最高音底下，把高音留給副歌
    verse_pitches = _band(tonality, center, VERSE.band, voice, voice.verse_top)
    verse = keep(
        VERSE,
        _best_section(
            sampler, VERSE, [seed_for(0)], grid, tonality, verse_pitches,
            gate=lambda ev: section_fails(ev, VERSE, grid), **common,
        ),
    )  # fmt: skip
    report(0.25, "寫導歌")
    pre_pitches = _band(tonality, round(_mean_pitch(verse)) + 1, PRE.band, voice, voice.pre_top)
    pre = keep(
        PRE,
        _best_section(
            sampler, PRE, [seed_for(0), verse], grid, tonality, pre_pitches,
            avoid=[verse], gate=lambda ev: section_fails(ev, PRE, grid, verse=verse), **common,
        ),
    )  # fmt: skip
    report(0.45, "寫副歌")
    # 副歌：b 句跳上副歌最高的高點，a 句的高點低一點（留給 b 句超越）。高點用 1、2、3、5、6 級
    # （4、7 級撐長音不穩）。音區從高點往下至少 9 個半音，讓前面有跳上去的空間；
    # 「整體比主歌高」交給門檻檢查（平均音高至少高 3 個半音）。
    scale = tonality.scale_pcs()
    hooks = tonality.degree_pcs((1, 2, 3, 5, 6))
    peak_b = max(
        (p for p in range(voice.low, voice.chorus_top + 1) if p % 12 in hooks and p % 12 in scale),
        default=voice.chorus_top,
    )
    chorus_low = max(voice.low, min(round(_mean_pitch(verse)) + 2, peak_b - 9))
    chorus_pitches = frozenset(p for p in range(chorus_low, peak_b + 1) if p % 12 in scale)
    lower = [p for p in chorus_pitches if p % 12 in stable | hooks and p <= peak_b - 2]
    peaks = {"b": peak_b, "a": max(lower)} if lower else {"b": peak_b}
    verse_density = len(_notes(verse)) / VERSE.bars
    chorus = keep(
        CHORUS,
        _best_section(
            sampler, CHORUS, [seed_for(1), verse, pre], grid, tonality, chorus_pitches,
            accept=lambda ev: chorus_lift(ev, verse, grid, pre), avoid=[verse, pre],
            gate=lambda ev: section_fails(ev, CHORUS, grid, verse=verse, pre=pre),
            max_per_bar=max(3, round(CHORUS_DENSITY * verse_density) + 1), peaks=peaks,
            **common,
        ),
    )  # fmt: skip
    report(0.7, "寫橋段")

    def bridge_contrast(ev: list[Event]) -> float:
        # 橋段和副歌要聽得出不同：音區或疏密至少一項明顯不同
        pitch_gap = abs(_mean_pitch(ev) - _mean_pitch(chorus))
        density_gap = abs(len(_notes(ev)) - len(_notes(chorus))) / max(1, len(_notes(chorus)))
        return max(_ramp(pitch_gap, 0.5, 2.5), _ramp(density_gap, 0.05, 0.25))

    keep(
        BRIDGE,
        _best_section(
            sampler, BRIDGE, [seed_for(2), chorus], grid, tonality,
            _band(tonality, center, BRIDGE.band, voice, voice.pre_top),
            accept=bridge_contrast, avoid=[verse, pre, chorus],
            gate=lambda ev: section_fails(ev, BRIDGE, grid, chorus=chorus), **common,
        ),
    )  # fmt: skip

    report(0.9, "排成整首歌")
    form = song_form(grid.bar * 0.01, settings.target_sec)
    # 最後的副歌升調：升了之後也不能超過音域上限
    lift = next((k for k in (FINAL_LIFT, 1) if _peak(chorus) + k <= voice.top), 0)
    form = [
        replace(s, transpose=lift) if s.variant == "final" or s.section in ("tag", "outro") else s
        for s in form
    ]
    events: list[Event] = []
    slots: list[tuple[FormSlot, int, int]] = []
    cursor = 0
    chorus_phrase = CHORUS.phrase_bars * grid.bar
    rewrites: dict[str, list[Event]] = {}
    for slot in form:
        length = slot.length_bars() * grid.bar
        body: list[Event] = []
        if slot.section in PLANS:
            source = sections[slot.section]
            if slot.variant == "v2":
                key = f"{slot.section}:{slot.label}"
                if key not in rewrites:
                    rewrites[key] = _best_rewrite(
                        sampler, source, [seed_for(0), source], grid, tonality, verse_pitches,
                        stable, settings, copycheck,
                    )  # fmt: skip
                body = rewrites[key]
            else:
                body = list(source)
        elif slot.section == "tag":
            # 尾句：再唱一次副歌的最後一句，這次才真正收在主音長音（延到尾奏）
            body = [e for e in chorus if e.onset >= CHORUS.bars * grid.bar - chorus_phrase]
            body = _shift(body, -(CHORUS.bars * grid.bar - chorus_phrase))
        if slot.transpose:
            body = _transpose(body, slot.transpose)
        key_now = tonality.shifted(slot.transpose)
        if slot.variant == "final":
            # 最後的副歌先停在三級或五級，把「解決」留給尾句
            body = _land_on(body, key_now.degree_pcs((3, 5)), length - grid.beat, voice.top)
        if slot.section == "tag":
            outro = FRAME_BARS["outro"] * grid.bar
            body = _land_on(body, key_now.degree_pcs((1,)), length + outro - grid.beat, voice.top)
        events.extend(_shift(body, cursor))
        slots.append((slot, cursor, cursor + length))
        cursor += length
    report(1.0, "完成")
    return GeneratedSong(events, grid, tonality, slots, sections, checks)


def _best_rewrite(
    sampler: AmtSampler,
    source: Sequence[Event],
    history: Sequence[list[Event]],
    grid: Grid,
    tonality: Tonality,
    pitches: frozenset[int],
    stable: frozenset[int],
    settings: SongSettings,
    copycheck: CopyCheck | None,
    tries: int = 4,
) -> list[Event]:
    """改寫幾次，挑分數最高、又不像原曲的版本。"""
    context, context_end = _context(history, grid, len(source) + 8)
    best: _Draft | None = None
    for _ in range(tries):
        sampler.start(context)
        events = _rewrite(sampler, source, context_end, VERSE, grid, pitches, stable)
        score = section_score(events, grid, VERSE)
        if copycheck is not None:
            score *= copycheck.penalty(events, settings.copy_limit)
        if best is None or score > best.score:
            best = _Draft(events, score)
    return best.events
