"""節拍：估計速度與拍點、決定小節的第一拍，把旋律量化到 16 分音符格線。

AMT 的時間單位是 10 毫秒。速度選成 1500/k BPM（k 為整數）時，16 分音符剛好是 k 個
tick，格線上的每個位置都能精確表示，生成時就能把起音限制在格線上。
任何原曲速度都能找到誤差 4.5% 以內的 k（慢歌更準），例如 76 BPM → k=20（75 BPM）。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from melody_gen.midi_utils import Note
from melody_gen.sampler import Event

log = logging.getLogger(__name__)

# 拍點的倍速、半速誤判很常見（librosa 常把 70 BPM 的慢歌抓成 140）。先把速度折到
# 100～200 BPM，再看旋律決定要不要用一半的速度：見 choose_tempo_octave。
FAST_MIN, FAST_MAX = 100.0, 200.0
SLOW_MIN = 56.0
# 用慢的速度時，比 0.75 個 16 分音符還短的音超過這個比例，就代表格線太粗、要用快的速度
TOO_FAST_RATIO = 0.15
STEPS_PER_BEAT = 4  # 16 分音符
BEATS_PER_BAR = 4  # 只支援 4/4
STEPS_PER_BAR = STEPS_PER_BEAT * BEATS_PER_BAR


@dataclass(frozen=True)
class Grid:
    """step：16 分音符的 tick 數；bpm = 1500 / step。"""

    step: int

    @property
    def bpm(self) -> float:
        return 1500.0 / self.step

    @property
    def beat(self) -> int:
        return self.step * STEPS_PER_BEAT

    @property
    def bar(self) -> int:
        return self.step * STEPS_PER_BAR

    @property
    def sec_per_tick(self) -> float:
        return 0.01


def grid_for_bpm(bpm: float) -> Grid:
    """選一個 16 分音符剛好是整數 tick 的速度，離 bpm 最近（bpm 應該已經選好倍速）。"""
    if not math.isfinite(bpm) or bpm <= 0:
        bpm = 100.0
    return Grid(max(8, min(27, round(1500.0 / bpm))))


def _bpm(beats: np.ndarray) -> float:
    return 60.0 / float(np.median(np.diff(beats)))


def _to_fast(beats: np.ndarray) -> np.ndarray:
    """把拍點調到 100～200 BPM：太疏就在中間補一拍，太密就隔一個取一個。"""
    for _ in range(4):
        if len(beats) < 4:
            break
        bpm = _bpm(beats)
        if bpm < FAST_MIN:
            mids = (beats[:-1] + beats[1:]) / 2
            beats = np.sort(np.concatenate([beats, mids]))
        elif bpm >= FAST_MAX:
            beats = beats[::2]
        else:
            break
    return beats


def _onset_alignment(beats: np.ndarray, notes: Sequence[Note]) -> float:
    """起音落在拍點附近（±8% 拍長）的權重總和；長音權重較高。"""
    if len(beats) < 2 or not notes:
        return 0.0
    period = float(np.median(np.diff(beats)))
    starts = np.array([n.start for n in notes])
    weights = np.array([min(n.end - n.start, 1.0) + 0.2 for n in notes])
    idx = np.clip(np.searchsorted(beats, starts), 1, len(beats) - 1)
    nearest = np.minimum(np.abs(starts - beats[idx - 1]), np.abs(starts - beats[idx]))
    return float(weights[nearest <= 0.08 * period].sum())


def choose_tempo_octave(beats: np.ndarray, notes: Sequence[Note]) -> np.ndarray:
    """決定用快的還是慢的（一半）速度，回傳對應的拍點。

    單看拍點分不出倍速，所以看旋律：預設用慢的速度（流行歌的慢歌很多，而且一小節比較長、
    樂句比較自然）；但如果慢速下有很多音比 16 分音符還短，格線放不下，就用快的速度。
    改用慢速時隔一個拍點取一個，取哪一組看哪一組和旋律的起音比較對齊。
    """
    if len(beats) < 8:
        return beats
    fast = _to_fast(np.asarray(beats, dtype=float))
    slow_bpm = _bpm(fast) / 2
    if slow_bpm < SLOW_MIN or len(notes) < 8:
        return fast
    starts = np.array(sorted(n.start for n in notes))
    ioi = np.diff(starts)
    ioi = ioi[ioi > 0.02]
    sixteenth_slow = 60.0 / slow_bpm / STEPS_PER_BEAT
    if len(ioi) and float(np.mean(ioi < 0.75 * sixteenth_slow)) > TOO_FAST_RATIO:
        return fast
    halves = [fast[0::2], fast[1::2]]
    return max(halves, key=lambda b: _onset_alignment(b, notes))


def beats_from_audio(path: str | Path) -> np.ndarray:
    """用 librosa 從音檔抓拍點（秒）。"""
    import librosa

    y, sr = librosa.load(str(path), sr=22050, mono=True)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    return np.asarray(beats, dtype=float)


def beats_from_notes(notes: Sequence[Note]) -> np.ndarray:
    """沒有音檔時（例如上傳 MIDI 又沒有試聽檔）：用音符起音當成節奏訊號抓拍點。"""
    import librosa

    if len(notes) < 8:
        return np.asarray([], dtype=float)
    fps = 100
    hop = 512
    sr = fps * hop
    env = np.zeros(int(max(n.end for n in notes) * fps) + fps)
    for n in notes:
        env[int(n.start * fps)] += 1.0 + min(n.end - n.start, 1.0)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop, units="time")
    return np.asarray(beats, dtype=float)


def _beat_position(times: np.ndarray, beats: np.ndarray) -> np.ndarray:
    """秒 → 拍（以 beats[0] 為第 0 拍）；拍點範圍外用最近的拍長往外推。"""
    idx = np.arange(len(beats), dtype=float)
    pos = np.interp(times, beats, idx)
    period_lo = beats[1] - beats[0]
    period_hi = beats[-1] - beats[-2]
    pos = np.where(times < beats[0], (times - beats[0]) / period_lo, pos)
    pos = np.where(times > beats[-1], len(beats) - 1 + (times - beats[-1]) / period_hi, pos)
    return pos


def downbeat_phase(starts_in_beats: Sequence[float], durs_in_beats: Sequence[float]) -> int:
    """猜哪一拍是小節的第一拍（0～3）：長音和句首最常落在第 1、3 拍。"""
    scores = [0.0] * BEATS_PER_BAR
    prev_end = -10.0
    for s, d in zip(starts_in_beats, durs_in_beats, strict=True):
        b = round(s)
        if abs(s - b) > 0.15:  # 不在拍上的音不參考
            prev_end = s + d
            continue
        phrase_start = s - prev_end >= 1.0
        weight = min(d, 2.0) + (1.5 if phrase_start else 0.0)
        for p in range(BEATS_PER_BAR):
            pos = (b - p) % BEATS_PER_BAR
            if pos == 0:
                scores[p] += weight
            elif pos == 2:
                scores[p] += 0.5 * weight
        prev_end = s + d
    return max(range(BEATS_PER_BAR), key=lambda p: (scores[p], -p))


@dataclass(frozen=True)
class QuantizedSeed:
    events: list[Event]  # 從第 0 小節開始的 tick
    grid: Grid
    bars: int


def quantize(notes: Sequence[Note], beats: np.ndarray, grid: Grid) -> QuantizedSeed:
    """把一段旋律（秒）依拍點換成拍，再量化到 16 分音符；起點對齊到小節開頭。"""
    if not notes:
        return QuantizedSeed([], grid, 0)
    if len(beats) < 4:  # 抓不到拍：直接用 grid 的速度
        period = grid.beat * 0.01
        beats = np.arange(0.0, max(n.end for n in notes) + 4 * period, period)
    starts = _beat_position(np.array([n.start for n in notes]), beats)
    ends = _beat_position(np.array([n.end for n in notes]), beats)
    phase = downbeat_phase(starts.tolist(), (ends - starts).tolist())
    # 第一個音所在小節的第一拍當作第 0 拍
    first_bar = math.floor((starts[0] - phase) / BEATS_PER_BAR + 1e-6) * BEATS_PER_BAR + phase
    steps_on = np.round((starts - first_bar) * STEPS_PER_BEAT).astype(int)
    steps_off = np.round((ends - first_bar) * STEPS_PER_BEAT).astype(int)
    events: list[Event] = []
    for on, off, n in zip(steps_on, steps_off, notes, strict=True):
        if events and on <= events[-1].onset // grid.step:
            continue  # 量化後擠在同一格：留第一個
        events.append(Event(int(on) * grid.step, max(1, int(off - on)) * grid.step, n.pitch))
    # 單旋律：前一個音不能蓋到下一個音
    for i in range(len(events) - 1):
        nxt = events[i + 1].onset
        if events[i].onset + events[i].dur > nxt:
            events[i] = Event(events[i].onset, nxt - events[i].onset, events[i].pitch)
    end = events[-1].onset + events[-1].dur
    bars = max(1, math.ceil(end / grid.bar))
    return QuantizedSeed(events, grid, bars)


def to_notes(events: Sequence[Event], tick_sec: float = 0.01) -> list[Note]:
    """tick 事件 → 秒為單位的 Note（略過 REST）。"""
    return [
        Note(e.onset * tick_sec, (e.onset + e.dur) * tick_sec, e.pitch)
        for e in events
        if e.pitch is not None
    ]
