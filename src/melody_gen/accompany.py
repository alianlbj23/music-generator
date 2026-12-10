"""試聽用的簡單伴奏：每小節一個調內和弦，加上根音貝斯。

只用在「整首歌」的試聽 WAV 和伴奏版 MIDI；主要的下載 MIDI 仍然只有旋律。
三分鐘的單音鋼琴怎麼寫都很單薄，加上和弦才聽得出旋律在和聲上的走向，
也比較接近製作人實際聽 demo 的情境。

和弦用 Viterbi 選：每小節看旋律的音落在和弦內的比例（長音、強拍權重高），
加上常見進行（V→I、IV→V、ii→V…）的獎勵；段落結尾強制收在 I（導歌、橋段收在 V）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mido

from melody_gen.rhythm import Grid
from melody_gen.sampler import Event


@dataclass(frozen=True)
class Chord:
    name: str  # 羅馬數字
    root: int  # 相對主音的半音數
    pcs: tuple[int, ...]  # 相對主音的半音數


MAJOR_CHORDS = (
    Chord("I", 0, (0, 4, 7)),
    Chord("ii", 2, (2, 5, 9)),
    Chord("iii", 4, (4, 7, 11)),
    Chord("IV", 5, (5, 9, 0)),
    Chord("V", 7, (7, 11, 2)),
    Chord("vi", 9, (9, 0, 4)),
)
MINOR_CHORDS = (
    Chord("i", 0, (0, 3, 7)),
    Chord("iv", 5, (5, 8, 0)),
    Chord("V", 7, (7, 11, 2)),
    Chord("VI", 8, (8, 0, 3)),
    Chord("III", 3, (3, 7, 10)),
    Chord("VII", 10, (10, 2, 5)),
)
# 常見進行的獎勵（前一個和弦 → 這一個）
_GOOD = {
    ("V", "I"): 0.8, ("IV", "V"): 0.4, ("ii", "V"): 0.5, ("vi", "IV"): 0.4,
    ("I", "IV"): 0.3, ("I", "V"): 0.3, ("I", "vi"): 0.3, ("IV", "I"): 0.3,
    ("iii", "vi"): 0.3, ("vi", "ii"): 0.3, ("IV", "iii"): 0.2, ("V", "vi"): 0.3,
    ("V", "i"): 0.8, ("iv", "V"): 0.4, ("VI", "VII"): 0.4, ("VII", "i"): 0.4,
    ("VII", "III"): 0.4, ("i", "VI"): 0.3, ("i", "iv"): 0.3, ("III", "VI"): 0.3,
    ("VI", "iv"): 0.2, ("i", "VII"): 0.3,
}  # fmt: skip
SAME_CHORD = -0.1  # 稍微鼓勵換和弦，但旋律很清楚時仍然可以不換


def _bar_profile(events: Sequence[Event], grid: Grid, bars: int) -> list[list[tuple[int, float]]]:
    """每小節的（音級, 權重）：時值越長、越落在強拍權重越高。"""
    out: list[list[tuple[int, float]]] = [[] for _ in range(bars)]
    for e in events:
        if e.pitch is None:
            continue
        bar = e.onset // grid.bar
        if not 0 <= bar < bars:
            continue
        in_bar = e.onset - bar * grid.bar
        strong = 1.5 if in_bar % (2 * grid.beat) == 0 else (1.0 if in_bar % grid.beat == 0 else 0.6)
        out[bar].append((e.pitch, strong * e.dur / grid.beat))
    return out


def choose_chords(
    events: Sequence[Event],
    grid: Grid,
    bars: int,
    tonic: int | Sequence[int],
    mode: str,
    forced: dict[int, str] | None = None,
) -> list[Chord]:
    """每小節選一個和弦（相對當時的主音）。

    tonic 可以是每小節的主音（升調的段落不同）；forced：{小節: 和弦名稱}，例如段落最後
    一小節收在 I。
    """
    tonics = [tonic] * bars if isinstance(tonic, int) else list(tonic)
    chords = MAJOR_CHORDS if mode == "major" else MINOR_CHORDS
    forced = forced or {}
    profile = _bar_profile(events, grid, bars)

    def fit(bar: int, chord: Chord) -> float:
        if bar in forced:
            return 0.0 if chord.name == forced[bar] else -100.0
        score = 0.0
        for pitch, w in profile[bar]:
            rel = (pitch - tonics[bar]) % 12
            score += w if rel in chord.pcs else -0.6 * w
        return score

    best = [fit(0, c) + (0.5 if c.root == 0 else 0.0) for c in chords]
    back: list[list[int]] = []
    for bar in range(1, bars):
        row, ptr = [], []
        for c in chords:
            options = []
            for j, p in enumerate(chords):
                bonus = _GOOD.get((p.name, c.name), 0.0)
                if p.name == c.name:
                    bonus = SAME_CHORD + (0.6 if not profile[bar] else 0.0)
                options.append(best[j] + bonus)
            j = max(range(len(chords)), key=lambda k: options[k])
            row.append(options[j] + fit(bar, c))
            ptr.append(j)
        best, back = row, [*back, ptr]
    i = max(range(len(chords)), key=lambda k: best[k])
    path = [i]
    for ptr in reversed(back):
        i = ptr[i]
        path.append(i)
    return [chords[k] for k in reversed(path)]


def write_arrangement(
    melody: Sequence[Event],
    chords: Sequence[Chord],
    grid: Grid,
    tonic: int | Sequence[int],
    path: str | Path,
    melody_program: int = 0,
) -> Path:
    """寫出旋律＋和弦＋貝斯的 MIDI（三軌，速度設成 grid 的速度，小節線對齊）。

    chords 和 tonic（每小節的主音）都是相對當時的調；沒有旋律的小節（前奏、間奏）照樣有伴奏。
    """
    tonics = [tonic] * len(chords) if isinstance(tonic, int) else list(tonic)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tpb = 480
    per_tick = tpb / grid.beat  # 10 毫秒 tick → MIDI tick
    tempo = round(60_000_000 / grid.bpm)
    melody_notes = [e for e in melody if e.pitch is not None]
    low = min((e.pitch for e in melody_notes), default=60)
    # 和弦放在旋律下面、不要太低：最高音在旋律最低音附近
    chord_top = max(55, min(67, low))

    def voicing(chord: Chord, tonic: int) -> list[int]:
        out = []
        for rel in chord.pcs:
            p = chord_top - ((chord_top - (tonic + rel)) % 12)
            out.append(p)
        return sorted(out)

    tracks: list[list[tuple[int, int, int, int]]] = [[], [], []]  # (start, end, pitch, vel)
    for e in melody_notes:
        tracks[0].append((e.onset, e.onset + e.dur, e.pitch, 100))
    for bar, chord in enumerate(chords):
        start, end = bar * grid.bar, (bar + 1) * grid.bar
        tonic = tonics[bar]
        for p in voicing(chord, tonic):
            tracks[1].append((start, end - grid.step, p, 52))
        root = 36 + (tonic + chord.root) % 12
        half = grid.bar // 2
        tracks[2].append((start, start + half - grid.step, root, 72))
        tracks[2].append((start + half, end - grid.step, root, 64))

    mid = mido.MidiFile(ticks_per_beat=tpb)
    programs = [(melody_program, 0), (48, 1), (33, 2)]  # 旋律、弦樂、貝斯
    names = ["Melody", "Chords", "Bass"]
    for (program, channel), notes, name in zip(programs, tracks, names, strict=True):
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        if channel == 0:
            tr.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
        tr.append(mido.Message("program_change", channel=channel, program=program, time=0))
        msgs = []
        for s, e, p, v in notes:
            msgs.append(
                (
                    round(s * per_tick),
                    1,
                    mido.Message("note_on", channel=channel, note=p, velocity=v),
                )
            )
            msgs.append(
                (
                    round(e * per_tick),
                    0,
                    mido.Message("note_off", channel=channel, note=p, velocity=0),
                )
            )
        msgs.sort(key=lambda m: (m[0], m[1]))
        last = 0
        for t, _, m in msgs:
            tr.append(m.copy(time=t - last))
            last = t
        tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(str(path))
    return path
