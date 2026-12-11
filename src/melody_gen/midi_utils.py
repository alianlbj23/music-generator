"""MIDI 讀寫與單旋律整理（只依賴 mido）。"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import mido

from melody_gen.errors import InvalidInputError

DRUM_CHANNEL = 9
_TICKS_PER_BEAT = 480
_TEMPO = 500_000  # 120 BPM → 1 秒 = 960 ticks
_EPS = 1e-6


@dataclass(frozen=True)
class Note:
    start: float  # 秒
    end: float  # 秒
    pitch: int  # MIDI 音高 0–127
    velocity: int = 80


def read_notes(path: str | Path) -> list[Note]:
    """讀 MIDI 檔的所有非鼓組音符（依開始時間排序）。檔案壞掉時丟出 ValueError。"""
    try:
        mid = mido.MidiFile(str(path))
        messages = list(mid)  # 迭代時 mido 會依 tempo 換算成秒
    except (
        OSError,
        EOFError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        mido.KeySignatureError,
    ) as exc:
        raise InvalidInputError(f"無法讀取 MIDI 檔：{Path(path).name}") from exc

    now = 0.0
    sounding: dict[tuple[int, int], list[tuple[float, int]]] = {}
    notes: list[Note] = []
    for msg in messages:
        now += msg.time
        if msg.type not in ("note_on", "note_off") or msg.channel == DRUM_CHANNEL:
            continue
        key = (msg.channel, msg.note)
        if msg.type == "note_on" and msg.velocity > 0:
            sounding.setdefault(key, []).append((now, msg.velocity))
        elif sounding.get(key):
            start, vel = sounding[key].pop(0)
            if now > start:
                notes.append(Note(start, now, msg.note, vel))
    for (_, pitch), starts in sounding.items():  # 沒有 note_off 的音延到檔案結尾
        notes.extend(Note(s, now, pitch, v) for s, v in starts if now > s)
    return sorted(notes, key=lambda n: (n.start, n.pitch))


def write_notes(
    notes: Iterable[Note],
    path: str | Path,
    program: int = 0,
    channel: int = 0,
    bpm: float | None = None,
) -> Path:
    """把音符寫成單軌 MIDI，program 是 General MIDI 音色。

    bpm：旋律本身的速度。有給的話 MIDI 的速度設成它，在 DAW 裡打開時小節線會對齊；
    沒給就用 120 BPM（音符的實際時間都一樣）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tempo = round(60_000_000 / bpm) if bpm else _TEMPO
    per_sec = _TICKS_PER_BEAT * 1_000_000 / tempo
    events: list[tuple[int, int, mido.Message]] = []
    for n in notes:
        on = round(n.start * per_sec)
        off = max(round(n.end * per_sec), on + 1)
        vel = max(1, min(127, int(n.velocity)))
        events.append((on, 1, mido.Message("note_on", channel=channel, note=n.pitch, velocity=vel)))
        events.append((off, 0, mido.Message("note_off", channel=channel, note=n.pitch, velocity=0)))
    events.sort(key=lambda e: (e[0], e[1]))

    mid = mido.MidiFile(ticks_per_beat=_TICKS_PER_BEAT)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    track.append(mido.Message("program_change", channel=channel, program=program, time=0))
    last = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(str(path))
    return path


def to_monophonic(notes: Sequence[Note]) -> list[Note]:
    """整理成單旋律（skyline）：同時間只留最高音。

    - 同時開始的音只留最高的。
    - 後面的音比正在響的音高（或一樣高）時，截斷前一個音、換成新的音。
    - 後面的音比正在響的音低時，丟掉（被高音蓋住）。
    """
    ordered = sorted(notes, key=lambda n: (n.start, -n.pitch))
    out: list[Note] = []
    cur: Note | None = None
    for n in ordered:
        if n.end - n.start <= _EPS:
            continue
        if cur is None:
            cur = n
            continue
        if abs(n.start - cur.start) <= _EPS:
            continue  # 同時開始、較低的音
        if n.start >= cur.end - _EPS:
            out.append(cur)
            cur = n
        elif n.pitch >= cur.pitch:
            out.append(Note(cur.start, n.start, cur.pitch, cur.velocity))
            cur = n
        # 否則：被正在響的高音蓋住，丟掉
    if cur is not None:
        out.append(cur)
    return out


def clip_notes(notes: Sequence[Note], start: float, end: float) -> list[Note]:
    """取出開始時間在 [start, end) 的音，平移到 0 秒，並把超過 end 的尾巴截掉。"""
    out = []
    for n in notes:
        if start - _EPS <= n.start < end:
            out.append(
                Note(max(n.start - start, 0.0), min(n.end, end) - start, n.pitch, n.velocity)
            )
    return out
