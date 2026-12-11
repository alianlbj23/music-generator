"""「整首歌」模式的完整流程：拍點 → 量化種子 → 調性 → 生成 → 寫出旋律與伴奏版 MIDI。

給介面（app.py）和評估腳本共用。各步驟的原理見 `rhythm`、`song`、`accompany`。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median

import numpy as np

from melody_gen.accompany import choose_chords, write_arrangement
from melody_gen.errors import InvalidInputError
from melody_gen.key import estimate_key, shift_to
from melody_gen.midi_utils import Note, write_notes
from melody_gen.rhythm import (
    Grid,
    QuantizedSeed,
    beats_from_audio,
    beats_from_notes,
    choose_tempo_octave,
    grid_for_bpm,
    quantize,
    to_notes,
)
from melody_gen.sampler import Event
from melody_gen.song import GeneratedSong, SongSettings, Tonality, generate_song

log = logging.getLogger(__name__)

MIN_SEED_NOTES = 8
BEATS_CACHE_VERSION = 1


@dataclass(frozen=True)
class SongInput:
    """一首參考歌：完整旋律（秒）、拍點（秒）、使用者選的種子範圍。"""

    name: str
    notes: Sequence[Note]
    beats: np.ndarray
    start: float
    length: float


@dataclass
class FullSongResult:
    song: GeneratedSong
    notes: list[Note]  # 整首歌的旋律（秒，從 0 開始）
    midi_path: Path | None
    arrangement_path: Path | None
    summary: str
    # 原曲的完整旋律，量化到和生成結果同一個速度（算相似度要用這個，時間軸才對得上）
    references: dict[str, list[Note]] = field(default_factory=dict)


# ---------------------------------------------------------------- 拍點


def beats_for_audio(audio: str | Path, cache_dir: Path | None = None) -> np.ndarray:
    """音檔的拍點；cache_dir 有給時存成 beats.json，下次直接讀。"""
    cache = cache_dir / f"beats-v{BEATS_CACHE_VERSION}.json" if cache_dir else None
    if cache and cache.is_file():
        try:
            return np.asarray(json.loads(cache.read_text()), dtype=float)
        except (ValueError, OSError):
            log.warning("拍點快取壞了，重新計算：%s", cache)
    beats = beats_from_audio(audio)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([round(float(b), 4) for b in beats]))
    return beats


def beats_for_midi(path: str | Path, notes: Sequence[Note]) -> np.ndarray:
    """MIDI 的拍點：音符大多對齊檔案本身的拍子時，直接用檔案的速度；否則從音符推估。"""
    import mido

    try:
        mid = mido.MidiFile(str(path))
    except (OSError, ValueError, EOFError):
        return beats_from_notes(notes)
    tpb = mid.ticks_per_beat
    tempo_changes = [(0, 500_000)]
    onsets: list[int] = []
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempo_changes.append((tick, msg.tempo))
            elif msg.type == "note_on" and msg.velocity > 0:
                onsets.append(tick)
    if len(onsets) < MIN_SEED_NOTES:
        return beats_from_notes(notes)
    sixteenth = tpb / 4
    aligned = sum(
        1 for t in onsets if min(t % sixteenth, sixteenth - t % sixteenth) <= sixteenth * 0.1
    )
    if aligned / len(onsets) < 0.8:
        return beats_from_notes(notes)
    tempo_changes.sort()
    end_tick = max(onsets) + 4 * tpb
    beats, sec, last_tick, idx = [], 0.0, 0, 0
    tempo = tempo_changes[0][1]
    for beat_tick in range(0, end_tick, tpb):
        while idx + 1 < len(tempo_changes) and tempo_changes[idx + 1][0] <= beat_tick:
            nxt_tick, nxt_tempo = tempo_changes[idx + 1]
            sec += (nxt_tick - last_tick) / tpb * tempo / 1e6
            last_tick, tempo = nxt_tick, nxt_tempo
            idx += 1
        beats.append(sec + (beat_tick - last_tick) / tpb * tempo / 1e6)
    return np.asarray(beats, dtype=float)


# ---------------------------------------------------------------- 調性


def tonality_of(events: Sequence[Event], grid: Grid) -> Tonality:
    """估計調性；關係大小調（例如 C 大調／A 小調）用句尾音和長音來分辨。"""
    notes = to_notes(events)
    key = estimate_key(notes)
    if key is None:
        return Tonality(notes[0].pitch % 12 if notes else 0, "major")
    major_tonic = key.scale_root
    minor_tonic = (key.scale_root + 9) % 12
    weight = {major_tonic: 0.0, minor_tonic: 0.0}
    real = [e for e in events if e.pitch is not None]
    for i, e in enumerate(real):
        pc = e.pitch % 12
        if pc not in weight:
            continue
        nxt = real[i + 1].onset if i + 1 < len(real) else None
        phrase_end = nxt is None or nxt - (e.onset + e.dur) >= grid.beat
        weight[pc] += e.dur / grid.beat + (2.0 if phrase_end else 0.0)
    # Krumhansl 的結果當成平手時的依據
    weight[key.tonic] += 1.0
    if weight[minor_tonic] > weight[major_tonic]:
        return Tonality(minor_tonic, "minor")
    return Tonality(major_tonic, "major")


def _transpose(events: Sequence[Event], semitones: int) -> list[Event]:
    return [Event(e.onset, e.dur, None if e.pitch is None else e.pitch + semitones) for e in events]


# ---------------------------------------------------------------- 主流程


def prepare_seeds(
    inputs: Sequence[SongInput],
) -> tuple[list[QuantizedSeed], Grid, dict[str, list[Note]]]:
    """量化每首歌的種子；速度用第一首歌在種子範圍附近的拍點決定。

    同時回傳每首原曲完整旋律量化到同一個格線後的版本（相似度比對用）。
    """
    if not inputs:
        raise InvalidInputError("至少需要一首歌")
    inputs = [replace(s, beats=choose_tempo_octave(s.beats, s.notes)) for s in inputs]
    first = inputs[0]
    beats = first.beats
    near = beats[(beats >= first.start - 10) & (beats <= first.start + first.length + 10)]
    use = near if len(near) >= 4 else beats
    bpm = 60.0 / float(median(np.diff(use))) if len(use) >= 4 else 100.0
    grid = grid_for_bpm(bpm)
    seeds = []
    for s in inputs:
        seg = [n for n in s.notes if s.start <= n.start < s.start + s.length]
        if len(seg) < MIN_SEED_NOTES:
            raise InvalidInputError(
                f"「{s.name}」的種子範圍裡只有 {len(seg)} 個音，太少了。"
                f"整首歌模式需要至少 {MIN_SEED_NOTES} 個音，請選一段旋律比較完整的範圍。"
            )
        seeds.append(quantize(seg, s.beats, grid))
    references = {s.name: to_notes(quantize(list(s.notes), s.beats, grid).events) for s in inputs}
    return seeds, grid, references


def headroom(seeds: Sequence[QuantizedSeed], references: dict[str, list[Note]]) -> int | None:
    """原曲整首旋律的高音比種子片段高幾個半音（各首的中位數，在各自原調裡比）。

    種子常常是主歌：只看種子會把副歌壓得太低。用第 98／95 百分位，避開轉譜的八度誤判。
    """
    gaps = []
    for seed, ref in zip(seeds, references.values(), strict=False):
        seed_pitches = sorted(e.pitch for e in seed.events if e.pitch is not None)
        ref_pitches = sorted(n.pitch for n in ref)
        if seed_pitches and ref_pitches:
            ref_hi = ref_pitches[int(0.98 * (len(ref_pitches) - 1))]
            seed_hi = seed_pitches[int(0.95 * (len(seed_pitches) - 1))]
            gaps.append(ref_hi - seed_hi)
    return round(median(gaps)) if gaps else None


def align_keys(seeds: Sequence[QuantizedSeed], grid: Grid) -> tuple[list[QuantizedSeed], Tonality]:
    """第二首以後移到第一首的調，音域也靠近第一首。"""
    base = tonality_of(seeds[0].events, grid)
    base_key = estimate_key(to_notes(seeds[0].events))
    base_median = median(e.pitch for e in seeds[0].events if e.pitch is not None)
    out = [seeds[0]]
    for s in seeds[1:]:
        key = estimate_key(to_notes(s.events))
        shift = shift_to(key, base_key) if key and base_key else 0
        m = median(e.pitch for e in s.events if e.pitch is not None) + shift
        shift += 12 * round((base_median - m) / 12)
        out.append(QuantizedSeed(_transpose(s.events, shift), s.grid, s.bars))
    return out, base


def arrangement_chords(song: GeneratedSong) -> tuple[list, list[int]]:
    """整首歌每小節的和弦與主音。

    有旋律的段落依旋律選和弦，段落最後一小節強制收尾（主歌、副歌、尾句收在主和弦；
    導歌、橋段收在屬和弦）。前奏用副歌開頭的和弦、間奏用副歌結尾的和弦、尾奏停在主和弦。
    """
    grid, t = song.grid, song.tonality
    tonic_chord = "I" if t.mode == "major" else "i"
    bars = song.form[-1][2] // grid.bar
    tonics = [t.tonic] * bars
    forced: dict[int, str] = {}
    for slot, start, end in song.form:
        first, last = start // grid.bar, end // grid.bar - 1
        for b in range(first, last + 1):
            tonics[b] = (t.tonic + slot.transpose) % 12
        if slot.section in ("pre", "bridge"):
            forced[last] = "V"
        elif slot.section in ("verse", "chorus", "tag"):
            forced[last] = tonic_chord
        elif slot.section == "outro":
            for b in range(first, last + 1):
                forced[b] = tonic_chord
    chords = choose_chords(song.events, grid, bars, tonics, t.mode, forced)
    chorus = next(((s, e) for slot, s, e in song.form if slot.section == "chorus"), None)
    if chorus:
        c_first, c_last = chorus[0] // grid.bar, chorus[1] // grid.bar
        for slot, start, end in song.form:
            first, n = start // grid.bar, (end - start) // grid.bar
            if slot.section == "intro":
                for i in range(n):
                    chords[first + i] = chords[c_first + i]
            elif slot.section == "inter":
                for i in range(n):
                    chords[first + i] = chords[c_last - n + i]
    return chords, tonics


def compose(
    inputs: Sequence[SongInput],
    settings: SongSettings | None = None,
    seed: int = 0,
    out_dir: Path | None = None,
    model=None,
    progress: Callable[[float, str], None] | None = None,
    name: str = "song",
) -> FullSongResult:
    from melody_gen.generate import load_model

    settings = settings or SongSettings()
    seeds, grid, references = prepare_seeds(inputs)
    room = headroom(seeds, references)
    seeds, tonality = align_keys(seeds, grid)
    if model is None:
        model = load_model()
    song = generate_song(
        model, seeds, tonality, settings, seed=seed, progress=progress, references=references,
        headroom=room,
    )  # fmt: skip
    notes = to_notes(song.events)
    midi_path = arrangement = None
    if out_dir is not None:
        midi_path = write_notes(notes, out_dir / f"{name}.mid", bpm=grid.bpm)
        chords, tonics = arrangement_chords(song)
        arrangement = write_arrangement(
            song.events, chords, grid, tonics, out_dir / f"{name}_band.mid"
        )
    return FullSongResult(song, notes, midi_path, arrangement, describe(song), references)


_PC_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]


def describe(song: GeneratedSong) -> str:
    """給使用者看的一行說明：長度、速度、調、曲式。"""
    t = song.tonality
    key = f"{_PC_NAMES[t.tonic]} {'大調' if t.mode == 'major' else '小調'}"
    minutes, secs = divmod(round(song.seconds), 60)
    labels = "→".join(slot.label for slot, _, _ in song.form)
    return (
        f"長度 {minutes}:{secs:02d}　速度 {song.grid.bpm:.0f} BPM（4/4）　{key}\n\n曲式：{labels}"
    )


def bars_text(song: GeneratedSong) -> list[str]:
    """每段的起訖小節（給介面或報告用）。"""
    bar = song.grid.bar
    return [f"{slot.label}：第 {s // bar + 1}～{e // bar} 小節" for slot, s, e in song.form]
