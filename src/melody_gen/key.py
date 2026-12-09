"""調性估計與種子移調。

多首歌的種子會依序接成一條時間軸給模型續寫。各首歌的調不同時，模型看到的是一段
中途換調的旋律，接下去容易不知所云。這裡把後面幾首移到第一首的調和音域。

相似度（cardinality score）對移調不變，所以移調不影響相似度比較。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import median
from typing import TYPE_CHECKING

import numpy as np

from melody_gen.midi_utils import Note

if TYPE_CHECKING:
    from melody_gen.generate import Seed

# Krumhansl–Kessler 調性輪廓（各音級在大調／小調裡的穩定程度）
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
MIN_NOTES = 6  # 音太少時估出來的調不可靠
MIN_PITCH_CLASSES = 3


@dataclass(frozen=True)
class Key:
    tonic: int  # 主音的音級，0 = C
    mode: str  # "major" 或 "minor"
    confidence: float  # 和調性輪廓的相關係數，-1～1

    @property
    def name(self) -> str:
        return f"{_NAMES[self.tonic]} {'大調' if self.mode == 'major' else '小調'}"

    @property
    def scale_root(self) -> int:
        """這個調用的那組音，換算成大調時的主音（A 小調和 C 大調都是 0）。"""
        return self.tonic if self.mode == "major" else (self.tonic + 3) % 12


def estimate_key(notes: Sequence[Note]) -> Key | None:
    """用 Krumhansl–Schmuckler 方法估計調性；音太少時回傳 None。"""
    if len(notes) < MIN_NOTES:
        return None
    histogram = np.zeros(12)
    for n in notes:
        histogram[n.pitch % 12] += max(n.end - n.start, 0.0)
    if np.count_nonzero(histogram) < MIN_PITCH_CLASSES:
        return None
    best: Key | None = None
    for mode, profile in (("major", _MAJOR), ("minor", _MINOR)):
        for tonic in range(12):
            score = float(np.corrcoef(histogram, np.roll(profile, tonic))[0, 1])
            if best is None or score > best.confidence:
                best = Key(tonic, mode, score)
    return best


def shift_to(src: Key, dst: Key) -> int:
    """把 src 調的旋律移到 dst 調要移幾個半音（取最短的方向，-5～+6）。"""
    diff = (dst.scale_root - src.scale_root) % 12
    return diff - 12 if diff > 6 else diff


def transpose(notes: Sequence[Note], semitones: int) -> list[Note]:
    if semitones == 0:
        return list(notes)
    return [Note(n.start, n.end, n.pitch + semitones, n.velocity) for n in notes]


def align_seeds(seeds: Sequence[Seed]) -> tuple[list[Seed], list[int]]:
    """把第二首以後的種子移到第一首的調和音域。回傳（新的種子, 每首移了幾個半音）。

    估不出調的種子（音太少）不動；第一首估不出調時全部不動。
    """
    seeds = list(seeds)
    shifts = [0] * len(seeds)
    if len(seeds) < 2:
        return seeds, shifts
    ref_key = estimate_key(seeds[0].notes)
    if ref_key is None:
        return seeds, shifts
    ref_center = median(n.pitch for n in seeds[0].notes)
    out = [seeds[0]]
    for i, seed in enumerate(seeds[1:], start=1):
        key = estimate_key(seed.notes)
        if key is None:
            out.append(seed)
            continue
        shift = shift_to(key, ref_key)
        center = median(n.pitch for n in seed.notes) + shift
        shift += 12 * round((ref_center - center) / 12)  # 音域也對齊，接起來才不會突然跳八度
        lowest = min(n.pitch for n in seed.notes) + shift
        highest = max(n.pitch for n in seed.notes) + shift
        while lowest < 0:
            shift, lowest, highest = shift + 12, lowest + 12, highest + 12
        while highest > 127:
            shift, lowest, highest = shift - 12, lowest - 12, highest - 12
        shifts[i] = shift
        out.append(replace(seed, notes=transpose(seed.notes, shift)))
    return out, shifts


def describe_shifts(names: Sequence[str], shifts: Sequence[int]) -> str:
    """給使用者看的移調說明；沒有任何一首被移調時回傳空字串。"""
    moved = [
        f"「{name}」移{'高' if shift > 0 else '低'} {abs(shift)} 個半音"
        for name, shift in zip(names[1:], shifts[1:], strict=False)
        if shift
    ]
    if not moved:
        return ""
    return f"為了讓幾首歌接得起來，種子已對齊「{names[0]}」的調：{'、'.join(moved)}。"
