"""替生成的候選旋律打分，用來「多生成幾段、只留比較像旋律的」。

分數只看旋律本身的形狀（是否在調內、有沒有長時間空白、音的疏密、進行是否平順、音域），
不代表好不好聽，也和相似度無關。用途是先濾掉明顯失敗的結果（亂跳、唱到一半沒了、
只有零星幾個音），省得使用者一段一段聽。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from melody_gen.midi_utils import Note

MIN_NOTES = 4
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_WEIGHTS = {"key": 0.35, "coverage": 0.25, "density": 0.15, "motion": 0.15, "range": 0.10}


@dataclass(frozen=True)
class MelodyScore:
    total: float  # 0～1，越高越像一段完整的旋律
    parts: dict[str, float] = field(default_factory=dict)


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def _key_fit(notes: Sequence[Note]) -> float:
    """落在最合適的那個調（七個音）裡的時間比例；隨機半音大約 0.6。"""
    weight = [0.0] * 12
    for n in notes:
        weight[n.pitch % 12] += max(n.end - n.start, 0.0)
    total = sum(weight)
    if total <= 0:
        return 0.0
    best = max(sum(weight[(root + d) % 12] for d in _MAJOR_SCALE) for root in range(12))
    return _clip((best / total - 0.75) / 0.25)


def _coverage(notes: Sequence[Note], length_sec: float) -> float:
    """最長的一段空白：2 秒以內滿分，10 秒以上 0 分（含開頭和結尾的空白）。"""
    longest, cursor = 0.0, 0.0
    for n in notes:
        longest = max(longest, n.start - cursor)
        cursor = max(cursor, n.end)
    longest = max(longest, length_sec - cursor)
    return _clip(1.0 - (longest - 2.0) / 8.0)


def _density(notes: Sequence[Note], length_sec: float) -> float:
    """每秒 1～5 個音滿分；太稀或太密都扣分。"""
    per_sec = len(notes) / max(length_sec, 1e-6)
    if per_sec < 1.0:
        return _clip(per_sec)
    return _clip(1.0 - (per_sec - 5.0) / 5.0)


def _motion(notes: Sequence[Note]) -> float:
    """進行是否平順（相鄰音大多在五個半音以內），以及是否有足夠的不同音高。"""
    steps = [abs(b.pitch - a.pitch) for a, b in zip(notes, notes[1:], strict=False)]
    smooth = sum(1 for s in steps if s <= 5) / len(steps)
    variety = _clip(len({n.pitch for n in notes}) / 5.0)
    return 0.5 * smooth + 0.5 * variety


def _range(notes: Sequence[Note]) -> float:
    """音域在一個半八度（19 個半音）以內滿分，超過兩個半八度 0 分。"""
    span = max(n.pitch for n in notes) - min(n.pitch for n in notes)
    return _clip(1.0 - (span - 19) / 12.0)


def score_melody(notes: Sequence[Note], length_sec: float) -> MelodyScore:
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    if len(notes) < MIN_NOTES:
        return MelodyScore(0.0)
    parts = {
        "key": _key_fit(notes),
        "coverage": _coverage(notes, length_sec),
        "density": _density(notes, length_sec),
        "motion": _motion(notes),
        "range": _range(notes),
    }
    return MelodyScore(sum(_WEIGHTS[k] * v for k, v in parts.items()), parts)


def pick_best(candidates: Sequence[Sequence[Note]], length_sec: float, keep: int) -> list[int]:
    """回傳分數最高的 keep 個候選的索引（分數高的在前；同分時保持原本順序）。"""
    scores = [score_melody(c, length_sec).total for c in candidates]
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return order[:keep]
