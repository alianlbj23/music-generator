"""替生成的候選旋律打分，用來「多生成幾段、只留比較像旋律的」。

分數只看旋律本身的形狀（是否在調內、有沒有長時間空白、音的疏密、有沒有卡在同一個音、
進行是否平順、音域），
不代表好不好聽，也和相似度無關。用途是先濾掉明顯失敗的結果（亂跳、唱到一半沒了、
只有零星幾個音），省得使用者一段一段聽。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from melody_gen.midi_utils import Note

MIN_NOTES = 4
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_WEIGHTS = {
    "key": 0.20,
    "coverage": 0.20,
    "density": 0.15,
    "variety": 0.25,
    "motion": 0.10,
    "range": 0.10,
}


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


def _density(notes: Sequence[Note], length_sec: float, reference: float | None) -> float:
    """每秒 1～5 個音滿分；太稀或太密都扣分。

    有給 reference（種子每秒幾個音）時，再和它比：差到 1.6 倍以內不扣分，3 倍以上 0 分。
    """
    per_sec = len(notes) / max(length_sec, 1e-6)
    absolute = _clip(per_sec) if per_sec < 1.0 else _clip(1.0 - (per_sec - 5.0) / 5.0)
    if not reference or reference <= 0 or per_sec <= 0:
        return absolute
    ratio = max(per_sec / reference, reference / per_sec)
    return min(absolute, _clip(1.0 - (ratio - 1.6) / 1.4))


def _variety(notes: Sequence[Note]) -> float:
    """有沒有卡住：一直重複同一個音、兩個音來回、或整段只在很窄的範圍裡。

    門檻來自實測：原曲旋律的同音反覆約 23～46%，壞掉的候選是 68～100%、音域 0～5 半音。
    """
    pitches = [n.pitch for n in notes]
    steps = [b - a for a, b in zip(pitches, pitches[1:], strict=False)]
    repeated = sum(1 for s in steps if s == 0) / len(steps)
    back_and_forth = sum(
        1 for a, b, c in zip(pitches, pitches[1:], pitches[2:], strict=False) if a == c != b
    ) / max(len(pitches) - 2, 1)
    span = max(pitches) - min(pitches)
    return min(
        _clip(1.0 - (repeated - 0.5) / 0.3),  # 五成以內不扣，八成以上 0 分
        _clip(1.0 - (back_and_forth - 0.5) / 0.3),
        _clip(span / 7.0),  # 至少要有五度左右的起伏
        _clip(len(set(pitches)) / 5.0),
    )


def _motion(notes: Sequence[Note]) -> float:
    """進行是否平順：相鄰音在五個半音以內的比例。"""
    steps = [abs(b.pitch - a.pitch) for a, b in zip(notes, notes[1:], strict=False)]
    return sum(1 for s in steps if s <= 5) / len(steps)


def _range(notes: Sequence[Note]) -> float:
    """音域在一個半八度（19 個半音）以內滿分，超過兩個半八度 0 分。"""
    span = max(n.pitch for n in notes) - min(n.pitch for n in notes)
    return _clip(1.0 - (span - 19) / 12.0)


def score_melody(
    notes: Sequence[Note], length_sec: float, reference_density: float | None = None
) -> MelodyScore:
    """reference_density：種子每秒幾個音；有給的話，疏密會和種子比較。"""
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    if len(notes) < MIN_NOTES:
        return MelodyScore(0.0)
    parts = {
        "key": _key_fit(notes),
        "coverage": _coverage(notes, length_sec),
        "density": _density(notes, length_sec, reference_density),
        "variety": _variety(notes),
        "motion": _motion(notes),
        "range": _range(notes),
    }
    weighted = sum(_WEIGHTS[k] * v for k, v in parts.items())
    # 卡住或疏密離譜的旋律，其他項目再好也不能排前面
    gate = 0.3 + 0.7 * min(parts["variety"], parts["density"])
    return MelodyScore(weighted * gate, parts)


def pick_best(
    candidates: Sequence[Sequence[Note]],
    length_sec: float,
    keep: int,
    reference_density: float | None = None,
) -> list[int]:
    """回傳分數最高的 keep 個候選的索引（分數高的在前；同分時保持原本順序）。"""
    scores = [score_melody(c, length_sec, reference_density).total for c in candidates]
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return order[:keep]
