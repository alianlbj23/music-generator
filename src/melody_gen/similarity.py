"""旋律相似度：Yin, Reuben, Stepney & Collins (2022) 的 cardinality score。

論文：Z. Yin, F. Reuben, S. Stepney, T. Collins, "Measuring When a Music Generation
Algorithm Copies Too Much: The Originality Report, Cardinality Score, and Symbolic
Fingerprinting by Geometric Hashing", SN Computer Science 3:340 (2022)。

    cs(q, r) = max_t |(q + t) ∩ r| / max(|q|, |r|)

- 點 = (onset, pitch)；平移向量 t 同時作用在時間與音高，所以對移調、時間位移都不變。
- originality report：把生成的旋律切成重疊 50% 的視窗，每個視窗對參考曲所有視窗取最大
  相似度。這裡回報整首的最大值（= 1 − 最低 originality）以及發生的位置。

和論文不同的地方（因為本專案的輸入沒有可靠的拍點與記譜資訊）：
- 時間用「秒」而非「拍」，視窗長度與步進見 config.toml。
- 音高用 MIDI 音高（MNN）而非 morphetic pitch：轉譜結果沒有升降記號拼法。
  這會讓「大小調改寫」不被算成相同，相對論文較寬鬆。
- 為了吸收轉譜的時間誤差，比較的是「時間差」落在同一個或相鄰的 time_grid_sec 格子裡
  （預設 0.05 秒，約容許 ±75 毫秒）。每個音在同一個平移下最多只配對一次，
  所以結果仍是「可對齊的音數」。
- 音數少於 min_notes 的視窗不比較（兩三個音在平移下幾乎一定對得上，會誤報）。

這只是「相似度」數值，不代表任何法律上的判斷。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from melody_gen.config import SimilarityConfig, load_config
from melody_gen.midi_utils import Note, read_notes, to_monophonic

Points = Sequence[tuple[float, int]]


@dataclass(frozen=True)
class SimilarityResult:
    name: str
    score: float  # 0~1
    generated_start_sec: float | None  # 最相似片段在生成旋律中的起點
    reference_start_sec: float | None  # 對應到參考曲中的起點
    window_sec: float


def _match_count(
    qt: np.ndarray, qp: np.ndarray, rt: np.ndarray, rp: np.ndarray, grid: float, spread: int = 0
) -> int:
    """max_t |(q+t) ∩ r|：時間差以 grid 量化；同一個平移下每個點最多配對一次。

    spread=1 時，時間差落在相鄰格的配對也算進同一個平移（容許約 ±1.5 格的時間誤差），
    避免時間差剛好落在格子邊界兩側而被拆成兩個平移。
    """
    if len(qt) == 0 or len(rt) == 0:
        return 0
    dt = np.rint((rt[None, :] - qt[:, None]) / grid).astype(np.int64).ravel()
    dp = (rp[None, :] - qp[:, None]).astype(np.int64).ravel() + 128  # dp ∈ [-127, 127]
    rows = np.repeat(np.arange(len(qt)), len(rt))
    cols = np.tile(np.arange(len(rt)), len(qt))
    offsets = np.arange(-spread, spread + 1)
    key = ((dt[None, :] + offsets[:, None]) * 256 + dp[None, :]).ravel()
    rows = np.tile(rows, len(offsets))
    cols = np.tile(cols, len(offsets))
    # 每個 key 下「不同的 q 點數」與「不同的 r 點數」取小者
    uq_key = np.unique(np.stack([key, rows]), axis=1)[0]
    ur_key = np.unique(np.stack([key, cols]), axis=1)[0]
    keys_q, cnt_q = np.unique(uq_key, return_counts=True)
    keys_r, cnt_r = np.unique(ur_key, return_counts=True)
    # 兩邊的 key 集合相同（都來自同一組配對）
    assert np.array_equal(keys_q, keys_r)
    return int(np.minimum(cnt_q, cnt_r).max())


def cardinality_score(q: Points, r: Points, grid: float = 1.0) -> float:
    """論文的 cardinality score：max_t |(q+t) ∩ r| / max(|q|, |r|)。"""
    q_set, r_set = sorted(set(q)), sorted(set(r))
    if not q_set or not r_set:
        return 0.0
    qa, ra = np.array(q_set, dtype=float), np.array(r_set, dtype=float)
    count = _match_count(qa[:, 0], qa[:, 1], ra[:, 0], ra[:, 1], grid)
    return count / max(len(q_set), len(r_set))


def _windows(notes: Sequence[Note], window: float, hop: float, min_notes: int):
    """切出 (起點, onset 陣列, 音高陣列)；音數不足的視窗略過。"""
    if not notes:
        return []
    onsets = np.array([n.start for n in notes])
    pitches = np.array([n.pitch for n in notes])
    last = float(onsets.max())
    out = []
    start = float(onsets.min())
    while True:
        mask = (onsets >= start - 1e-9) & (onsets < start + window - 1e-9)
        if mask.sum() >= min_notes:
            out.append((start, onsets[mask] - start, pitches[mask]))
        if start + window > last:
            break
        start += hop
    return out


def _as_notes(x: Sequence[Note] | str | Path) -> list[Note]:
    if isinstance(x, str | Path):
        return to_monophonic(read_notes(x))
    return list(x)


def compare(
    generated: Sequence[Note] | str | Path,
    references: Mapping[str, Sequence[Note] | str | Path],
    cfg: SimilarityConfig | None = None,
) -> list[SimilarityResult]:
    """生成旋律對每首參考曲的相似度（0~1）與最相似片段的位置，順序同 references。"""
    cfg = cfg or load_config().similarity
    gen_windows = _windows(_as_notes(generated), cfg.window_sec, cfg.hop_sec, cfg.min_notes)
    results = []
    for name, ref in references.items():
        ref_windows = _windows(_as_notes(ref), cfg.window_sec, cfg.reference_hop_sec, cfg.min_notes)
        best, best_g, best_r = 0.0, None, None
        for g_start, gt, gp in gen_windows:
            for r_start, rt, rp in ref_windows:
                count = _match_count(gt, gp, rt, rp, cfg.time_grid_sec, spread=1)
                score = count / max(len(gt), len(rt))
                if score > best:
                    best, best_g, best_r = score, g_start, r_start
        results.append(SimilarityResult(name, best, best_g, best_r, cfg.window_sec))
    return results
