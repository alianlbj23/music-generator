"""鋼琴卷軸圖（PNG）。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 不開視窗，只輸出圖檔
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from melody_gen.midi_utils import Note  # noqa: E402

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_BLACK_KEYS = {1, 3, 6, 8, 10}


def note_name(pitch: int) -> str:
    return f"{_NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


def plot_pianoroll(
    notes: Sequence[Note],
    out_path: str | Path,
    title: str = "",
    highlight: tuple[float, float] | None = None,
    color: str = "#f97316",
) -> Path:
    """畫鋼琴卷軸；highlight=(開始秒, 結束秒) 會用底色標出（例如最相似片段）。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=110)
    if notes:
        lo = min(n.pitch for n in notes) - 2
        hi = max(n.pitch for n in notes) + 2
        end = max(n.end for n in notes)
    else:
        lo, hi, end = 58, 72, 1.0
    for p in range(lo, hi + 1):
        if p % 12 in _BLACK_KEYS:
            ax.axhspan(p - 0.5, p + 0.5, color="#f1f5f9", zorder=0, lw=0)
    if highlight:
        ax.axvspan(highlight[0], highlight[1], color="#fde68a", alpha=0.6, zorder=0, lw=0)
    for n in notes:
        ax.add_patch(
            Rectangle(
                (n.start, n.pitch - 0.4), max(n.end - n.start, 0.03), 0.8,
                facecolor=color, edgecolor="#9a3412", lw=0.5, zorder=2,
            )
        )  # fmt: skip
    ax.set_xlim(0, end)
    ax.set_ylim(lo - 0.5, hi + 0.5)
    ticks = [p for p in range(lo, hi + 1) if p % 12 in (0, 7)]
    ax.set_yticks(ticks, [note_name(p) for p in ticks])
    ax.set_xlabel("time (s)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    if not notes:
        ax.text(end / 2, (lo + hi) / 2, "(no notes)", ha="center", va="center", color="#64748b")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
