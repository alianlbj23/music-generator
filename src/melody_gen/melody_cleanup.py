"""整理轉譜出來的單旋律：接回被切碎的長音、刪掉極短的雜音、修正八度誤判。

人聲轉譜（YourMT3+）的結果常有三種問題，直接拿去當種子會讓模型跟著亂：
1. 一個長音被切成好幾段同音高的碎片。
2. 滑音、氣音被轉成只有幾十毫秒的雜音。
3. 單一個音被判成高或低一個八度。

這裡的修正都刻意保守：寧可少修，也不要改掉真正的旋律。
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median

from melody_gen.midi_utils import Note

MIN_NOTE_SEC = 0.06  # 比這個短的音視為雜音
MERGE_GAP_SEC = 0.05  # 同音高、間隔不超過這個值的音視為同一個音
OCTAVE_NEIGHBORS = 3  # 判斷八度誤判時，前後各看幾個音
OCTAVE_MIN_JUMP = 9  # 和前後音都差這麼多半音以上，才可能是八度誤判


def _drop_blips_and_merge(notes: Sequence[Note]) -> list[Note]:
    out: list[Note] = []
    removed = 0.0  # 上一個保留的音之後，被刪掉的雜音總長度
    for n in sorted(notes, key=lambda x: (x.start, x.pitch)):
        if n.end - n.start < MIN_NOTE_SEC:
            removed += n.end - n.start
            continue
        if out and out[-1].pitch == n.pitch and n.start - out[-1].end - removed <= MERGE_GAP_SEC:
            prev = out[-1]
            out[-1] = Note(prev.start, max(prev.end, n.end), prev.pitch, prev.velocity)
        else:
            out.append(n)
        removed = 0.0
    return out


def _fix_octave_errors(notes: Sequence[Note]) -> list[Note]:
    out = list(notes)
    for i, n in enumerate(notes):
        if i == 0 or i == len(notes) - 1:
            continue  # 頭尾只有單邊的音可以參考，不動
        prev_pitch, next_pitch = notes[i - 1].pitch, notes[i + 1].pitch
        same_side = (n.pitch - prev_pitch) * (n.pitch - next_pitch) > 0
        if (
            not same_side
            or min(abs(n.pitch - prev_pitch), abs(n.pitch - next_pitch)) < OCTAVE_MIN_JUMP
        ):
            continue  # 不是「單獨跳出去又跳回來」的音
        around = notes[max(0, i - OCTAVE_NEIGHBORS) : i] + notes[i + 1 : i + 1 + OCTAVE_NEIGHBORS]
        center = median(x.pitch for x in around)
        shift = 12 * round((center - n.pitch) / 12)
        if shift and abs(n.pitch + shift - center) < abs(n.pitch - center):
            out[i] = Note(n.start, n.end, n.pitch + shift, n.velocity)
    return out


def clean_melody(notes: Sequence[Note]) -> list[Note]:
    """整理單旋律（輸入應該已經是單旋律）。回傳新的串列，依開始時間排序。"""
    # 八度修正後不再合併：被拉回來的音原本就是獨立唱出的一個音，
    # 即使和前一個音同音高也不能黏在一起
    return _fix_octave_errors(_drop_blips_and_merge(notes))
