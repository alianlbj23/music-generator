import random

import pytest

from melody_gen.midi_utils import Note
from melody_gen.similarity import cardinality_score, compare


def _melody(seed: int, n: int = 48, step: float = 0.25) -> list[Note]:
    """產生一段可重現的隨機單旋律（每 step 秒一個音）。"""
    rng = random.Random(seed)
    notes, t, pitch = [], 0.0, 64
    for _ in range(n):
        pitch = max(48, min(84, pitch + rng.choice([-4, -2, -1, 0, 1, 2, 3, 5])))
        dur = rng.choice([1, 1, 2]) * step
        notes.append(Note(t, t + dur, pitch))
        t += dur
    return notes


def test_cardinality_score_paper_definition():
    # |(q+t) ∩ r| / max(|q|, |r|)：q 有 3 點、r 有 4 點，其中 3 點可由同一平移對上
    q = [(0, 60), (1, 62), (2, 64)]
    r = [(10, 65), (11, 67), (12, 69), (13, 50)]
    assert cardinality_score(q, r) == pytest.approx(3 / 4)


def test_cardinality_score_is_symmetric_and_self_is_one():
    q = [(0, 60), (1, 62), (2, 64), (4, 60)]
    r = [(0, 60), (2, 61), (3, 64)]
    assert cardinality_score(q, r) == pytest.approx(cardinality_score(r, q))
    assert cardinality_score(q, q) == pytest.approx(1.0)


def test_cardinality_score_empty_is_zero():
    assert cardinality_score([], [(0, 60)]) == 0.0


def test_self_similarity_is_close_to_one():
    mel = _melody(1)
    [res] = compare(mel, {"self": mel})
    assert res.name == "self"
    assert res.score == pytest.approx(1.0)


def test_transposed_copy_is_close_to_one():
    mel = _melody(2)
    transposed = [Note(n.start, n.end, n.pitch + 5) for n in mel]
    [res] = compare(transposed, {"orig": mel})
    assert res.score > 0.95


def test_copy_with_time_offset_is_close_to_one():
    mel = _melody(3)
    shifted = [Note(n.start + 3.37, n.end + 3.37, n.pitch - 3) for n in mel]
    [res] = compare(shifted, {"orig": mel})
    assert res.score > 0.9
    assert res.reference_start_sec is not None


def test_unrelated_melody_is_low():
    a = _melody(10)
    b = _melody(99, step=0.3)
    [res] = compare(a, {"other": b})
    assert res.score < 0.4


def test_returns_one_result_per_reference_in_order():
    a = _melody(1)
    results = compare(a, {"x": _melody(5), "y": a})
    assert [r.name for r in results] == ["x", "y"]
    assert results[1].score > results[0].score


def test_sparse_windows_do_not_trigger_trivial_matches():
    # 只有 2 個音：任何兩點在平移下都能對上，不能因此報 1.0
    gen = [Note(0.0, 0.5, 60), Note(1.0, 1.5, 67)]
    ref = [Note(5.0, 5.5, 40), Note(6.0, 6.5, 47)]
    [res] = compare(gen, {"r": ref})
    assert res.score == 0.0
    assert res.generated_start_sec is None


def test_empty_reference_gives_zero():
    [res] = compare(_melody(1), {"empty": []})
    assert res.score == 0.0


@pytest.mark.parametrize("jitter", [0.03, 0.06])
def test_copy_with_transcription_timing_jitter_is_still_high(jitter):
    # 轉譜的起音時間常有數十毫秒誤差：照抄＋移調的版本仍應遠高於門檻
    mel = _melody(4)
    rng = random.Random(7)
    jittered = []
    for n in mel:
        d = rng.uniform(-jitter, jitter)
        jittered.append(Note(n.start + d, n.end + d, n.pitch + 2))
    [res] = compare(jittered, {"orig": mel})
    assert res.score > 0.85


def test_unrelated_melodies_stay_low_across_seeds():
    scores = [compare(_melody(s), {"o": _melody(s + 100, step=0.3)})[0].score for s in range(5)]
    assert max(scores) < 0.45
