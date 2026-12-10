from pathlib import Path

import pytest

from melody_gen.generate import (
    MAX_TOTAL_SEC,
    Seed,
    _empty_range_message,
    build_prompt,
    events_to_notes,
    generate,
    load_seed,
    notes_to_events,
)
from melody_gen.midi_utils import Note, read_notes
from melody_gen.samples import melody_notes, write_sample


@pytest.fixture
def ode_midi(tmp_path: Path) -> Path:
    return write_sample("ode_to_joy", tmp_path / "ode.mid")


def test_events_roundtrip():
    notes = [Note(0.0, 0.5, 64), Note(0.5, 1.0, 67), Note(1.25, 2.0, 60)]
    back = events_to_notes(notes_to_events(notes))
    assert [(n.start, n.end, n.pitch) for n in back] == [(n.start, n.end, n.pitch) for n in notes]


def test_events_to_notes_filters_instrument():
    ev = notes_to_events([Note(0, 1, 60)], instrument=0) + notes_to_events(
        [Note(0.5, 1, 40)], instrument=33
    )
    assert [n.pitch for n in events_to_notes(ev, instrument=0)] == [60]
    assert len(events_to_notes(ev)) == 2


def test_load_seed_clips_and_shifts(ode_midi):
    seed = load_seed(ode_midi, start_sec=2.0, length_sec=4.0)
    assert seed.length_sec == 4.0
    assert seed.notes[0].start == pytest.approx(0.0)
    assert all(0 <= n.start < 4.0 and n.end <= 4.0 + 1e-6 for n in seed.notes)
    assert seed.notes[0].pitch == 67  # 第 5 個音（2.0 秒）是 G4


@pytest.mark.parametrize(("start", "length"), [(-1, 4), (0, 0), (0, 999)])
def test_load_seed_rejects_bad_ranges(ode_midi, start, length):
    with pytest.raises(ValueError):
        load_seed(ode_midi, start, length)


def test_load_seed_empty_range_explains(ode_midi):
    with pytest.raises(ValueError, match="沒有音符"):
        load_seed(ode_midi, 500, 5)


def test_empty_range_message_names_song_and_suggests_start():
    notes = [Note(12.3, 13, 60), Note(200, 341.6, 62)]
    msg = _empty_range_message(notes, 0.13, 10.0, "雪の華")
    assert "「雪の華」" in msg
    assert "0.13～10.13 秒" in msg
    assert "建議把起點改成 12 秒" in msg
    assert "前奏" in msg


def test_empty_range_message_after_last_note_suggests_earlier_start():
    notes = [Note(1, 2, 60), Note(20, 30, 62)]
    msg = _empty_range_message(notes, 100, 10.0, "song")
    assert "100～110 秒" in msg
    assert "往前移到 20 秒" in msg
    assert "前奏" not in msg


def test_load_seed_empty_range_uses_song_name(ode_midi):
    with pytest.raises(ValueError, match="「我的歌」"):
        load_seed(ode_midi, 500, 5, name="我的歌")


def test_build_prompt_concatenates_in_order():
    a = Seed([Note(0, 1, 60)], 2.0)
    b = Seed([Note(0, 1, 70)], 3.0)
    notes, end = build_prompt([a, b])
    assert [n.pitch for n in notes] == [60, 70]
    assert notes[1].start == pytest.approx(2.5)  # 2 秒 + 0.5 秒間隔
    assert end == pytest.approx(6.0)


def test_build_prompt_requires_seed():
    with pytest.raises(ValueError):
        build_prompt([])


def test_generate_rejects_too_long_before_loading_model():
    seed = Seed(melody_notes("ode_to_joy"), 30.0)
    with pytest.raises(ValueError, match="超過"):
        generate([seed, seed, seed], length_sec=20, model=object())


@pytest.mark.slow
@pytest.mark.gpu
def test_generate_real_model_produces_monophonic_midi(ode_midi, tmp_path):
    seeds = [load_seed(ode_midi, 0, 8)]
    results = generate(seeds, length_sec=8, top_p=0.95, seed=1, n_candidates=2, out_dir=tmp_path)
    assert len(results) == 2
    for r in results:
        assert r.notes, "應該生成出音符"
        assert r.midi_path is not None and r.midi_path.exists()
        back = read_notes(r.midi_path)
        assert len(back) == len(r.notes)
        for a, b in zip(r.notes, r.notes[1:], strict=False):
            assert a.end <= b.start + 1e-6  # 單旋律：不重疊
        assert all(48 <= n.pitch <= 84 for n in r.notes)
        assert max(n.end for n in r.notes) <= 8.0 + 1e-6
    assert MAX_TOTAL_SEC < 100


# ---------------------------------------------------------------- 不需要 GPU 的生成邏輯測試


def _fake_model():
    from types import SimpleNamespace

    from anticipation.vocab import VOCAB_SIZE

    return SimpleNamespace(device="cpu", config=SimpleNamespace(vocab_size=VOCAB_SIZE))


def test_generate_keeps_only_newly_generated_notes(monkeypatch, tmp_path):
    import anticipation.sample

    seed = Seed([Note(0, 0.5, 60), Note(0.5, 1.0, 62)], 2.0)
    start = 2.5  # 種子 2 秒 + 0.5 秒間隔

    def fake_amt(model, start_time, end_time, inputs=None, controls=None, top_p=1.0, **kw):
        assert start_time == pytest.approx(start)
        new = [Note(start + 0.0, start + 0.4, 70), Note(start + 1.0, start + 1.5, 72)]
        other_instrument = notes_to_events([Note(start + 0.5, start + 0.9, 40)], instrument=33)
        return list(inputs) + notes_to_events(new) + other_instrument

    monkeypatch.setattr(anticipation.sample, "generate", fake_amt)
    [res] = generate([seed], length_sec=4, n_candidates=1, model=_fake_model(), out_dir=tmp_path)
    assert [(n.start, n.pitch) for n in res.notes] == [(0.0, 70), (1.0, 72)]
    assert res.midi_path is not None and res.midi_path.exists()


def test_generate_retries_when_nothing_generated(monkeypatch):
    import anticipation.sample

    calls = []

    def fake_amt(model, start_time, end_time, inputs=None, **kw):
        calls.append(1)
        if len(calls) < 2:
            return list(inputs)  # 第一次什麼都沒生成
        return list(inputs) + notes_to_events([Note(start_time + 0.1, start_time + 0.5, 65)])

    monkeypatch.setattr(anticipation.sample, "generate", fake_amt)
    [res] = generate(
        [Seed([Note(0, 1, 60)], 1.0)], length_sec=3, n_candidates=1, model=_fake_model()
    )
    assert len(calls) == 2
    assert [n.pitch for n in res.notes] == [65]


def test_melody_mask_allows_only_one_instrument_in_range():
    import torch
    from anticipation.vocab import NOTE_OFFSET, TIME_OFFSET, VOCAB_SIZE

    from melody_gen.generate import _MelodyOnlyModel

    class Zero:
        device = "cpu"
        config = _fake_model().config

        def __call__(self, ids):
            from types import SimpleNamespace

            return SimpleNamespace(logits=torch.zeros(1, ids.shape[1], VOCAB_SIZE))

    masked = _MelodyOnlyModel(Zero(), instrument=0, min_pitch=48, max_pitch=84)
    logits = masked(torch.zeros(1, 3, dtype=torch.long)).logits[0, -1]
    assert logits[NOTE_OFFSET + 60] == 0  # 鋼琴 C4
    assert logits[NOTE_OFFSET + 48] == 0 and logits[NOTE_OFFSET + 84] == 0
    assert logits[NOTE_OFFSET + 47] == -float("inf")  # 音域外
    assert logits[NOTE_OFFSET + 85] == -float("inf")
    assert logits[NOTE_OFFSET + 33 * 128 + 60] == -float("inf")  # 其他樂器
    assert logits[NOTE_OFFSET + 128 * 128 + 36] == -float("inf")  # 鼓
    assert logits[TIME_OFFSET + 10] == 0  # 時間 token 不受影響


# ---------------------------------------------------------------- 多生成幾段再挑選


def _drafts_fake_amt(drafts):
    """每呼叫一次回傳下一份草稿（音符的相對時間、音高）。"""
    calls = []

    def fake_amt(model, start_time, end_time, inputs=None, **kw):
        notes = drafts[len(calls) % len(drafts)]
        calls.append(1)
        shifted = [Note(start_time + n.start, start_time + n.end, n.pitch) for n in notes]
        return list(inputs) + notes_to_events(shifted)

    return fake_amt, calls


def _good(length=6.0):
    pitches = [60, 62, 64, 62, 64, 65, 67, 65, 64, 62, 60, 62]
    return [Note(i * 0.5, i * 0.5 + 0.45, pitches[i % 12]) for i in range(int(length / 0.5))]


def _bad():
    # 只在開頭有幾個亂跳的音，後面全是空白
    return [Note(0.0, 0.2, 50), Note(0.3, 0.5, 83), Note(0.6, 0.8, 61), Note(0.9, 1.1, 78)]


def test_oversample_generates_more_drafts_and_keeps_the_best(monkeypatch, tmp_path):
    import anticipation.sample

    fake_amt, calls = _drafts_fake_amt([_bad(), _bad(), _good(), _bad()])
    monkeypatch.setattr(anticipation.sample, "generate", fake_amt)
    seed = Seed([Note(0, 0.5, 60), Note(0.5, 1.0, 62)], 1.0)
    results = generate(
        [seed], length_sec=6, n_candidates=2, oversample=2, model=_fake_model(), out_dir=tmp_path
    )
    assert len(calls) == 4  # 2 個候選 × 2 倍
    assert len(results) == 2
    assert [n.pitch for n in results[0].notes] == [n.pitch for n in _good()]  # 最好的排第一
    assert results[0].midi_path == tmp_path / "candidate_1.mid"
    assert sorted(p.name for p in tmp_path.glob("*.mid")) == ["candidate_1.mid", "candidate_2.mid"]


def test_oversample_1_keeps_generation_order(monkeypatch):
    import anticipation.sample

    fake_amt, calls = _drafts_fake_amt([_bad(), _good()])
    monkeypatch.setattr(anticipation.sample, "generate", fake_amt)
    seed = Seed([Note(0, 1, 60)], 1.0)
    results = generate([seed], length_sec=6, n_candidates=2, oversample=1, model=_fake_model())
    assert len(calls) == 2
    assert [n.pitch for n in results[0].notes] == [n.pitch for n in _bad()]


def test_oversample_total_is_capped(monkeypatch):
    import anticipation.sample

    from melody_gen.generate import MAX_DRAFTS

    fake_amt, calls = _drafts_fake_amt([_good()])
    monkeypatch.setattr(anticipation.sample, "generate", fake_amt)
    seed = Seed([Note(0, 1, 60)], 1.0)
    results = generate([seed], length_sec=6, n_candidates=5, oversample=5, model=_fake_model())
    assert len(calls) == MAX_DRAFTS and len(results) == 5


def test_oversample_reports_progress_for_every_draft(monkeypatch):
    import anticipation.sample

    fake_amt, _ = _drafts_fake_amt([_good()])
    monkeypatch.setattr(anticipation.sample, "generate", fake_amt)
    messages = []
    generate(
        [Seed([Note(0, 1, 60)], 1.0)], length_sec=6, n_candidates=1, oversample=3,
        model=_fake_model(), progress=lambda f, m: messages.append(m),
    )  # fmt: skip
    assert any("1/3" in m for m in messages) and any("3/3" in m for m in messages)
    assert any("挑選" in m for m in messages)


@pytest.mark.parametrize("bad", [0, 6, -1])
def test_oversample_out_of_range_is_rejected(bad):
    with pytest.raises(ValueError, match="oversample|倍"):
        generate([Seed([Note(0, 1, 60)], 1.0)], length_sec=6, oversample=bad, model=_fake_model())
