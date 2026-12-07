from pathlib import Path

import pytest

from melody_gen.generate import (
    MAX_TOTAL_SEC,
    Seed,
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
