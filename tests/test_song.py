"""整首歌模式：取樣限制、節拍量化、曲式組裝、伴奏。用假模型（均勻機率），不需要下載 AMT。"""

from types import SimpleNamespace

import numpy as np
import pytest

from melody_gen.accompany import choose_chords, write_arrangement
from melody_gen.midi_utils import Note, read_notes
from melody_gen.rhythm import Grid, choose_tempo_octave, downbeat_phase, grid_for_bpm, quantize
from melody_gen.sampler import PAD_TICKS, AmtSampler, Event, NoteRule, pad_events
from melody_gen.song import (
    CHORUS,
    SongSettings,
    Tonality,
    _sample_phrase,
    generate_song,
    section_score,
    song_form,
)

torch = pytest.importorskip("torch")


class UniformModel:
    """假的 AMT：每個 token 機率一樣；記錄 KV cache 有沒有被沿用。"""

    def __init__(self):
        from anticipation.vocab import VOCAB_SIZE

        self.vocab = VOCAB_SIZE
        self.device = torch.device("cpu")
        self.seen = 0

    def __call__(self, input_ids, cache=None, use_cache=True, logits_to_keep=0):
        n = input_ids.shape[1]
        past = cache or 0
        self.seen = past + n
        kept = logits_to_keep or n
        return SimpleNamespace(logits=torch.zeros(1, kept, self.vocab), cache=past + n)


GRID = Grid(20)  # 75 BPM：16 分音符 = 200 毫秒
C_MAJOR = Tonality(0, "major")


def _phrase(seed: int = 0, cadence=(0,)) -> list[Event]:
    sampler = AmtSampler(UniformModel(), seed=seed)
    sampler.start([Event(0, GRID.beat, 60)])
    pitches = frozenset(p for p in range(55, 80) if p % 12 in C_MAJOR.scale_pcs())
    return _sample_phrase(
        sampler, GRID, GRID.bar, 3 * GRID.bar, pitches, frozenset(cadence), rest_steps=4
    )


# ---------------------------------------------------------------- 取樣限制


def test_pad_events_inserts_rest_every_second():
    out = pad_events([Event(0, 10, 60), Event(350, 10, 62)])
    rests = [e.onset for e in out if e.pitch is None]
    assert rests == [100, 200, 300]


@pytest.mark.parametrize("seed", range(5))
def test_phrase_obeys_grid_key_monophony_and_cadence(seed):
    notes = _phrase(seed)
    assert notes
    stop = 3 * GRID.bar - 4 * GRID.step
    for a, b in zip(notes, notes[1:], strict=False):
        assert a.onset + a.dur <= b.onset  # 單旋律：前一個音結束才開始下一個
    for n in notes:
        assert n.onset % GRID.step == 0 and n.dur % GRID.step == 0  # 都在格線上
        assert n.pitch % 12 in C_MAJOR.scale_pcs()  # 調內音
        assert GRID.bar <= n.onset < stop
    last = notes[-1]
    assert last.pitch % 12 == 0  # 句尾落在主音
    assert last.onset + last.dur == stop  # 句尾音延到換氣前
    assert last.dur >= GRID.beat


def test_phrase_has_no_long_silence_inside():
    for seed in range(5):
        notes = _phrase(seed)
        for a, b in zip(notes, notes[1:], strict=False):
            assert b.onset - (a.onset + a.dur) <= 1.5 * GRID.beat


def test_rest_tokens_follow_training_rule():
    """REST 只能出現在前一個事件之後剛好 1 秒的位置（和訓練資料一樣）。"""
    sampler = AmtSampler(UniformModel(), seed=3)
    sampler.start([Event(0, 400, 60)])  # 一個 4 秒的長音：中間一定要有 REST
    rule = NoteRule(400, 600, GRID.step, frozenset([60, 62]), [GRID.step])
    sampler.sample_note(rule)
    prev = 0
    for e in sampler.events:
        assert e.onset - prev <= PAD_TICKS
        if e.pitch is None:
            assert e.onset - prev == PAD_TICKS
        prev = e.onset


def test_kv_cache_is_reused():
    model = UniformModel()
    sampler = AmtSampler(model, seed=1)
    sampler.start([Event(0, 20, 60), Event(40, 20, 62)])
    before = model.seen
    sampler.sample_note(NoteRule(60, 200, 20, frozenset([64]), [20]))
    assert model.seen == before + 3  # 只多算了新的 3 個 token


# ---------------------------------------------------------------- 節拍


def test_grid_tempos_are_exact_on_10ms_ticks():
    for bpm in (58, 68, 76, 92, 120, 128, 150, 180):
        g = grid_for_bpm(bpm)
        assert abs(g.bpm - bpm) / bpm < 0.045
        assert g.step * 4 * g.bpm == pytest.approx(6000)


def _melody(ioi: float, count: int = 80) -> list[Note]:
    return [Note(1.0 + i * ioi, 1.0 + i * ioi + ioi * 0.9, 60 + i % 5) for i in range(count)]


def test_ballad_detected_at_double_time_uses_half_tempo():
    """librosa 把 65 BPM 的慢歌抓成 130：旋律以 8 分音符為主，應該選回 65。"""
    beats = np.arange(0.0, 60.0, 60 / 130)
    chosen = choose_tempo_octave(beats, _melody(60 / 65 / 2))
    assert 60 / np.median(np.diff(chosen)) == pytest.approx(65, rel=0.02)


def test_uptempo_song_with_sixteenths_keeps_fast_tempo():
    """140 BPM 的快歌，旋律有很多 16 分音符：用一半的速度格線放不下，維持 140。"""
    beats = np.arange(0.0, 60.0, 60 / 140)
    chosen = choose_tempo_octave(beats, _melody(60 / 140 / 4))
    assert 60 / np.median(np.diff(chosen)) == pytest.approx(140, rel=0.02)


def test_half_tempo_picks_beats_aligned_with_melody():
    beats = np.arange(0.0, 60.0, 0.4)  # 150 BPM
    # 旋律的長音都落在奇數拍點（0.4、1.2、2.0…）上
    notes = [Note(0.4 + i * 0.8, 0.4 + i * 0.8 + 0.7, 60 + i % 3) for i in range(40)]
    chosen = choose_tempo_octave(beats, notes)
    assert chosen[0] == pytest.approx(0.4)


def test_downbeat_phase_prefers_long_notes_on_strong_beats():
    # 長音都落在第 1、5、9 拍（相位 1）
    starts = [1, 2, 3, 5, 6, 7, 9]
    durs = [1, 1, 2, 1, 1, 2, 4]
    durs = [4 if s in (1, 5, 9) else d for s, d in zip(starts, durs, strict=True)]
    assert downbeat_phase(starts, durs) == 1


def test_quantize_snaps_jittered_notes_to_grid():
    beat_sec = 0.8  # 75 BPM
    beats = np.arange(0, 20, beat_sec)
    rng = np.random.default_rng(0)
    notes = []
    for i in range(16):
        t = 4 * beat_sec + i * beat_sec / 2 + rng.normal(0, 0.02)
        notes.append(Note(t, t + beat_sec / 2 - 0.05, 60 + i % 5))
    q = quantize(notes, beats, GRID)
    assert len(q.events) == 16
    assert all(e.onset % (2 * GRID.step) == 0 for e in q.events)  # 8 分音符位置
    assert q.events[0].onset % GRID.bar == 0  # 從小節開頭開始


# ---------------------------------------------------------------- 曲式


def test_song_form_targets_about_three_minutes():
    for bpm in (70, 80, 100, 125):
        g = grid_for_bpm(bpm)
        form = song_form(g.bar * 0.01)
        bars = {"verse": 8, "pre": 4, "chorus": 8, "bridge": 8}
        sec = sum(bars[s.section] for s in form) * g.bar * 0.01
        assert 150 <= sec <= 250, (bpm, sec)
        assert [s.section for s in form].count("chorus") >= 3
        assert form[-1].variant == "final"


def test_generate_song_assembles_full_form():
    seed_events = [Event(i * 2 * GRID.step, 2 * GRID.step, 60 + i % 7) for i in range(32)]
    from melody_gen.rhythm import QuantizedSeed

    seeds = [QuantizedSeed(seed_events, GRID, 4)]
    song = generate_song(UniformModel(), seeds, C_MAJOR, SongSettings(drafts=1), seed=5)
    assert 150 <= song.seconds <= 250
    notes = [e for e in song.events if e.pitch is not None]
    for a, b in zip(notes, notes[1:], strict=False):
        assert a.onset + a.dur <= b.onset
    # 副歌每次出現都一樣（最後一次只改結尾）
    choruses = [(start, end) for slot, start, end in song.form if slot.section == "chorus"]
    first = [
        (e.onset - choruses[0][0], e.pitch)
        for e in notes
        if choruses[0][0] <= e.onset < choruses[0][1]
    ]
    second = [
        (e.onset - choruses[1][0], e.pitch)
        for e in notes
        if choruses[1][0] <= e.onset < choruses[1][1]
    ]
    assert first == second
    # 整首歌結束在主音
    assert notes[-1].pitch % 12 == 0
    # 副歌照抄開頭：a 和 a′ 的第一小節一樣
    chorus = song.sections["chorus"]
    phrase = CHORUS.phrase_bars * GRID.bar
    head_a = [(e.onset, e.pitch) for e in chorus if e.onset < GRID.bar]
    head_a2 = [(e.onset - phrase, e.pitch) for e in chorus if phrase <= e.onset < phrase + GRID.bar]
    assert head_a and head_a == head_a2


def test_section_score_rejects_stuck_melody():
    stuck = [Event(i * GRID.beat, GRID.beat, 60) for i in range(32)]
    moving = [
        Event(i * GRID.beat, GRID.beat, [60, 62, 64, 65, 67, 65, 64, 62][i % 8]) for i in range(32)
    ]
    assert section_score(stuck, GRID, 8) < section_score(moving, GRID, 8)


# ---------------------------------------------------------------- 伴奏


def test_chords_follow_melody_and_forced_cadence(tmp_path):
    # 第 1 小節 C-E-G、第 2 小節 G-B-D、第 3 小節 F-A-C
    melody = []
    for bar, pcs in enumerate([(60, 64, 67, 64), (67, 71, 74, 71), (65, 69, 72, 69)]):
        for i, p in enumerate(pcs):
            melody.append(Event(bar * GRID.bar + i * GRID.beat, GRID.beat, p))
    chords = choose_chords(melody, GRID, 4, tonic=0, mode="major", forced={3: "I"})
    assert [c.name for c in chords] == ["I", "V", "IV", "I"]
    path = write_arrangement(melody, chords, GRID, 0, tmp_path / "arr.mid")
    notes = read_notes(path)
    assert len(notes) > len(melody)  # 有和弦和貝斯
