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
    PRE,
    VERSE,
    CopyCheck,
    SongSettings,
    Tonality,
    _onset_filter,
    _Phrase,
    _pitch_filter,
    _sample_phrase,
    chorus_fails,
    chorus_lift,
    generate_song,
    section_fails,
    section_score,
    song_form,
    voice_for,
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


def _phrase(seed: int = 0, cadence=(0,), rest_steps=4, zone_beats=2.0) -> list[Event]:
    sampler = AmtSampler(UniformModel(), seed=seed)
    sampler.start([Event(0, GRID.beat, 60)])
    pitches = frozenset(p for p in range(55, 80) if p % 12 in C_MAJOR.scale_pcs())
    ph = _Phrase(
        start=GRID.bar, end=3 * GRID.bar, pitches=pitches, cadence=frozenset(cadence),
        rest_steps=rest_steps, zone_beats=zone_beats,
    )  # fmt: skip
    return _sample_phrase(sampler, GRID, ph)


# ---------------------------------------------------------------- 取樣限制


def test_pad_events_inserts_rest_every_second():
    out = pad_events([Event(0, 10, 60), Event(350, 10, 62)])
    rests = [e.onset for e in out if e.pitch is None]
    assert rests == [100, 200, 300]


@pytest.mark.parametrize("seed", range(8))
def test_phrase_obeys_grid_key_monophony_and_cadence(seed):
    rest = (2, 4, 6)[seed % 3]
    notes = _phrase(seed, rest_steps=rest, zone_beats=(1.0, 1.5, 2.0)[seed % 3])
    assert notes
    stop = 3 * GRID.bar - rest * GRID.step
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
    assert last.onset % (2 * GRID.step) == 0  # 句尾音不在 16 分反拍上


@pytest.mark.parametrize("seed", range(8))
def test_phrase_melodic_rules(seed):
    """同音最多連 3 個、不會只在兩個音之間來回、跳進後反向級進、16 分音符不會一直連。"""
    notes = _phrase(seed)
    pitches = [n.pitch for n in notes]
    runs, run = [], 1
    for a, b in zip(pitches, pitches[1:], strict=False):
        run = run + 1 if a == b else 1
        runs.append(run)
    assert max(runs, default=1) <= 3
    for i in range(len(pitches) - 4):
        assert len(set(pitches[i : i + 5])) >= 3 or i + 5 >= len(pitches)
    steps = [b - a for a, b in zip(pitches, pitches[1:], strict=False)]
    for a, b in zip(steps, steps[1:-1], strict=False):  # 句尾音另外處理，不檢查
        assert abs(a) <= 7
        if abs(a) >= 5:
            assert a * b < 0 and abs(b) <= 3
    sixteenth_runs = 0
    for n in notes[:-1]:
        sixteenth_runs = sixteenth_runs + 1 if n.dur == GRID.step else 0
        assert sixteenth_runs <= 4


def test_first_note_of_phrase_enters_by_beat_two():
    for seed in range(8):
        assert _phrase(seed)[0].onset <= GRID.bar + GRID.beat


def test_phrase_does_not_swallow_strong_beats():
    """樂句中間的休止蓋過第 1、3 拍時，最晚在一個 8 分音符內進來。"""
    half = GRID.bar // 2
    for seed in range(8):
        notes = _phrase(seed)
        for a, b in zip(notes, notes[1:], strict=False):
            end = a.onset + a.dur
            for h in range(-(-end // half) * half, b.onset, half):
                assert b.onset - h <= 2 * GRID.step


def test_pitch_filter_breaks_two_note_oscillation_and_long_runs():
    cands = frozenset(range(55, 80))
    osc = [Event(i * 40, 40, p) for i, p in enumerate([64, 65, 64, 65])]
    assert not _pitch_filter(osc, cands, 40, GRID) & {64, 65}
    same = [Event(i * 40, 40, 64) for i in range(3)]
    assert 64 not in _pitch_filter(same, cands, 40, GRID)
    leap = [Event(0, 40, 60), Event(40, 40, 67)]
    assert _pitch_filter(leap, cands, 40, GRID) <= {64, 65, 66}
    cadence = _pitch_filter([Event(0, 40, 64)], cands, 80, GRID, frozenset([0]))
    assert cadence == {60}  # 最近的主音


def test_onset_filter_limits_offbeat_chains():
    off = [Event(20, 20, 60), Event(60, 20, 62)]  # 兩個都在 16 分反拍
    out = _onset_filter([100, 120, 140], off, GRID, in_phrase=False, cadence_zone=10_000)
    assert out == [120]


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
    for bpm in (64, 72, 80, 95, 110, 125):
        g = grid_for_bpm(bpm)
        form = song_form(g.bar * 0.01)
        sec = sum(s.length_bars() for s in form) * g.bar * 0.01
        assert 165 <= sec <= 235, (bpm, sec)
        sections = [s.section for s in form]
        assert sections.count("chorus") >= 3
        assert sections[0] == "intro" and sections[-1] == "outro"
        assert form[-3].variant == "final"


def _fake_song(seed=5):
    seed_events = [Event(i * 2 * GRID.step, 2 * GRID.step, 60 + i % 7) for i in range(32)]
    from melody_gen.rhythm import QuantizedSeed

    seeds = [QuantizedSeed(seed_events, GRID, 4)]
    return generate_song(UniformModel(), seeds, C_MAJOR, SongSettings(drafts=2), seed=seed)


def test_generate_song_assembles_full_form():
    song = _fake_song()
    assert 165 <= song.seconds <= 235
    notes = [e for e in song.events if e.pitch is not None]
    for a, b in zip(notes, notes[1:], strict=False):
        assert a.onset + a.dur <= b.onset
    slots = {slot.section: (s, e) for slot, s, e in song.form}
    # 前奏、間奏沒有旋律
    for name in ("intro", "inter"):
        if name in slots:
            s, e = slots[name]
            assert not [n for n in notes if s <= n.onset < e]
    # 前兩次副歌一模一樣
    choruses = [(s, e) for slot, s, e in song.form if slot.section == "chorus"]

    def body(s, e):
        return [(n.onset - s, n.pitch) for n in notes if s <= n.onset < e]

    assert body(*choruses[0]) == body(*choruses[1])
    # 最後的副歌升調
    final = next((slot, s, e) for slot, s, e in song.form if slot.variant == "final")
    if final[0].transpose:
        first = body(*choruses[0])[:-1]
        last = body(final[1], final[2])[:-1]
        assert [p + final[0].transpose for _, p in first] == [p for _, p in last]
    # 整首歌結束在（升調後的）主音，而且是長音
    end_tonic = (0 + final[0].transpose) % 12
    assert notes[-1].pitch % 12 == end_tonic
    assert notes[-1].dur >= 4 * GRID.beat
    # 最後的副歌停在三級或五級，由尾句解決
    final_last = [n for n in notes if final[1] <= n.onset < final[2]][-1]
    assert (final_last.pitch - final[0].transpose) % 12 in {4, 7}
    # 升調後也不超過音域上限
    voice = voice_for([60 + i % 7 for i in range(32)], SongSettings())
    assert max(n.pitch for n in notes) <= voice.top
    # 副歌照抄開頭：a 和 a′ 的第一小節一樣
    chorus = song.sections["chorus"]
    phrase = CHORUS.phrase_bars * GRID.bar
    head_a = [(e.onset, e.pitch) for e in chorus if e.onset < GRID.bar]
    head_a2 = [(e.onset - phrase, e.pitch) for e in chorus if phrase <= e.onset < phrase + GRID.bar]
    assert head_a and head_a == head_a2


def test_second_verse_keeps_motif_rhythm_and_cadences():
    song = _fake_song(seed=9)
    verse = [n for n in song.sections["verse"] if n.pitch is not None]
    v2 = next((s, e) for slot, s, e in song.form if slot.variant == "v2")
    notes = [n for n in song.events if n.pitch is not None and v2[0] <= n.onset < v2[1]]
    rel = [(n.onset - v2[0], n.dur) for n in notes]
    assert rel == [(n.onset, n.dur) for n in verse]  # 節奏一樣
    front = [(n.onset - v2[0], n.pitch) for n in notes if n.onset - v2[0] < GRID.bar]
    assert front == [(n.onset, n.pitch) for n in verse if n.onset < GRID.bar]  # 第一小節是動機
    phrase = VERSE.phrase_bars * GRID.bar
    for i in range(len(VERSE.phrases)):  # 每句的句尾音照舊
        src = [n for n in verse if i * phrase <= n.onset < (i + 1) * phrase]
        new = [n for n in notes if i * phrase <= n.onset - v2[0] < (i + 1) * phrase]
        if src:
            assert new[-1].pitch == src[-1].pitch


def test_section_score_rejects_stuck_melody():
    stuck = [Event(i * GRID.beat, GRID.beat, [64, 65][i % 2]) for i in range(32)]
    moving = [
        Event(i * GRID.beat, GRID.beat, [60, 62, 64, 65, 67, 65, 64, 62][i % 8]) for i in range(32)
    ]
    assert section_score(stuck, GRID, VERSE) < 0.5 * section_score(moving, GRID, VERSE)


def test_chorus_lift_requires_higher_chorus():
    verse = [Event(i * GRID.beat, GRID.beat, 60 + i % 5) for i in range(32)]
    flat = [Event(i * GRID.beat, GRID.beat, 60 + i % 5) for i in range(32)]
    lifted = [Event(i * GRID.beat, GRID.beat, 64 + i % 6) for i in range(32)]
    assert chorus_lift(flat, verse, GRID) < 0.2 < chorus_lift(lifted, verse, GRID)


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


def test_voice_range_is_planned_top_down():
    seed = [57, 60, 62, 64, 67] * 4 + [69] * 4
    voice = voice_for(seed, SongSettings())
    assert voice.chorus_top == 69 + 5  # 不知道原曲音域：副歌最高比種子高音高 5 個半音
    assert voice.top == voice.chorus_top + 2  # 最後的副歌升 2 個半音
    assert voice.verse_top < voice.pre_top < voice.chorus_top
    assert voice_for([*seed, 84], SongSettings()).top == voice.top  # 單一個轉譜錯的高音不算
    assert voice_for(seed, SongSettings(), headroom=1).chorus_top == 69 + 3  # 至少 3
    assert voice_for(seed, SongSettings(), headroom=8).chorus_top == 69 + 8
    assert voice_for([70, 74, 79, 82, 84] * 4, SongSettings()).top == 79  # 最多 G5


def test_headroom_compares_whole_song_with_seed():
    from melody_gen.fullsong import headroom
    from melody_gen.rhythm import QuantizedSeed

    seed = QuantizedSeed([Event(i * 50, 50, 60 + i % 5) for i in range(20)], GRID, 4)
    ref = [Note(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate([60, 62, 64, 67, 71] * 20)]
    assert headroom([seed], {"a": ref}) == 71 - 64


def _chorus_like(grid, pitches_per_bar, dur_steps):
    out = []
    for bar, pitches in enumerate(pitches_per_bar):
        t = bar * grid.bar
        for p in pitches:
            out.append(Event(t, dur_steps * grid.step, p))
            t += dur_steps * grid.step
    return out


def test_chorus_gate_rejects_narrow_dense_chorus():
    verse = _chorus_like(GRID, [[60, 62, 64, 62]] * 8, 4)
    narrow = _chorus_like(GRID, [[64, 65, 67, 65, 64, 65, 67, 65]] * 8, 2)
    fails = chorus_fails(narrow, verse, (), GRID)
    assert "音域太窄" in fails and "音比主歌密" in fails and "沒有跳上高點的長音" in fails
    good_bars = [[67, 72], [71, 69, 67], [64, 69], [72, 71]] * 2
    good = []
    for bar, pitches in enumerate(good_bars):
        t = bar * GRID.bar
        durs = [GRID.bar // len(pitches)] * len(pitches)
        for p, d in zip(pitches, durs, strict=True):
            good.append(Event(t, d, p))
            t += d
    assert chorus_fails(good, verse, (), GRID) == []


def test_pre_chorus_gate_rejects_verse_rhythm():
    verse = _chorus_like(GRID, [[60, 62, 64, 62]] * 8, 4)
    pre = _chorus_like(GRID, [[62, 64, 65, 64]] * 4, 4)
    assert "節奏型和主歌一樣" in section_fails(pre, PRE, GRID, verse=verse)


def test_third_repeat_of_chorus_phrase_copies_only_half_a_bar():
    song = _fake_song(seed=3)
    chorus = [e for e in song.sections["chorus"] if e.pitch is not None]
    phrase = CHORUS.phrase_bars * GRID.bar
    a1 = [(e.onset, e.pitch) for e in chorus if e.onset < GRID.bar // 2]
    a3 = [
        (e.onset - 3 * phrase, e.pitch)
        for e in chorus
        if 3 * phrase <= e.onset < 3 * phrase + GRID.bar // 2
    ]
    assert a1 and a3[: len(a1)] == a1  # 前半小節照抄（hook 還在），之後由模型重寫


def test_copy_check_catches_shifted_phrase():
    step = GRID.step
    ref_pitches = [64, 62, 60, 62, 64, 64, 67, 65]
    ref = [
        Note(i * 2 * step * 0.01, (i * 2 + 2) * step * 0.01, p) for i, p in enumerate(ref_pitches)
    ]
    check = CopyCheck({"ref": ref}, GRID)
    # 移調 5 個半音、整句往後挪、節奏差 1 個 16 分 → 還是抓得到
    copied = [
        Event(40 * step + i * 2 * step + (step if i == 3 else 0), step, p + 5)
        for i, p in enumerate(ref_pitches[:5])
    ]
    assert check.phrase_copies(copied) >= 1
    assert check.penalty(copied, 0.45) < 0.5
    # 同樣的音高、節奏完全不同 → 不算
    other = [Event(i * 5 * step, step, p) for i, p in enumerate(ref_pitches[:5])]
    assert check.phrase_copies(other) == 0


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_chorus_leaps_up_to_a_held_peak_on_a_strong_beat(seed):
    song = _fake_song(seed=seed)
    fails = chorus_fails(song.sections["chorus"], song.sections["verse"], (), GRID)
    assert "沒有跳上高點的長音" not in fails
    assert "最高音沒有落在第 1、3 拍的長音" not in fails
    assert "16 分音符太多" not in fails
