import pytest

from melody_gen import key as key_mod
from melody_gen.generate import Seed
from melody_gen.midi_utils import Note

C_MAJOR = [60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60, 62, 64, 60]
A_MINOR = [57, 59, 60, 62, 64, 65, 68, 69, 64, 60, 57, 59, 60, 57]


def melody(pitches, shift=0, dur=0.5):
    return [Note(i * dur, i * dur + dur, p + shift) for i, p in enumerate(pitches)]


def test_estimate_key_c_major():
    k = key_mod.estimate_key(melody(C_MAJOR))
    assert (k.tonic, k.mode) == (0, "major")


@pytest.mark.parametrize("shift", [1, 2, 5, 7, 10])
def test_estimate_key_follows_transposition(shift):
    k = key_mod.estimate_key(melody(C_MAJOR, shift))
    assert (k.tonic, k.mode) == (shift % 12, "major")


def test_estimate_key_a_minor():
    k = key_mod.estimate_key(melody(A_MINOR))
    assert (k.tonic, k.mode) == (9, "minor")


def test_estimate_key_needs_enough_notes():
    assert key_mod.estimate_key([]) is None
    assert key_mod.estimate_key(melody([60, 62])) is None  # 兩三個音看不出調


def test_key_name_is_readable():
    assert key_mod.estimate_key(melody(C_MAJOR)).name == "C 大調"
    assert key_mod.estimate_key(melody(A_MINOR)).name == "A 小調"


def test_shift_between_keys_takes_the_shortest_way():
    c = key_mod.estimate_key(melody(C_MAJOR))
    d = key_mod.estimate_key(melody(C_MAJOR, 2))
    g = key_mod.estimate_key(melody(C_MAJOR, 7))
    assert key_mod.shift_to(d, c) == -2
    assert key_mod.shift_to(g, c) == 5  # 往上 5 個半音比往下 7 個近
    assert key_mod.shift_to(c, c) == 0


def test_relative_minor_shares_the_scale_and_is_not_moved():
    c = key_mod.estimate_key(melody(C_MAJOR))
    a_minor = key_mod.estimate_key(melody(A_MINOR))
    assert key_mod.shift_to(a_minor, c) == 0  # A 小調和 C 大調用同一組音


def test_transpose_keeps_timing():
    notes = melody(C_MAJOR)
    moved = key_mod.transpose(notes, 3)
    assert [n.pitch for n in moved] == [p + 3 for p in C_MAJOR]
    assert [(n.start, n.end) for n in moved] == [(n.start, n.end) for n in notes]
    assert key_mod.transpose(notes, 0) == notes


def test_align_seeds_moves_later_songs_to_the_first_songs_key():
    a = Seed(melody(C_MAJOR), 7.0, "歌A")
    b = Seed(melody(C_MAJOR, 2), 7.0, "歌B")
    aligned, shifts = key_mod.align_seeds([a, b])
    assert shifts == [0, -2]
    assert aligned[0] == a
    assert [n.pitch for n in aligned[1].notes] == C_MAJOR
    assert aligned[1].length_sec == 7.0 and aligned[1].name == "歌B"


def test_align_seeds_also_matches_the_register():
    # 第二首同調但高一個八度：移到和第一首差不多的音域，接起來才不會突然跳一個八度
    a = Seed(melody(C_MAJOR), 7.0, "歌A")
    b = Seed(melody(C_MAJOR, 12), 7.0, "歌B")
    aligned, shifts = key_mod.align_seeds([a, b])
    assert shifts == [0, -12]


def test_align_seeds_leaves_unclear_seeds_alone():
    a = Seed(melody(C_MAJOR), 7.0, "歌A")
    tiny = Seed(melody([66, 68]), 1.0, "太短")
    aligned, shifts = key_mod.align_seeds([a, tiny])
    assert shifts == [0, 0] and aligned[1] == tiny


def test_align_seeds_keeps_pitches_playable():
    a = Seed(melody(C_MAJOR, -48), 7.0, "很低")  # 第一首極低
    b = Seed(melody(C_MAJOR, 2), 7.0, "歌B")
    aligned, _ = key_mod.align_seeds([a, b])
    assert all(0 <= n.pitch <= 127 for s in aligned for n in s.notes)


def test_align_single_seed_is_a_no_op():
    a = Seed(melody(C_MAJOR, 4), 7.0, "歌A")
    assert key_mod.align_seeds([a]) == ([a], [0])
    assert key_mod.align_seeds([]) == ([], [])


def test_describe_shifts():
    text = key_mod.describe_shifts(["歌A", "歌B", "歌C"], [0, -2, 3])
    assert "歌B" in text and "低 2 個半音" in text and "歌C" in text and "高 3 個半音" in text
    assert "歌A" in text  # 說明是以哪一首為準
    assert key_mod.describe_shifts(["歌A", "歌B"], [0, 0]) == ""
    assert key_mod.describe_shifts(["歌A"], [0]) == ""
