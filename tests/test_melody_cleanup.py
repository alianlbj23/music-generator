from melody_gen.melody_cleanup import clean_melody
from melody_gen.midi_utils import Note


def N(start, end, pitch):
    return Note(start=start, end=end, pitch=pitch)


def test_empty_input():
    assert clean_melody([]) == []


def test_clean_melody_keeps_a_normal_melody_unchanged():
    notes = [N(0, 0.5, 60), N(0.5, 1.0, 62), N(1.0, 1.5, 64), N(1.6, 2.4, 65)]
    assert clean_melody(notes) == notes


def test_short_fragments_of_one_sung_note_are_merged():
    # 轉譜常在長音的頭尾多切出一小段同音高的碎片
    notes = [N(0, 0.07, 60), N(0.08, 0.5, 60), N(0.5, 0.58, 60), N(1.0, 1.5, 62)]
    assert clean_melody(notes) == [N(0, 0.58, 60), N(1.0, 1.5, 62)]


def test_same_pitch_syllables_are_not_merged():
    # 同一個音高連唱三個字：每段都夠長，是真正的節奏，不能變成一個長音
    notes = [N(0, 0.3, 60), N(0.3, 0.6, 60), N(0.6, 0.85, 60)]
    assert clean_melody(notes) == notes


def test_repeated_notes_with_a_real_gap_stay_separate():
    # 同一個音高唱兩個字，中間有明顯的間隔，不能合併
    notes = [N(0, 0.4, 60), N(0.6, 1.0, 60)]
    assert clean_melody(notes) == notes


def test_very_short_blips_are_removed():
    notes = [N(0, 0.5, 60), N(0.5, 0.53, 71), N(0.55, 1.0, 62)]
    assert clean_melody(notes) == [N(0, 0.5, 60), N(0.55, 1.0, 62)]


def test_blip_between_two_fragments_of_the_same_note_is_bridged():
    # 長音中間被一個雜音切開：刪掉雜音後兩段要接回去
    notes = [N(0, 0.5, 60), N(0.5, 0.54, 67), N(0.54, 1.0, 60)]
    assert clean_melody(notes) == [N(0, 1.0, 60)]


def test_octave_error_is_pulled_back():
    # 轉譜的八度誤判：一個音突然高了一個八度，前後都在原本的音域
    notes = [
        N(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate([60, 62, 64, 62, 74, 64, 62, 60, 62])
    ]
    cleaned = clean_melody(notes)
    assert [n.pitch for n in cleaned] == [60, 62, 64, 62, 62, 64, 62, 60, 62]
    assert [(n.start, n.end) for n in cleaned] == [(n.start, n.end) for n in notes]


def test_a_real_register_change_is_not_flattened():
    # 整段旋律移到高八度（例如副歌），不是誤判
    low = [N(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate([60, 62, 64, 62, 60, 62])]
    high = [N(3 + i * 0.5, 3.5 + i * 0.5, p) for i, p in enumerate([72, 74, 76, 74, 72, 74])]
    assert [n.pitch for n in clean_melody(low + high)] == [n.pitch for n in low + high]


def test_a_large_leap_that_is_not_an_octave_error_is_kept():
    notes = [N(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate([60, 62, 64, 67, 64, 62, 60])]
    assert [n.pitch for n in clean_melody(notes)] == [60, 62, 64, 67, 64, 62, 60]


def test_unsorted_input_is_handled():
    notes = [N(1.0, 1.5, 62), N(0, 0.5, 60), N(0.5, 0.58, 60)]
    assert clean_melody(notes) == [N(0, 0.58, 60), N(1.0, 1.5, 62)]
