from pathlib import Path

import mido
import pytest

from melody_gen.midi_utils import Note, clip_notes, read_notes, to_monophonic, write_notes


def test_to_monophonic_keeps_highest_of_simultaneous_notes():
    notes = [Note(0.0, 1.0, 60), Note(0.0, 1.0, 64), Note(0.0, 1.0, 67)]
    assert to_monophonic(notes) == [Note(0.0, 1.0, 67)]


def test_to_monophonic_truncates_overlapping_previous_note():
    notes = [Note(0.0, 2.0, 60), Note(1.0, 2.0, 62)]
    assert to_monophonic(notes) == [Note(0.0, 1.0, 60), Note(1.0, 2.0, 62)]


def test_to_monophonic_drops_lower_note_starting_under_a_sounding_higher_note():
    # 高音 72 持續中，低音 60 在中途開始 → 天際線（最高音）只留 72
    notes = [Note(0.0, 2.0, 72), Note(0.5, 1.5, 60)]
    assert to_monophonic(notes) == [Note(0.0, 2.0, 72)]


def test_to_monophonic_empty():
    assert to_monophonic([]) == []


def test_to_monophonic_result_never_overlaps():
    notes = [Note(i * 0.1, i * 0.1 + 0.5, 60 + (i * 7) % 12) for i in range(40)]
    mono = to_monophonic(notes)
    for a, b in zip(mono, mono[1:], strict=False):
        assert a.end <= b.start + 1e-9
        assert a.start < b.start


def test_clip_notes_shifts_to_zero_and_clips_duration():
    notes = [Note(0.5, 1.0, 60), Note(2.0, 4.0, 62), Note(5.0, 6.0, 64)]
    assert clip_notes(notes, 1.5, 3.0) == [Note(0.5, 1.5, 62)]


def test_write_then_read_roundtrip(tmp_path: Path):
    notes = [Note(0.0, 0.5, 60, 90), Note(0.5, 1.25, 64, 80), Note(1.5, 2.0, 67, 70)]
    path = tmp_path / "x.mid"
    write_notes(notes, path)
    back = read_notes(path)
    assert [n.pitch for n in back] == [60, 64, 67]
    for a, b in zip(notes, back, strict=True):
        assert a.start == pytest.approx(b.start, abs=0.01)
        assert a.end == pytest.approx(b.end, abs=0.01)


def test_read_notes_ignores_drum_channel(tmp_path: Path):
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
    track.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=240))
    track.append(mido.Message("note_on", channel=0, note=60, velocity=100, time=0))
    track.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    path = tmp_path / "d.mid"
    mid.save(path)
    assert [n.pitch for n in read_notes(path)] == [60]


def test_read_notes_rejects_non_midi_file(tmp_path: Path):
    path = tmp_path / "bad.mid"
    path.write_bytes(b"not a midi file")
    with pytest.raises(ValueError):
        read_notes(path)


def test_read_notes_bad_key_signature_is_friendly_error(tmp_path: Path):
    # 真實世界常見：key_signature 的 sf 超出範圍，mido 會丟 KeySignatureError
    track = (
        b"\x00\xff\x59\x02\x09\x00"  # key signature sf=9（不合法）
        b"\x00\x90\x3c\x40\x83\x60\x80\x3c\x00"  # C4 note on/off
        b"\x00\xff\x2f\x00"
    )
    data = b"MThd" + (6).to_bytes(4, "big") + b"\x00\x00\x00\x01\x01\xe0"
    data += b"MTrk" + len(track).to_bytes(4, "big") + track
    path = tmp_path / "badkey.mid"
    path.write_bytes(data)
    with pytest.raises(ValueError, match="無法讀取"):
        read_notes(path)
