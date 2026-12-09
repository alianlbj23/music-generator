import math
import wave

import pytest

from melody_gen import seed_range as sr
from melody_gen.errors import ProcessingError
from melody_gen.midi_utils import Note


def _notes(*starts):
    return [Note(start=s, end=s + 0.5, pitch=60) for s in starts]


# ---------------------------------------------------------------- 預設起點


def test_first_note_start_skips_leading_silence():
    assert sr.first_note_start(_notes(12.3, 13.0)) == 12.0  # 往前取到 0.5 秒，不會切掉第一個音
    assert sr.first_note_start(_notes(0.2)) == 0.0
    assert sr.first_note_start(_notes(7.5, 3.75)) == 3.5  # 不假設已排序


def test_first_note_start_without_notes():
    assert sr.first_note_start([]) == 0.0


# ---------------------------------------------------------------- 範圍修正


def test_clamp_range_keeps_valid_range():
    assert sr.clamp_range(5, 10, duration=60, max_seed=30) == (5.0, 10.0)


def test_clamp_range_shortens_length_at_song_end():
    assert sr.clamp_range(55, 10, duration=60, max_seed=30) == (55.0, 5.0)


def test_clamp_range_limits_length_to_max_seed():
    assert sr.clamp_range(0, 99, duration=200, max_seed=30) == (0.0, 30.0)


def test_clamp_range_start_beyond_song_moves_back():
    start, length = sr.clamp_range(500, 10, duration=60, max_seed=30)
    assert start < 60 and length >= sr.MIN_LENGTH_SEC and start + length <= 60


@pytest.mark.parametrize("bad", [None, "abc", math.nan, math.inf, -3])
def test_clamp_range_rejects_garbage_without_raising(bad):
    start, length = sr.clamp_range(bad, bad, duration=60, max_seed=30)
    assert start == 0.0
    assert sr.MIN_LENGTH_SEC <= length <= 30


def test_clamp_range_very_short_song():
    start, length = sr.clamp_range(0, 10, duration=0.3, max_seed=30)
    assert start == 0.0 and length == sr.MIN_LENGTH_SEC


# ---------------------------------------------------------------- 說明文字


def test_range_summary_counts_notes_in_range():
    text = sr.range_summary(_notes(1, 2, 3, 20), 0.0, 10.0)
    assert "0" in text and "10" in text and "3 個音" in text and "⚠️" not in text


def test_range_summary_warns_when_range_is_silent():
    text = sr.range_summary(_notes(20, 21), 0.0, 10.0)
    assert "⚠️" in text and "沒有音符" in text


# ---------------------------------------------------------------- 切出選定範圍的試聽檔


def _write_wav(path, seconds=3.0, rate=8000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * int(seconds * rate))
    return path


def test_cut_audio_produces_clip_of_requested_length(tmp_path):
    src = _write_wav(tmp_path / "來源 歌曲.wav")  # 中文與空白的檔名也要能處理
    out = sr.cut_audio(src, 1.0, 1.5, tmp_path / "clip.wav")
    with wave.open(str(out), "rb") as r:
        assert r.getnframes() / r.getframerate() == pytest.approx(1.5, abs=0.05)


def test_cut_audio_missing_source_raises_chinese_error(tmp_path):
    with pytest.raises(ProcessingError, match="試聽"):
        sr.cut_audio(tmp_path / "nope.wav", 0, 1, tmp_path / "clip.wav")


def test_cut_audio_bad_file_raises_and_leaves_no_output(tmp_path):
    src = tmp_path / "bad.wav"
    src.write_bytes(b"not audio")
    out = tmp_path / "clip.wav"
    with pytest.raises(ProcessingError):
        sr.cut_audio(src, 0, 1, out)
    assert not out.exists()
