from pathlib import Path

import pytest

from melody_gen.app import build_ui, classify_upload, friendly_error, similarity_markdown
from melody_gen.errors import InvalidInputError, ProcessingError
from melody_gen.render import AudioToolMissing
from melody_gen.similarity import SimilarityResult


def test_similarity_markdown_warns_over_threshold():
    md = similarity_markdown(
        [
            SimilarityResult("小星星", 0.79, 0.0, 4.0, 8.0),
            SimilarityResult("快樂頌", 0.31, 8.0, 12.0, 8.0),
        ],
        threshold=0.5,
    )
    assert "小星星 | 0.79 ⚠️" in md
    assert "快樂頌 | 0.31 |" in md
    assert "原曲 4–12 秒" in md
    assert "不侵權" not in md and "原創保證" not in md


def test_similarity_markdown_sparse_window():
    md = similarity_markdown([SimilarityResult("x", 0.0, None, None, 8.0)], 0.5)
    assert "音符太少" in md


@pytest.mark.parametrize(
    ("name", "kind"),
    [("a.MP3", "audio"), ("b.mid", "midi"), ("c.midi", "midi"), ("d.flac", "audio")],
)
def test_classify_upload(name, kind):
    assert classify_upload(name) == kind


def test_classify_upload_rejects_other_formats():
    with pytest.raises(ValueError, match="不支援"):
        classify_upload("x.pdf")


def test_friendly_error_never_leaks_traceback():
    msg = friendly_error(KeyError("internal_detail"))
    assert "Traceback" not in msg and "KeyError" not in msg
    assert "app.log" in msg


def test_friendly_error_passes_through_our_own_messages():
    assert friendly_error(InvalidInputError("種子長度必須大於 0")) == "種子長度必須大於 0"
    assert friendly_error(ProcessingError("轉譜失敗")) == "轉譜失敗"


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("operands could not be broadcast together with shapes (3,) (4,)"),
        RuntimeError("CUDA error: device-side assert triggered"),
    ],
)
def test_friendly_error_hides_raw_library_messages(exc):
    msg = friendly_error(exc)
    assert str(exc) not in msg
    assert "app.log" in msg


def test_friendly_error_oserror_from_model_download_hints_network():
    assert "網路" in friendly_error(OSError("We couldn't connect to 'https://huggingface.co'"))
    assert "音訊工具" in friendly_error(AudioToolMissing("請安裝／修復音訊工具"))


def test_friendly_error_cuda_oom():
    class OutOfMemoryError(RuntimeError):
        pass

    assert "記憶體不足" in friendly_error(OutOfMemoryError("CUDA out of memory"))


def test_build_ui_constructs():
    demo = build_ui()
    assert demo is not None


# ---------------------------------------------------------------- 事件處理的輸出數量與順序

from melody_gen import app as app_mod  # noqa: E402
from melody_gen.generate import GeneratedMelody  # noqa: E402
from melody_gen.midi_utils import Note  # noqa: E402
from melody_gen.samples import write_sample  # noqa: E402


def _no_progress(*args, **kwargs):
    return None


def test_progress_is_injected_by_gradio_for_both_handlers():
    from gradio.helpers import special_args

    assert special_args(app_mod.process_uploads)[1] is not None
    assert special_args(app_mod.run_generation)[1] is not None  # track_tqdm 才會生效


def test_process_uploads_midi_returns_all_row_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(app_mod, "_try_render", lambda midi, wav: None)
    a = write_sample("ode_to_joy", tmp_path / "快樂頌.mid")
    b = write_sample("twinkle", tmp_path / "sub" / "快樂頌.mid")  # 同名檔案
    songs, *rows = app_mod.process_uploads([str(a), str(b)], progress=_no_progress)
    assert len(rows) == app_mod.MAX_SONGS * app_mod.ROW_WIDTH
    assert len({s.name for s in songs}) == 2  # 同名歌曲不能合併成一首
    assert all(Path(s.melody_midi).name.isascii() for s in songs)  # 傳給 FluidSynth 的檔名用 ASCII


def test_default_seed_lengths_fit_model_limit_with_max_songs(tmp_path, monkeypatch):
    from melody_gen.generate import MAX_TOTAL_SEC, SEED_GAP_SEC

    monkeypatch.setattr(app_mod, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(app_mod, "_try_render", lambda midi, wav: None)
    files = [
        str(write_sample("ode_to_joy", tmp_path / f"s{i}.mid")) for i in range(app_mod.MAX_SONGS)
    ]
    songs, *rows = app_mod.process_uploads(files, progress=_no_progress)
    lengths = [rows[i * app_mod.ROW_WIDTH + 4].value for i in range(app_mod.MAX_SONGS)]
    default_gen = app_mod.load_config().generation.length_sec
    total = sum(lengths) + SEED_GAP_SEC * len(lengths) + default_gen
    assert total <= MAX_TOTAL_SEC


def test_run_generation_output_wiring(tmp_path, monkeypatch):
    import melody_gen.generate as gen_mod

    monkeypatch.setattr(app_mod, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(app_mod, "_try_render", lambda midi, wav: None)
    midi = write_sample("twinkle", tmp_path / "t.mid")
    song = app_mod.Song("小星星", str(midi), None, 24.0)

    def fake_generate(
        seeds, length_sec, top_p, seed, n_candidates, out_dir, progress, oversample=1
    ):
        notes = [Note(i * 0.5, i * 0.5 + 0.4, 60 + i % 5) for i in range(20)]
        out = []
        for i in range(n_candidates):
            p = out_dir / f"candidate_{i + 1}.mid"
            gen_mod.write_notes(notes, p)
            out.append(GeneratedMelody(notes if i == 0 else [], p if i == 0 else None))
        return out

    monkeypatch.setattr(gen_mod, "generate", fake_generate)
    result = app_mod.run_generation([song], app_mod.MODE_CLIP, 10, 0.95, 2, 7, _no_progress, 0, 8)
    assert len(result) == 1 + app_mod.MAX_CANDIDATES * app_mod.CAND_WIDTH
    assert "7" in result[0]
    w = app_mod.CAND_WIDTH
    first = result[1 : 1 + w]
    assert first[2].endswith("candidate_1.mid")  # 下載 MIDI
    assert first[5].endswith(".png")  # 鋼琴卷軸
    assert "小星星" in first[6]  # 相似度表格
    assert "沒有生成出音符" in result[1 + w + 6]  # 第 2 個候選是空的


def test_run_generation_failure_puts_reason_in_status_line(tmp_path, monkeypatch):
    """失敗原因要寫在按鈕下方的狀態列，不能只靠右上角會消失的訊息。"""
    monkeypatch.setattr(app_mod, "OUTPUTS_DIR", tmp_path)
    midi = write_sample("twinkle", tmp_path / "t.mid")
    song = app_mod.Song("小星星", str(midi), None, 24.0)
    warnings = []
    monkeypatch.setattr(app_mod.gr, "Warning", warnings.append)
    result = app_mod.run_generation([song], app_mod.MODE_CLIP, 10, 0.95, 2, 7, _no_progress, 500, 5)
    assert len(result) == 1 + app_mod.MAX_CANDIDATES * app_mod.CAND_WIDTH
    status = result[0]
    assert status.startswith("❌") and "「小星星」" in status and "建議" in status
    assert warnings and warnings[0] in status  # 右上角跳出同樣的訊息
    # 失敗時保留上一次的候選結果
    assert all(isinstance(x, dict) and x.get("__type__") == "update" for x in result[1:])
    # 狀態列已經是失敗原因，恢復按鈕時不能被「請看右上角」蓋掉
    after, _ = app_mod.unlock_after_generation(status)
    assert after == status


def test_run_generation_without_songs_explains_in_status_line(monkeypatch):
    monkeypatch.setattr(app_mod.gr, "Warning", lambda msg: None)
    result = app_mod.run_generation([], app_mod.MODE_CLIP, 10, 0.95, 2, 7, _no_progress)
    assert "請先上傳" in result[0]


# ---------------------------------------------------------------- 處理中／生成中的狀態提示


def test_stage_label_shows_song_position_and_stage():
    assert (
        app_mod.stage_label(0, 3, "First Love", "分離人聲中…")
        == "第 1/3 首「First Love」：分離人聲中…"
    )
    assert app_mod.stage_label(2, 3, "歌", "完成") == "第 3/3 首「歌」：完成"


def test_upload_status_before_any_upload():
    assert "尚未上傳" in app_mod.upload_status_text([], [])
    assert "尚未上傳" in app_mod.upload_status_text(None, [])


def test_upload_status_when_songs_ready():
    songs = [app_mod.Song("a", "a.mid", None, 10.0), app_mod.Song("b", "b.mid", None, 10.0)]
    text = app_mod.upload_status_text(["a.mp3", "b.mp3"], songs)
    assert "✅" in text and "2 首" in text and "生成" in text


def test_upload_status_when_processing_failed():
    text = app_mod.upload_status_text(["a.mp3"], [])
    assert "❌" in text and "重新上傳" in text


def test_processing_locks_generate_button_and_unlock_restores():
    status, button = app_mod.lock_for_uploads(["a.mp3", "b.mp3"])
    assert "處理中" in status and "2 首" in status
    assert button["interactive"] is False and "處理中" in button["value"]
    status, button = app_mod.unlock_after_uploads(["a.mp3"], [])
    assert "❌" in status
    assert button["interactive"] is True and button["value"] == app_mod.GENERATE_LABEL


def test_upload_failure_says_so_even_when_older_songs_remain():
    old = [app_mod.Song("a", "a.mid", None, 10.0)]
    status, button = app_mod.unlock_after_upload_failure(old)
    assert status.startswith("❌") and "1 首" in status
    assert button["interactive"] is True and button["value"] == app_mod.GENERATE_LABEL
    status, _ = app_mod.unlock_after_upload_failure([])
    assert status.startswith("❌") and "上一次" not in status


def test_lock_for_uploads_with_no_files_keeps_button_usable():
    status, button = app_mod.lock_for_uploads([])
    assert "尚未上傳" in status and button["interactive"] is True


def test_generation_lock_and_unlock():
    status, button = app_mod.lock_for_generation()
    assert "生成中" in status and button["interactive"] is False
    failed, button = app_mod.unlock_after_generation(status)
    assert "❌" in failed and button["interactive"] is True
    done, button = app_mod.unlock_after_generation("✅ 生成完成")
    assert done == "✅ 生成完成" and button["value"] == app_mod.GENERATE_LABEL


# ---------------------------------------------------------------- 有 ffmpeg 沒有 ffprobe


def _path_with_ffmpeg_only(tmp_path, monkeypatch):
    """模擬本專案的實際狀況：imageio-ffmpeg 只附 ffmpeg，沒有 ffprobe。"""
    import sys

    fake = tmp_path / "bin" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    fake.parent.mkdir()
    fake.write_bytes(b"")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake.parent))


def _write_wav(path):
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 800)
    return path


def test_audio_preview_works_when_ffprobe_is_missing(tmp_path, monkeypatch):
    """人聲分離把 ffmpeg 加進 PATH 之後，Gradio 會改用 ffprobe 檢查音檔；沒有 ffprobe 不能讓整個處理失敗。"""
    import gradio as gr
    from gradio import processing_utils

    monkeypatch.setattr(processing_utils, "audio_is_playable", processing_utils.audio_is_playable)
    wav = _write_wav(tmp_path / "preview.wav")
    _path_with_ffmpeg_only(tmp_path, monkeypatch)
    assert processing_utils.ffmpeg_installed()

    app_mod.tolerate_missing_ffprobe()
    assert processing_utils.audio_is_playable(str(wav)) is True
    assert gr.Audio().postprocess(str(wav)) is not None


def test_tolerate_missing_ffprobe_is_idempotent(monkeypatch):
    from gradio import processing_utils

    monkeypatch.setattr(processing_utils, "audio_is_playable", processing_utils.audio_is_playable)
    app_mod.tolerate_missing_ffprobe()
    once = processing_utils.audio_is_playable
    app_mod.tolerate_missing_ffprobe()
    assert processing_utils.audio_is_playable is once


# ---------------------------------------------------------------- 種子範圍選擇


def _leading_silence_song(tmp_path):
    """前 12 秒沒有旋律的歌。"""
    from melody_gen.midi_utils import Note, write_notes

    notes = [Note(start=12.2 + i, end=12.7 + i, pitch=60 + i % 5) for i in range(20)]
    midi = write_notes(notes, tmp_path / "late.mid")
    return app_mod.Song("late", str(midi), None, 32.7, str(tmp_path))


def test_uploaded_song_defaults_to_first_note_and_shows_range(tmp_path, monkeypatch):
    monkeypatch.setattr(app_mod, "SESSIONS_DIR", tmp_path)
    song = _leading_silence_song(tmp_path)
    row = app_mod._song_row_updates([song])[: app_mod.ROW_WIDTH]
    _group, _title, _audio, start, length, info, roll, clip = row
    assert start.value == 12.0  # 預設起點跳過前面沒有聲音的部分
    assert start.maximum <= song.duration
    assert start.value + length.value <= song.duration
    assert "12" in info.value and "⚠️" not in info.value
    shown = roll.value["path"] if isinstance(roll.value, dict) else roll.value
    assert Path(shown).is_file()
    assert clip.value is None  # 這首歌沒有試聽音檔，不能因此失敗


def test_update_range_redraws_and_warns_on_silent_range(tmp_path):
    song = _leading_silence_song(tmp_path)
    info, roll, clip = app_mod.update_range(0, [song], 0, 5)
    assert "⚠️" in info and Path(roll).is_file() and clip is None
    info2, roll2, _ = app_mod.update_range(0, [song], 14, 8)
    assert "14～22 秒" in info2 and "⚠️" not in info2
    assert roll2 != roll  # 每次用新檔名，瀏覽器才不會顯示快取的舊圖


def test_update_range_cuts_clip_from_preview_audio(tmp_path):
    import wave

    song = _leading_silence_song(tmp_path)
    src = tmp_path / "preview.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x01\x00" * 8000 * 30)
    song.preview = str(src)
    _info, _roll, clip = app_mod.update_range(0, [song], 13, 4)
    with wave.open(clip, "rb") as r:
        assert abs(r.getnframes() / r.getframerate() - 4.0) < 0.05


def test_update_range_ignores_rows_without_song():
    assert app_mod.update_range(3, [], 0, 5) == ("", None, None)
    assert app_mod.update_range(0, None, 0, 5) == ("", None, None)


def test_update_range_survives_garbage_input(tmp_path):
    song = _leading_silence_song(tmp_path)
    info, roll, _ = app_mod.update_range(0, [song], None, "x")
    assert info and Path(roll).is_file()


def test_run_generation_aligns_keys_of_multiple_songs_and_says_so(tmp_path, monkeypatch):
    import melody_gen.generate as gen_mod
    from melody_gen.midi_utils import write_notes

    monkeypatch.setattr(app_mod, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(app_mod, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(app_mod, "_try_render", lambda midi, wav: None)
    scale = [60, 62, 64, 65, 67, 69, 71, 72, 67, 64, 60, 62, 64, 60]
    songs = []
    for name, shift in (("歌A", 0), ("歌B", 2)):
        notes = [Note(i * 0.5, i * 0.5 + 0.5, p + shift) for i, p in enumerate(scale)]
        midi = write_notes(notes, tmp_path / f"{shift}.mid")
        songs.append(app_mod.Song(name, str(midi), None, 7.0))
    seen = {}

    def fake_generate(seeds, **kwargs):
        seen["pitches"] = [[n.pitch for n in s.notes] for s in seeds]
        seen["oversample"] = kwargs["oversample"]
        return [GeneratedMelody([], None)]

    monkeypatch.setattr(gen_mod, "generate", fake_generate)
    result = app_mod.run_generation(
        songs, app_mod.MODE_CLIP, 10, 0.9, 1, 7, _no_progress, 0, 7, 0, 7
    )
    assert seen["pitches"][1] == seen["pitches"][0] == scale  # 歌B 被移回歌A 的調
    assert seen["oversample"] == app_mod.load_config().generation.oversample
    assert "歌B" in result[0] and "移低 2 個半音" in result[0]


def test_run_song_generation_output_wiring(tmp_path, monkeypatch):
    """整首歌模式：試聽是伴奏版、MIDI 是單旋律、多一個伴奏版 MIDI 下載、說明裡有曲式。"""
    import melody_gen.fullsong as fs
    import melody_gen.generate as gen_mod
    import melody_gen.render as render_mod
    from melody_gen.rhythm import Grid
    from melody_gen.sampler import Event
    from melody_gen.song import FormSlot, GeneratedSong, Tonality

    midi = write_sample("twinkle", tmp_path / "t.mid")
    song = app_mod.Song("小星星", str(midi), None, 24.0, source=str(midi))
    calls = []

    def fake_compose(inputs, settings, seed, out_dir, model, progress, name):
        calls.append((len(inputs), seed, settings.drafts))
        grid = Grid(20)
        events = [Event(i * 40, 40, 60 + i % 5) for i in range(40)]
        g = GeneratedSong(
            events, grid, Tonality(0, "major"), [(FormSlot("verse", "主歌 1"), 0, 1600)]
        )
        notes = fs.to_notes(events)
        melody = gen_mod.write_notes(notes, out_dir / f"{name}.mid")
        band = gen_mod.write_notes(notes, out_dir / f"{name}_band.mid")
        return fs.FullSongResult(g, notes, melody, band, fs.describe(g))

    monkeypatch.setattr(fs, "compose", fake_compose)
    monkeypatch.setattr(gen_mod, "load_model", lambda: object())
    monkeypatch.setattr(render_mod, "render_arrangement", lambda midi, wav: wav)
    result = app_mod.run_generation([song], app_mod.MODE_SONG, 10, 0.95, 2, 7, _no_progress, 0, 20)
    w = app_mod.CAND_WIDTH
    assert len(result) == 1 + app_mod.MAX_CANDIDATES * w
    assert result[0].startswith("✅"), result[0]
    assert calls == [
        (1, 7, app_mod.load_config().generation.song_drafts),
        (1, 8, app_mod.load_config().generation.song_drafts),
    ]
    first = result[1 : 1 + w]
    assert first[2].endswith("candidate_1.mid")
    assert "candidate_1_band.mid" in str(first[4].value) and first[4].visible
    assert "曲式" in first[6] and "小星星" in first[6]
    assert result[1 + 2 * w].visible is False  # 第 3 個候選不顯示
