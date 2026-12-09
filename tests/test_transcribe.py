from pathlib import Path

import pytest

from melody_gen import transcribe
from melody_gen.midi_utils import Note, read_notes, write_notes


@pytest.fixture
def fake_pipeline(tmp_path, monkeypatch):
    calls = {"separate": 0, "yourmt3": 0}

    def fake_separate(audio, out_dir):
        calls["separate"] += 1
        p = Path(out_dir) / "vocals.wav"
        p.write_bytes(b"RIFF")
        return p

    def fake_yourmt3(audio, out_midi):
        calls["yourmt3"] += 1
        # 有和弦的轉譜結果 → 應該被整理成單旋律
        write_notes([Note(0, 1, 60), Note(0, 1, 67), Note(1, 2, 62)], out_midi)
        return out_midi

    monkeypatch.setattr(transcribe, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(transcribe, "separate_vocals", fake_separate)
    monkeypatch.setattr(transcribe, "run_yourmt3", fake_yourmt3)
    return calls


def _song(tmp_path: Path, content: bytes = b"fake mp3 bytes") -> Path:
    p = tmp_path / "song.mp3"
    p.write_bytes(content)
    return p


def test_audio_to_melody_is_monophonic(tmp_path, fake_pipeline):
    midi = transcribe.audio_to_melody_midi(_song(tmp_path))
    assert [n.pitch for n in read_notes(midi)] == [67, 62]
    assert midi.parent.parent == tmp_path / "cache"


def test_same_file_uses_cache(tmp_path, fake_pipeline):
    song = _song(tmp_path)
    first = transcribe.audio_to_melody_midi(song)
    messages = []
    second = transcribe.audio_to_melody_midi(song, progress=lambda f, m: messages.append(m))
    assert first == second
    assert fake_pipeline == {"separate": 1, "yourmt3": 1}
    assert any("快取" in m for m in messages)


def test_different_content_is_processed_again(tmp_path, fake_pipeline):
    a = transcribe.audio_to_melody_midi(_song(tmp_path, b"a"))
    b = transcribe.audio_to_melody_midi(_song(tmp_path, b"b"))
    assert a != b
    assert fake_pipeline["yourmt3"] == 2


def test_unsupported_suffix(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hi")
    with pytest.raises(ValueError, match="不支援"):
        transcribe.audio_to_melody_midi(p)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        transcribe.audio_to_melody_midi(tmp_path / "nope.mp3")


def test_run_yourmt3_missing_install_explains(tmp_path, monkeypatch):
    monkeypatch.setattr(transcribe, "YOURMT3_HOME", tmp_path / "nothing")
    with pytest.raises(transcribe.TranscriberMissing, match="安裝／修復轉譜工具"):
        transcribe.run_yourmt3(tmp_path / "v.wav", tmp_path / "o.mid")


def _fake_installed(monkeypatch, tmp_path, returncode, stderr="", write_output=False):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        if write_output:
            write_notes([Note(0, 1, 60)], Path(cmd[cmd.index("--output") + 1]))
        return transcribe.subprocess.CompletedProcess(cmd, returncode, "", stderr)

    monkeypatch.setattr(transcribe, "is_transcriber_installed", lambda: True)
    monkeypatch.setattr(transcribe, "YOURMT3_HOME", tmp_path)
    monkeypatch.setattr(transcribe.subprocess, "run", fake_run)
    return captured


def test_run_yourmt3_forces_utf8_io(tmp_path, monkeypatch):
    captured = _fake_installed(monkeypatch, tmp_path, 0, write_output=True)
    transcribe.run_yourmt3(tmp_path / "v.wav", tmp_path / "o.mid")
    cmd = captured["cmd"]
    assert cmd[1:4] == ["-I", "-X", "utf8"]


def test_run_yourmt3_incomplete_install_tells_user_what_to_do(tmp_path, monkeypatch):
    _fake_installed(monkeypatch, tmp_path, 3, stderr="ERROR: checkpoint not found")
    with pytest.raises(transcribe.ProcessingError, match="安裝／修復轉譜工具"):
        transcribe.run_yourmt3(tmp_path / "v.wav", tmp_path / "o.mid")


def test_interrupted_separation_is_not_reused_from_cache(tmp_path, monkeypatch):
    calls = {"n": 0}

    def flaky_separate(audio, out_dir):
        calls["n"] += 1
        p = Path(out_dir) / "vocals.wav"
        p.write_bytes(b"partial")
        if calls["n"] == 1:
            raise KeyboardInterrupt  # 模擬使用者中途關掉
        return p

    monkeypatch.setattr(transcribe, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(transcribe, "separate_vocals", flaky_separate)
    monkeypatch.setattr(transcribe, "run_yourmt3", lambda a, o: write_notes([Note(0, 1, 60)], o))
    song = _song(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        transcribe.audio_to_melody_midi(song)
    transcribe.audio_to_melody_midi(song)
    assert calls["n"] == 2  # 第二次要重新分離，不能用半成品


# ---------------------------------------------------------------- 運算裝置（NVIDIA／Apple GPU／CPU）


def _fake_runner(monkeypatch, tmp_path, fail_on=()):
    """假的 YourMT3：記錄每次用的 --device；device 在 fail_on 裡就失敗。"""
    py = tmp_path / "ymt" / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("")
    (tmp_path / "ymt" / "yourmt3_runner.py").write_text("")
    monkeypatch.setattr(transcribe, "YOURMT3_HOME", tmp_path / "ymt")
    monkeypatch.setattr(transcribe, "yourmt3_python", lambda: py)
    devices = []

    def fake_run(cmd, **kwargs):
        device = cmd[cmd.index("--device") + 1]
        devices.append(device)
        if device in fail_on:
            return transcribe.subprocess.CompletedProcess(cmd, 4, "", "RuntimeError: MPS op")
        out = Path(cmd[cmd.index("--output") + 1])
        write_notes([Note(0, 1, 60)], out)
        return transcribe.subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(transcribe.subprocess, "run", fake_run)
    return devices


@pytest.mark.parametrize("device", ["cuda", "mps", "cpu"])
def test_run_yourmt3_uses_the_best_device(tmp_path, monkeypatch, device):
    devices = _fake_runner(monkeypatch, tmp_path)
    monkeypatch.setattr(transcribe, "best_device", lambda: device)
    transcribe.run_yourmt3(tmp_path / "v.wav", tmp_path / "o.mid")
    assert devices == [device]


def test_apple_gpu_failure_retries_on_cpu(tmp_path, monkeypatch):
    devices = _fake_runner(monkeypatch, tmp_path, fail_on=("mps",))
    monkeypatch.setattr(transcribe, "best_device", lambda: "mps")
    out = transcribe.run_yourmt3(tmp_path / "v.wav", tmp_path / "o.mid")
    assert devices == ["mps", "cpu"] and out.is_file()


def test_cuda_failure_is_not_retried(tmp_path, monkeypatch):
    devices = _fake_runner(monkeypatch, tmp_path, fail_on=("cuda",))
    monkeypatch.setattr(transcribe, "best_device", lambda: "cuda")
    with pytest.raises(transcribe.ProcessingError):
        transcribe.run_yourmt3(tmp_path / "v.wav", tmp_path / "o.mid")
    assert devices == ["cuda"]


def test_cpu_retry_failure_is_reported(tmp_path, monkeypatch):
    devices = _fake_runner(monkeypatch, tmp_path, fail_on=("mps", "cpu"))
    monkeypatch.setattr(transcribe, "best_device", lambda: "mps")
    with pytest.raises(transcribe.ProcessingError):
        transcribe.run_yourmt3(tmp_path / "v.wav", tmp_path / "o.mid")
    assert devices == ["mps", "cpu"]


def test_melody_is_cleaned_after_transcription(tmp_path, fake_pipeline, monkeypatch):
    from melody_gen.midi_utils import Note, write_notes

    def fragmented(vocals, out_midi):
        # 一個長音被切成兩段，中間夾一個極短的雜音
        write_notes(
            [Note(0, 0.5, 60), Note(0.5, 0.53, 72), Note(0.53, 1.0, 60), Note(1.0, 1.5, 62)],
            out_midi,
        )
        return out_midi

    monkeypatch.setattr(transcribe, "run_yourmt3", fragmented)
    notes = read_notes(transcribe.audio_to_melody_midi(_song(tmp_path)))
    assert [(round(n.start, 2), round(n.end, 2), n.pitch) for n in notes] == [
        (0.0, 1.0, 60),
        (1.0, 1.5, 62),
    ]


def test_old_cache_is_recleaned_without_rerunning_models(tmp_path, fake_pipeline):
    """整理規則改版後，舊快取只重做最後的整理，不用重新分離人聲和轉譜。"""
    song = _song(tmp_path)
    melody = transcribe.audio_to_melody_midi(song)
    assert fake_pipeline == {"separate": 1, "yourmt3": 1}
    # 模擬舊版留下的快取：有人聲和原始轉譜，但沒有這一版的旋律檔
    melody.rename(melody.with_name("melody.mid"))
    again = transcribe.audio_to_melody_midi(song)
    assert again == melody and again.is_file()
    assert fake_pipeline == {"separate": 1, "yourmt3": 1}
