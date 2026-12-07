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
