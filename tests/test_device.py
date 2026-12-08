import os

import pytest

from melody_gen import device as dev


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, False, "cuda"),
        (True, True, "cuda"),  # 有 NVIDIA 顯卡時優先
        (False, True, "mps"),  # Apple 晶片的 GPU
        (False, False, "cpu"),
    ],
)
def test_pick_device(cuda, mps, expected):
    assert dev.pick_device(cuda_available=cuda, mps_available=mps) == expected


def test_best_device_reads_torch(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert dev.best_device() == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert dev.best_device() == "cpu"


def test_device_label_is_readable():
    assert "NVIDIA" in dev.device_label("cuda")
    assert "Apple" in dev.device_label("mps")
    assert "CPU" in dev.device_label("cpu") and "慢" in dev.device_label("cpu")


def test_mps_fallback_is_enabled_on_macos_only(monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    dev.enable_mps_fallback(platform="linux")
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ
    dev.enable_mps_fallback(platform="darwin")
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"


def test_mps_fallback_respects_existing_setting(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    dev.enable_mps_fallback(platform="darwin")
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"


def test_load_model_uses_best_device(monkeypatch):
    from melody_gen import generate as gen

    seen = {}

    class FakeModel:
        def to(self, device):
            seen["device"] = device
            return self

        def eval(self):
            return self

    import transformers

    monkeypatch.setattr(gen, "_model_cache", {})
    monkeypatch.setattr(gen, "best_device", lambda: "mps")
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: FakeModel()
    )
    gen.load_model()
    assert seen["device"] == "mps"
