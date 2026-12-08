import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def check_env():
    spec = importlib.util.spec_from_file_location(
        "check_env_under_test", ROOT / "scripts" / "check_env.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _no_cuda(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)


def test_mac_without_mps_reports_problem(check_env, monkeypatch, capsys):
    import torch

    _no_cuda(monkeypatch)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(sys, "platform", "darwin")
    problems = check_env.check()
    assert any("MPS" in p for p in problems)
    assert "CUDA 不可用" not in " ".join(problems)


def test_non_mac_without_cuda_still_reports_cuda_problem(check_env, monkeypatch):
    import torch

    _no_cuda(monkeypatch)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert any("CUDA 不可用" in p for p in check_env.check())


def test_mps_detected_when_available(check_env, monkeypatch, capsys):
    import torch

    _no_cuda(monkeypatch)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    real_ones = torch.ones
    monkeypatch.setattr(
        torch, "ones", lambda n, device=None: real_ones(n)
    )  # 這台沒有 MPS，改在 CPU 上算
    problems = check_env.check()
    out = capsys.readouterr().out
    assert "Apple 晶片的 GPU" in out and "MPS 運算    : 正常" in out
    assert not any("CUDA" in p or "MPS" in p for p in problems)
