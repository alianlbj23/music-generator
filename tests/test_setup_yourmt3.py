import importlib.util
import sys
import tomllib
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def setup_mod():
    spec = importlib.util.spec_from_file_location(
        "setup_yourmt3_under_test", ROOT / "scripts" / "setup_yourmt3.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop(spec.name, None)


# ---------------------------------------------------------------- 獨立環境的平台設定


def test_runtime_pyproject_supports_windows_x86_linux_and_arm_linux(setup_mod):
    cfg = tomllib.loads(setup_mod.PYPROJECT_TOML)
    envs = " ".join(cfg["tool"]["uv"]["environments"])
    assert "AMD64" in envs and "x86_64" in envs and "aarch64" in envs


def test_runtime_torch_is_pinned_per_platform(setup_mod):
    deps = tomllib.loads(setup_mod.PYPROJECT_TOML)["project"]["dependencies"]
    torch = sorted(d for d in deps if d.startswith("torch=="))
    # cu128 的 torch 2.8.0 沒有 ARM64 版，所以 ARM64 另外釘一個版本
    assert torch == [
        "torch==2.11.0; platform_machine == 'aarch64'",
        "torch==2.8.0; platform_machine != 'aarch64'",
    ]
    audio = sorted(d for d in deps if d.startswith("torchaudio=="))
    assert [a.split(";")[0] for a in audio] == ["torchaudio==2.11.0", "torchaudio==2.8.0"]


def test_every_runtime_constraint_is_an_exact_pin(setup_mod):
    constraints = tomllib.loads(setup_mod.PYPROJECT_TOML)["tool"]["uv"]["constraint-dependencies"]
    assert all("==" in c for c in constraints)
    # 跟著 torch 版本走的套件，兩種平台各有一個 pin
    for name in ("setuptools", "triton"):
        pins = [c for c in constraints if c.startswith(f"{name}==")]
        assert len(pins) == 2 and any("== 'aarch64'" in p for p in pins), name
    # CUDA 12 的函式庫只給非 ARM64，CUDA 13 的只給 ARM64
    assert all("!= 'aarch64'" in c for c in constraints if "-cu12==" in c)
    assert all("== 'aarch64'" in c for c in constraints if "-cu13==" in c)
    assert any(c.startswith("nvidia-cuda-nvrtc==13.") for c in constraints)


def test_arm64_uses_the_cuda_13_index(setup_mod):
    """GB10 的 compute capability 是 12.1，CUDA 12.8 的 NVRTC 不認得，算頻譜會失敗。"""
    cfg = tomllib.loads(setup_mod.PYPROJECT_TOML)["tool"]["uv"]
    by_marker = {s["marker"]: s["index"] for s in cfg["sources"]["torch"]}
    assert by_marker["platform_machine == 'aarch64'"] == "pytorch-cu130"
    assert by_marker["platform_machine != 'aarch64'"] == "pytorch-cu128"
    assert cfg["sources"]["torchaudio"] == cfg["sources"]["torch"]
    assert {i["name"] for i in cfg["index"]} == {"pytorch-cu128", "pytorch-cu130"}


# ---------------------------------------------------------------- 下載重試


class _Resp:
    def __init__(self, data):
        self._data = data

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_http_get_retries_transient_network_errors(setup_mod, monkeypatch):
    calls = []

    def flaky(req, timeout):
        calls.append(timeout)
        if len(calls) < 3:
            raise urllib.error.URLError(OSError(101, "Network is unreachable"))
        return _Resp(b"ok")

    monkeypatch.setattr(setup_mod.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(setup_mod.time, "sleep", lambda s: None)
    assert setup_mod._http_get("https://example.invalid/x") == b"ok"
    assert len(calls) == 3 and all(t == setup_mod.HTTP_TIMEOUT for t in calls)


def test_http_get_gives_up_after_limited_attempts(setup_mod, monkeypatch):
    calls = []

    def always_down(req, timeout):
        calls.append(1)
        raise urllib.error.URLError(OSError(101, "Network is unreachable"))

    monkeypatch.setattr(setup_mod.urllib.request, "urlopen", always_down)
    monkeypatch.setattr(setup_mod.time, "sleep", lambda s: None)
    with pytest.raises(urllib.error.URLError):
        setup_mod._http_get("https://example.invalid/x")
    assert len(calls) == setup_mod.HTTP_ATTEMPTS


def test_http_get_does_not_retry_http_errors_like_404(setup_mod, monkeypatch):
    calls = []

    def not_found(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(setup_mod.urllib.request, "urlopen", not_found)
    monkeypatch.setattr(setup_mod.time, "sleep", lambda s: None)
    with pytest.raises(urllib.error.HTTPError):
        setup_mod._http_get("https://example.invalid/x")
    assert len(calls) == 1


def test_http_get_only_allows_https(setup_mod):
    with pytest.raises(ValueError):
        setup_mod._http_get("http://example.invalid/x")
