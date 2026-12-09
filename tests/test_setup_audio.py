import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# gx10（Ubuntu 24.04 ARM64）上 `apt-cache madison fluidsynth libfluidsynth3` 的實際輸出
MADISON = """\
fluidsynth | 2.3.4-1ubuntu0.1~esm1 | https://esm.ubuntu.com/apps/ubuntu noble-apps-security/main arm64 Packages
fluidsynth | 2.3.4-1build3 | http://ports.ubuntu.com/ubuntu-ports noble/universe arm64 Packages
libfluidsynth3 | 2.3.4-1ubuntu0.1~esm1 | https://esm.ubuntu.com/apps/ubuntu noble-apps-security/main arm64 Packages
libfluidsynth3 | 2.3.4-1build3 | http://ports.ubuntu.com/ubuntu-ports noble/universe arm64 Packages
libjack-jackd2-0 | 1.9.21~dfsg-3ubuntu3 | http://ports.ubuntu.com/ubuntu-ports noble/main arm64 Packages
"""


@pytest.fixture(scope="module")
def audio_mod():
    spec = importlib.util.spec_from_file_location(
        "setup_audio_under_test", ROOT / "scripts" / "setup_audio.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop(spec.name, None)


def test_esm_only_versions_are_skipped(audio_mod):
    """ESM（Ubuntu Pro）的套件沒有訂閱會回 401，要改抓公開套件庫的版本。"""
    targets = audio_mod.download_targets(
        ["fluidsynth", "libfluidsynth3", "libjack-jackd2-0"], MADISON
    )
    assert targets == [
        "fluidsynth=2.3.4-1build3",
        "libfluidsynth3=2.3.4-1build3",
        "libjack-jackd2-0=1.9.21~dfsg-3ubuntu3",
    ]


def test_packages_unknown_to_madison_are_left_to_apt(audio_mod):
    assert audio_mod.download_targets(["fluidsynth", "libspa-0.2-modules"], MADISON) == [
        "fluidsynth=2.3.4-1build3",
        "libspa-0.2-modules",
    ]
    assert audio_mod.download_targets(["fluidsynth"], "") == ["fluidsynth"]


def test_newest_public_version_wins(audio_mod):
    text = (
        "pkg | 3.0-esm | https://esm.ubuntu.com/apps/ubuntu noble Packages\n"
        "pkg | 2.0 | http://archive.ubuntu.com/ubuntu noble-updates/universe amd64 Packages\n"
        "pkg | 1.0 | http://archive.ubuntu.com/ubuntu noble/universe amd64 Packages\n"
    )
    assert audio_mod.download_targets(["pkg"], text) == ["pkg=2.0"]


def test_package_only_available_from_esm_is_left_to_apt(audio_mod):
    text = "pkg | 3.0-esm | https://esm.ubuntu.com/apps/ubuntu noble Packages\n"
    assert audio_mod.download_targets(["pkg"], text) == ["pkg"]


def test_malformed_lines_are_ignored(audio_mod):
    text = "garbage\n\npkg | 1.0\n | | \npkg | 2.0 | http://archive.ubuntu.com/ubuntu x Packages\n"
    assert audio_mod.download_targets(["pkg"], text) == ["pkg=2.0"]


# ---------------------------------------------------------------- macOS：用 Homebrew 安裝


def test_macos_installs_fluidsynth_with_homebrew(audio_mod, monkeypatch):
    calls = []
    monkeypatch.setattr(audio_mod.sys, "platform", "darwin")
    monkeypatch.setattr(audio_mod, "find_brew", lambda: "/opt/homebrew/bin/brew")
    monkeypatch.setattr(
        audio_mod.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw.get("timeout")))
    )
    audio_mod.install_fluidsynth()
    assert calls == [
        (["/opt/homebrew/bin/brew", "install", "fluidsynth"], audio_mod.BREW_TIMEOUT_SEC)
    ]


def test_macos_without_homebrew_explains_what_to_do(audio_mod, monkeypatch):
    monkeypatch.setattr(audio_mod.sys, "platform", "darwin")
    monkeypatch.setattr(audio_mod, "find_brew", lambda: None)
    with pytest.raises(RuntimeError, match="brew.sh"):
        audio_mod.install_fluidsynth()


def test_find_brew_checks_standard_locations(audio_mod, monkeypatch, tmp_path):
    brew = tmp_path / "bin" / "brew"
    brew.parent.mkdir()
    brew.write_text("")
    brew.chmod(0o755)
    monkeypatch.setattr(audio_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(audio_mod, "BREW_DIRS", [tmp_path / "nowhere", tmp_path / "bin"])
    assert audio_mod.find_brew() == str(brew)
    monkeypatch.setattr(audio_mod, "BREW_DIRS", [tmp_path / "nowhere"])
    assert audio_mod.find_brew() is None


def test_unsupported_platform_is_rejected(audio_mod, monkeypatch):
    monkeypatch.setattr(audio_mod.sys, "platform", "sunos5")
    with pytest.raises(RuntimeError, match="macOS"):
        audio_mod.install_fluidsynth()
