"""安裝／修復音訊工具（FluidSynth + SoundFont 音色庫）的互動選單。

換電腦時重跑這支就好：uv run python scripts/setup_audio.py
（start.bat 選單的「安裝／修復音訊工具」也是呼叫這支）
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import questionary

from melody_gen.config import OUTPUTS_DIR, SOUNDFONTS_DIR, TOOLS_DIR
from melody_gen.downloads import download

log = logging.getLogger("setup_audio")

FLUIDSYNTH_DIR = TOOLS_DIR / "fluidsynth"

# Windows：FluidSynth 官方 GitHub release（LGPL-2.1），固定版本與雜湊
FLUIDSYNTH_WIN_URL = (
    "https://github.com/FluidSynth/fluidsynth/releases/download/v2.6.3/"
    "fluidsynth-v2.6.3-win10-x64-cpp11.zip"
)
FLUIDSYNTH_WIN_SHA256 = "5522023a247de0e7d27c7678733d5abe7a591ef3b5fa400a520b8b50e0ae3791"

# Linux（Debian/Ubuntu）：不需 sudo，用 apt-get download 下載套件後解壓到 tools/
LINUX_DEB_PACKAGES = [
    "fluidsynth",
    "libfluidsynth3",
    "libinstpatch-1.0-2",
    "libpipewire-0.3-0t64",
    "libjack-jackd2-0",
    "libspa-0.2-modules",
    # 桌面版 Ubuntu 通常已內建；沒有圖形介面的伺服器（例如 GX10）上沒有，fluidsynth 會啟動失敗
    "libsdl2-2.0-0",
]

# macOS：用 Homebrew 安裝（不需要 sudo）。從 Finder 雙擊啟動時 PATH 可能沒有 brew，所以也找標準位置
BREW_DIRS = [Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
BREW_TIMEOUT_SEC = 30 * 60

# SoundFont：GeneralUser GS v2.0.3（S. Christian Collins），免費授權，可用於商業用途
SOUNDFONT_NAME = "GeneralUser-GS.sf2"
SOUNDFONT_URL = (
    "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/"
    "684543d5e5efaef08d02be50dcda8d552478fa60/GeneralUser-GS.sf2"
)
SOUNDFONT_SHA256 = "9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe"
SOUNDFONT_LICENSE_URL = (
    "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/"
    "684543d5e5efaef08d02be50dcda8d552478fa60/documentation/LICENSE.txt"
)

CMD_TIMEOUT_SEC = 300


def install_fluidsynth_windows() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        zpath = download(FLUIDSYNTH_WIN_URL, Path(tmp) / "fluidsynth.zip", FLUIDSYNTH_WIN_SHA256)
        if FLUIDSYNTH_DIR.exists():
            shutil.rmtree(FLUIDSYNTH_DIR)
        FLUIDSYNTH_DIR.mkdir(parents=True)
        with zipfile.ZipFile(zpath) as zf:
            for name in zf.namelist():
                target = (FLUIDSYNTH_DIR / name).resolve()
                if FLUIDSYNTH_DIR.resolve() not in target.parents and target != FLUIDSYNTH_DIR:
                    raise ValueError(f"壓縮檔內有不安全的路徑：{name}")
            zf.extractall(FLUIDSYNTH_DIR)


def download_targets(packages: list[str], madison_output: str) -> list[str]:
    """決定每個套件要下載哪個版本（`套件=版本`）。

    Ubuntu 的預設候選版本可能來自 ESM（Ubuntu Pro）套件庫，沒有訂閱時下載會回 401。
    這裡依 `apt-cache madison` 的輸出（新的版本在前），選第一個不是來自 ESM 的版本；
    查不到或只有 ESM 版本的套件維持原樣，交給 apt 自己決定。
    """
    chosen: dict[str, str] = {}
    for line in madison_output.splitlines():
        parts = [x.strip() for x in line.split("|")]
        if len(parts) != 3 or not all(parts):
            continue
        name, version, source = parts
        if "esm.ubuntu.com" in source:
            continue
        chosen.setdefault(name, version)
    return [f"{p}={chosen[p]}" if p in chosen else p for p in packages]


def _madison(packages: list[str]) -> str:
    apt_cache = shutil.which("apt-cache")
    if not apt_cache:
        return ""
    try:
        proc = subprocess.run(
            [apt_cache, "madison", *packages],
            capture_output=True, text=True, timeout=CMD_TIMEOUT_SEC, check=False,
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"  （查不到套件版本清單，改用 apt 的預設版本：{exc}）")
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def install_fluidsynth_linux() -> None:
    apt_get = shutil.which("apt-get")
    dpkg = shutil.which("dpkg")
    if not apt_get or not dpkg:
        raise RuntimeError(
            "這台 Linux 沒有 apt-get。請用系統的套件管理員安裝 fluidsynth（例如 dnf install fluidsynth）"
        )
    with tempfile.TemporaryDirectory() as tmp:
        print("  用 apt-get download 下載套件（不需要 sudo）…")
        subprocess.run(
            [apt_get, "download", *download_targets(LINUX_DEB_PACKAGES, _madison(LINUX_DEB_PACKAGES))],
            cwd=tmp, check=True, timeout=CMD_TIMEOUT_SEC,
        )  # fmt: skip
        if FLUIDSYNTH_DIR.exists():
            shutil.rmtree(FLUIDSYNTH_DIR)
        FLUIDSYNTH_DIR.mkdir(parents=True)
        for deb in sorted(Path(tmp).glob("*.deb")):
            subprocess.run(
                [dpkg, "-x", str(deb), str(FLUIDSYNTH_DIR)], check=True, timeout=CMD_TIMEOUT_SEC
            )


def find_brew() -> str | None:
    found = shutil.which("brew")
    if found:
        return found
    for d in BREW_DIRS:
        cand = d / "brew"
        if cand.is_file():
            return str(cand)
    return None


def install_fluidsynth_macos() -> None:
    brew = find_brew()
    if not brew:
        raise RuntimeError(
            "這台 Mac 沒有 Homebrew。請先到 https://brew.sh 依照說明安裝 Homebrew，"
            "再回到選單重新選「安裝／修復音訊工具」。"
        )
    print("  用 Homebrew 安裝 fluidsynth（第一次可能要幾分鐘）…")
    subprocess.run([brew, "install", "fluidsynth"], check=True, timeout=BREW_TIMEOUT_SEC)


def install_fluidsynth() -> None:
    print("▶ 安裝 FluidSynth …")
    if sys.platform == "win32":
        install_fluidsynth_windows()
    elif sys.platform.startswith("linux"):
        install_fluidsynth_linux()
    elif sys.platform == "darwin":
        install_fluidsynth_macos()
    else:
        raise RuntimeError("目前只支援 Windows、Linux 與 macOS")
    print("  FluidSynth 安裝完成")


def install_soundfont() -> None:
    print("▶ 下載 SoundFont 音色庫 GeneralUser GS（約 31 MB）…")
    download(SOUNDFONT_URL, SOUNDFONTS_DIR / SOUNDFONT_NAME, SOUNDFONT_SHA256, timeout=120)
    download(SOUNDFONT_LICENSE_URL, SOUNDFONTS_DIR / "GeneralUser-GS-LICENSE.txt", timeout=60)
    print("  音色庫下載完成")


def check_status() -> bool:
    """檢查並試轉一段 WAV；成功回傳 True。"""
    from melody_gen.midi_utils import Note, write_notes
    from melody_gen.render import AudioToolMissing, find_fluidsynth, find_soundfont, render_wav

    ok = True
    try:
        print(f"FluidSynth：{find_fluidsynth()}")
    except AudioToolMissing as exc:
        print(f"FluidSynth：❌ {exc}")
        ok = False
    try:
        print(f"音色庫    ：{find_soundfont()}")
    except AudioToolMissing as exc:
        print(f"音色庫    ：❌ {exc}")
        ok = False
    if not ok:
        return False
    test_dir = OUTPUTS_DIR / "setup_test"
    midi = test_dir / "scale.mid"
    scale = [60, 62, 64, 65, 67, 69, 71, 72]
    write_notes([Note(i * 0.3, i * 0.3 + 0.28, p) for i, p in enumerate(scale)], midi)
    try:
        wav = render_wav(midi, test_dir / "scale.wav")
    except (RuntimeError, OSError) as exc:
        log.exception("試轉失敗")
        print(f"試轉 WAV  ：❌ {exc}")
        return False
    print(f"試轉 WAV  ：✅ {wav}（{wav.stat().st_size / 1024:.0f} KB）")
    return True


def _run_step(label: str, fn) -> bool:
    try:
        fn()
        return True
    except subprocess.TimeoutExpired:
        print(f"❌ {label}逾時，請確認網路後再試一次")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        log.exception("%s失敗", label)
        print(f"❌ {label}失敗：{exc}")
    return False


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    while True:
        choice = questionary.select(
            "音訊工具（試聽用）要做什麼？",
            choices=[
                "一鍵安裝（FluidSynth + 音色庫）",
                "只安裝／修復 FluidSynth",
                "只下載音色庫",
                "檢查狀態並試轉一段 WAV",
                "離開",
            ],
        ).ask()
        if choice is None or choice == "離開":
            return 0
        if choice.startswith("一鍵"):
            if _run_step("安裝 FluidSynth", install_fluidsynth) and _run_step(
                "下載音色庫", install_soundfont
            ):
                check_status()
        elif choice.startswith("只安裝"):
            _run_step("安裝 FluidSynth", install_fluidsynth)
        elif choice.startswith("只下載"):
            _run_step("下載音色庫", install_soundfont)
        else:
            check_status()
        print()


if __name__ == "__main__":
    sys.exit(main())
