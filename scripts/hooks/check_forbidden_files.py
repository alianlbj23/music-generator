"""擋下不該進 git 的檔案：音檔、MIDI、模型權重、SoundFont、.env、資料與產出資料夾。

只用標準函式庫，pre-commit 與 CI 都直接呼叫：
  python scripts/hooks/check_forbidden_files.py <檔案…>
  python scripts/hooks/check_forbidden_files.py --all   # 檢查 git ls-files 的全部檔案
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import PurePosixPath

FORBIDDEN_SUFFIXES = {
    # 音檔
    ".mp3", ".wav", ".flac", ".m4a", ".ogg",
    # MIDI
    ".mid", ".midi",
    # 模型權重
    ".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".onnx",
    # SoundFont
    ".sf2", ".sf3",
}  # fmt: skip
FORBIDDEN_DIRS = {"data", "outputs", "models", "soundfonts", "external", "tools"}
ALLOWED_ENV_FILES = {".env.example"}


def is_forbidden(path: str) -> bool:
    p = PurePosixPath(path.replace("\\", "/"))
    name = p.name.lower()
    if p.suffix.lower() in FORBIDDEN_SUFFIXES:
        return True
    if (name == ".env" or name.startswith(".env.")) and name not in ALLOWED_ENV_FILES:
        return True
    return bool(p.parts) and p.parts[0] in FORBIDDEN_DIRS


def _git_ls_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, check=True, timeout=60
    ).stdout
    return [f for f in out.decode("utf-8").split("\0") if f]


def main(argv: list[str]) -> int:
    # Windows 中文版的管線編碼是 cp950，印 ❌ 會出錯；統一用 UTF-8 輸出
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    files = _git_ls_files() if argv == ["--all"] else argv
    bad = [f for f in files if is_forbidden(f)]
    if not bad:
        return 0
    print("❌ 下列檔案不能放進 git（音檔、MIDI、模型權重、音色庫、.env 或資料夾）：")
    for f in bad:
        print(f"   - {f}")
    print("請用 `git restore --staged <檔案>` 取消加入；這些檔案應該只留在本機。")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
