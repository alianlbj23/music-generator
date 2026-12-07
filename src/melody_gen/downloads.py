"""下載檔案（含逾時、SHA-256 驗證、進度顯示）。"""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

USER_AGENT = "melody-gen-setup"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str | None = None, timeout: float = 60.0) -> Path:
    """下載 url 到 dest；給 sha256 時會驗證，不符就刪掉並丟出 ValueError。"""
    if not url.startswith("https://"):
        raise ValueError("只允許 https 下載")
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_pct = -10
                while chunk := resp.read(1 << 20):
                    tmp.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = done * 100 // total
                        if pct >= last_pct + 10:
                            print(f"  下載中… {pct}%（{done / 1e6:.1f} / {total / 1e6:.1f} MB）")
                            last_pct = pct
        except BaseException:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    if sha256 is not None:
        actual = sha256_of(tmp_path)
        if actual.lower() != sha256.lower():
            tmp_path.unlink(missing_ok=True)
            raise ValueError(f"檔案驗證失敗（SHA-256 不符）：{url}")
    shutil.move(str(tmp_path), dest)
    return dest
