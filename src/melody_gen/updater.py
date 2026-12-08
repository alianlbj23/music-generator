"""檢查 GitHub Releases 是否有新版本，以及執行更新（git pull + uv sync）。

隱私：檢查更新只對 api.github.com 發一個 GET 請求查詢最新版本號，
不附帶任何使用者資料（沒有 body、沒有 cookie，只有 Accept 與固定的 User-Agent）。
"""

from __future__ import annotations

import http.client
import json
import logging
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

log = logging.getLogger(__name__)

TIMEOUT_SEC = 5
_REPO_RE = re.compile(
    r"^(?:https://github\.com/|git@github\.com:)"
    r"(?P<owner>[A-Za-z0-9-]+)/(?P<repo>[A-Za-z0-9._-]+?)(?:\.git)?/?$"
)
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def parse_repo(url: str) -> tuple[str, str] | None:
    m = _REPO_RE.match((url or "").strip())
    return (m["owner"], m["repo"]) if m else None


def _version_tuple(text: str) -> tuple[int, int, int] | None:
    m = _VERSION_RE.search(text or "")
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def is_newer(latest_tag: str, current: str) -> bool:
    latest, cur = _version_tuple(latest_tag), _version_tuple(current)
    return latest is not None and cur is not None and latest > cur


def current_version() -> str:
    try:
        return metadata.version("melody-gen")
    except metadata.PackageNotFoundError:
        return "0.0.0"


def fetch_latest_tag(owner: str, repo: str) -> str | None:
    """查 GitHub 最新 release 的 tag；只送出版本查詢，不帶任何使用者資料。"""
    req = urllib.request.Request(
        f"https://api.github.com/repos/{owner}/{repo}/releases/latest",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "melody-gen-update-check"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
        data = json.loads(resp.read(1 << 20))
    tag = data.get("tag_name") if isinstance(data, dict) else None
    return tag if isinstance(tag, str) else None


def check_for_update(
    repo_url: str,
    current: str,
    fetch: Callable[[str, str], str | None] = fetch_latest_tag,
) -> str | None:
    """有新版回傳新版 tag；沒設定 repo、查不到（沒網路、repo 不存在或私有）都安靜回傳 None。"""
    parsed = parse_repo(repo_url)
    if parsed is None:
        return None
    try:
        latest = fetch(*parsed)
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        ValueError,
    ) as exc:
        # 依需求安靜略過，只記在 debug log
        log.debug("檢查更新失敗：%s", exc)
        return None
    return latest if latest and is_newer(latest, current) else None


def _run(cmd: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def update_project(root: Path) -> tuple[bool, str]:
    """git pull + uv sync。有未 commit 的修改時不動作。回傳（是否成功, 中文訊息）。"""
    git, uv = shutil.which("git"), shutil.which("uv")
    if not git:
        return False, "找不到 git，請先安裝 Git（https://git-scm.com/）"
    if not uv:
        return False, "找不到 uv，請重新執行啟動檔（Windows：start.bat；Mac：start.command）"
    try:
        status = _run([git, "status", "--porcelain", "--untracked-files=no"], root, 30)
        if status.returncode != 0:
            return False, "這個資料夾不是 git 專案，無法自動更新（請用 git clone 下載）"
        if status.stdout.strip():
            return (
                False,
                "有尚未 commit 的修改，為了不覆蓋你的變更，已停止更新。請先 commit 或還原後再試。",
            )
        pull = _run([git, "pull", "--ff-only"], root, 120)
        if pull.returncode != 0:
            log.error("git pull 失敗：%s", pull.stderr)
            return False, "下載更新失敗（git pull）。可能是網路問題，或本機分支與遠端不同步。"
        sync = _run([uv, "sync", "--frozen"], root, 1800)
        if sync.returncode != 0:
            log.error("uv sync 失敗：%s", sync.stderr)
            return False, "更新套件失敗（uv sync），請確認網路後再試一次。"
    except subprocess.TimeoutExpired:
        return False, "更新逾時，請確認網路後再試一次。"
    summary = pull.stdout.strip().splitlines()[-1] if pull.stdout.strip() else "完成"
    return True, f"更新完成：{summary}"
