"""檢查 commit 訊息是否符合 Conventional Commits，不符合時用繁體中文說明正確寫法。

pre-commit 的 commit-msg 階段呼叫：python scripts/hooks/check_commit_msg.py <訊息檔>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TYPES = (
    "feat",
    "fix",
    "chore",
    "docs",
    "style",
    "refactor",
    "perf",
    "test",
    "build",
    "ci",
    "revert",
)
PATTERN = re.compile(rf"^(?:{'|'.join(TYPES)})(?:\([^()\s]+\))?!?: \S.*$")
# git 自動產生的訊息直接放行
AUTO_PREFIXES = ("Merge ", 'Revert "', "fixup! ", "squash! ", "amend! ")

HELP = f"""❌ commit 訊息格式不正確：「{{first}}」

正確格式（Conventional Commits）：
  <類型>: <簡短說明>
  <類型>(<範圍>): <簡短說明>

類型只能是：{", ".join(TYPES)}
注意冒號後面要有一個半形空格，類型用小寫。

範例：
  feat: 新增相似度計算
  fix(ui): 修正進度條不會動
  docs: 更新安裝說明
  chore: 升級套件版本"""


def validate(message: str) -> str | None:
    """格式正確回傳 None，否則回傳中文說明。"""
    lines = [ln for ln in message.splitlines() if not ln.startswith("#")]
    first = next((ln for ln in lines if ln.strip()), "").rstrip()
    if first.startswith(AUTO_PREFIXES) or PATTERN.match(first):
        return None
    return HELP.format(first=first)


def main(argv: list[str]) -> int:
    # Windows 中文版的管線編碼是 cp950，印 ❌ 會出錯；統一用 UTF-8 輸出
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(argv) != 1:
        print("用法：check_commit_msg.py <commit 訊息檔>")
        return 2
    err = validate(Path(argv[0]).read_text(encoding="utf-8"))
    if err:
        print(err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
