# melody-gen 專案規則

旋律生成器：使用者上傳喜歡的歌（mp3 或 MIDI），選種子片段，由 AI 生成全新的單旋律，並顯示與原曲的相似度。

## 全程規則

1. 一律用繁體中文回覆和撰寫說明文件（程式碼、指令、變數名稱維持英文）。
2. 使用者不想背指令：所有給使用者用的工具都做成互動選單（`questionary`），不要靠記指令參數。
3. 音檔、MIDI、模型權重、token 絕對不能進 git（見 `.gitignore` 與 pre-commit hook）。
4. YourMT3 是 GPL-3.0：放在 `external/yourmt3/`，用它自己的 uv 環境；主程式只能用 subprocess 呼叫，不能 import。`external/` 不進 git。
5. 模型權重放 `models/`，不隨程式散布。
6. 相似度只能稱為「相似度」，不能寫成「不侵權」或「原創保證」。
7. 每個階段做完先自己驗證（跑測試或實際執行），通過才進下一階段；用 git 在本機 commit，commit 訊息用 Conventional Commits 格式（`feat:` / `fix:` / `chore:` …），不要 push。

## 常用指令（開發者用）

- 安裝相依：`uv sync`
- 測試：`uv run pytest`（需要模型或 GPU 的測試標記為 `slow` / `gpu`，CI 以 `-m "not slow and not gpu"` 跳過）
- Lint／格式：`uv run ruff check .`、`uv run ruff format .`
- 環境檢查：`uv run python scripts/check_env.py`

## 架構

- `src/melody_gen/`：主程式（generate、render、similarity、transcribe、separate、app）
- `scripts/`：給使用者的互動選單工具與環境檢查
- `config.toml`：相似度門檻、GitHub repo 網址等設定
- 資料夾 `models/`、`soundfonts/`、`tools/`、`external/`、`outputs/`、`data/` 都不進 git
