# 交接文件：從 WSL 移到 Windows 開發

最後更新：2026-12-08　｜　`main` 位於 `1a0023f`（已合併 PR #1～#3）

這份文件寫給接手 melody-gen 的開發者，包括在 Windows 上接著開發的自己和 Claude Code。內容是 README 沒寫的部分：目前狀態、還沒驗證的地方、設計上的取捨與原因，以及開發中踩過的坑。使用者向的說明在 [README.md](../README.md)，專案規則在 [CLAUDE.md](../CLAUDE.md)。

---

## 1. 目前狀態

- **初版功能已全部完成並合併**：
  - 生成（AMT）
  - 試聽（FluidSynth）
  - 相似度（cardinality score）
  - 音訊前端（RoFormer 人聲分離 + YourMT3+ 轉譜）
  - Gradio 介面
  - start.bat 主選單
  - pre-commit hooks
  - CI 與 release-please
- **測試**：165 個，含 2 個需要 GPU 和模型的測試。CI 跑其中 163 個，GitHub 上三個檢查都是綠的。
- **開發與驗證環境**：WSL2 Ubuntu + RTX 5070。在 Windows 上只實測過兩件事：
  - FluidSynth 的 `.exe` 轉檔
  - `start.bat` 的 WSL 資料夾檢查和錯誤訊息

  2026-12-08 已在原生 Windows 跑過安裝流程和大部分驗證（結果見第 3 節）；剩下需要本人操作選單畫面與瀏覽器的項目。

### GitHub

- repo：https://github.com/alianlbj23/music-generator
- 本機還留著三個已合併的 branch：`feat/initial-version`、`chore/set-github-repo`、`fix/start-bat-wsl-guard`。可以刪掉；GitHub 上要不要刪請自行決定。
- 合併 PR 一律用 **merge commit**，不用 squash，這樣每個 Conventional Commit 都會保留下來，release-please 才能產生完整的 CHANGELOG。

---

## 2. 在 Windows 上建立開發環境

### 2.1 取得程式碼

```bat
git clone https://github.com/alianlbj23/music-generator.git C:\melody-gen
cd C:\melody-gen
```

- **一定要放在本機硬碟的短路徑。** 不要在 `Z:\home\...` 或 `\\wsl.localhost\...` 執行任何 uv 或 start.bat 指令：Windows 和 WSL 會搶同一個 `.venv`，兩邊互相弄壞，上次就發生過。現在 start.bat 會擋下這種情況，但直接下 `uv sync` 不會被擋。
- 路徑短，可以避開 Windows 260 字元的路徑上限。YourMT3 的權重檔在專案底下大約還有 120 個字元。

### 2.2 安裝相依與工具

1. 雙擊 `start.bat`，或在終端機執行 `uv sync --frozen`。
   - Windows 已經有用 WinGet 裝的 uv。
   - 系統裡的 Python 3.10 用不到，uv 會自己管理 Python 3.11。
2. 主選單依序執行：
   - **3. 檢查環境**：確認 PyTorch 是 `2.11.0+cu128`，而且抓得到 RTX 5070。
   - **4. 安裝／修復音訊工具** →「一鍵安裝」：會把 FluidSynth 2.6.3 解壓到 `tools\fluidsynth\`，GeneralUser GS 音色庫下載到 `soundfonts\`。
   - **5. 安裝／修復轉譜工具** →「安裝」：會在 `external\yourmt3\` 建立 YourMT3 自己的環境（約 6.8 GB），權重放在 `models\yourmt3\`（約 536 MB）。
3. 安裝 git hooks。clone 下來的專案不會帶 hooks，要自己裝：
   ```bat
   uv run pre-commit install
   ```
   這會同時裝好 pre-commit 和 commit-msg 兩個 hook。第一次 commit 時，gitleaks hook 會自動下載 Go 並編譯，需要幾分鐘。在 WSL 上不用自己裝 Go 就能運作，Windows 上還沒試過。

### 2.3 模型

模型不用手動處理，第一次用到時會自動下載：

| 模型 | 位置 | 大小 |
|---|---|---|
| AMT | `models\huggingface\` | 約 1.4 GB |
| 人聲分離 | `models\audio-separator\` | 約 870 MB |

想省下載時間的話，可以把 WSL 那份的 `models\audio-separator\`、`models\yourmt3\` 複製過來，它們都是一般檔案。
- `models\huggingface\` 建議不要複製，讓它重新下載。HF 快取在 Linux 上可能含有 symlink，複製過來容易壞。
- **不要複製** `.venv\`、`tools\`、`external\`：這些都和作業系統綁在一起。

### 2.4 帳號與憑證

- Windows 的 `gh` 已經登入 `alianlbj23`，權限包含 repo 和 workflow，git 走 SSH。
- 如果 `git push` 被拒，通常是 Windows 這邊沒有 SSH key。可以執行 `gh auth setup-git` 改走 HTTPS，或在 Windows 上設定 SSH key。

---

## 3. Windows 首次驗證清單（依優先順序）

2026-12-08 在原生 Windows 11（`D:\workspace\music-generator`、RTX 5070、uv 0.13.4）驗證過一輪。打勾的項目是直接呼叫選單背後的函式驗證的，**沒有實際操作選單畫面和瀏覽器**；沒打勾的要本人動手。有問題請記到 issue 或這份文件。

- [ ] `start.bat` 完整流程：沒有 `.venv` → `uv sync` → 主選單。中文能正常顯示，選單上下鍵可以操作。
  - 已驗證 `uv sync --frozen` 從零安裝成功；還沒雙擊 `start.bat` 看選單畫面。
- [x] 選單 **3**：`check_env.py` 抓得到顯示卡（PyTorch `2.11.0+cu128`、compute capability 12.0、CUDA 運算正常）。
- [x] 選單 **4**：FluidSynth zip 下載、SHA-256 驗證、解壓都成功；「試轉 WAV」顯示 ✅。
- [x] 選單 **5**：YourMT3 環境建立成功（PyTorch `2.8.0+cu128`，抓得到 GPU），測試音檔轉譜成功（約 40 秒）。專案放在 `D:\workspace\music-generator` 時最長路徑 196 字元，沒有碰到 260 上限。
- [ ] 選單 **1**：瀏覽器自動開啟 `http://127.0.0.1:7860`。
  - 已驗證 `python -m melody_gen.app --port 7861` 約 4 秒後回應 HTTP 200；`--inbrowser` 和介面操作還沒試。
  - [ ] 上傳 **真實的 mp3**，走完人聲分離和轉譜。
    - 已用 Windows 語音引擎合成的說話聲（wav）跑通 `audio_to_melody_midi`：audio-separator 權重自動下載、ffmpeg 自動就位、分離走 CUDA、轉出 33 個音、第二次使用快取。真實歌曲的 mp3 還沒試。
  - [ ] 上傳 MIDI → 生成 → 試聽、下載 MIDI 和 WAV、鋼琴卷軸、相似度與 ⚠️ 都正常。
  - [x] 檔名是中文的歌曲也能處理（`中文歌名 測試.wav`，含空格，經 `audio_to_melody_midi` 驗證；還沒經過介面上傳）。
- [x] `uv run pytest`：165 個全部通過，包含 2 個 GPU 測試（AMT 模型自動下載）。`ruff check`、`ruff format --check` 也通過。
- [x] 選單 **2**：檢查更新。repo 還沒有 release，`check_for_update` 安靜回傳 `None`。「更新」本身（git pull）沒有執行。
- [x] pre-commit：commit 一個 `.mp3` 被擋下，錯誤訊息是中文、沒有 traceback。gitleaks 在 Windows 上不用自己裝 Go 也能編譯執行。

如果遇到長路徑錯誤，可以開啟 Windows 的 LongPathsEnabled。這是系統設定，需要系統管理員權限，請自行判斷要不要開。

---

## 4. 架構速覽

```
上傳檔 ─┬─ MIDI ───────────────→ midi_utils.read_notes → to_monophonic ─┐
        └─ 音檔 → transcribe.audio_to_melody_midi                          │
                   ├ separate.separate_vocals（audio-separator、RoFormer）  │
                   ├ run_yourmt3（subprocess → external\yourmt3）           │
                   └ to_monophonic，結果依檔案雜湊快取在 outputs\cache\      │
                                                                           ▼
            generate.load_seed（每首一段）→ build_prompt（依序串接）
                      → AMT 生成（logits 遮罩：單一樂器＋音域）→ 只取新生成的部分 → 單旋律
                      → render.render_wav（FluidSynth CLI）
                      → similarity.compare（對每首參考曲的完整旋律）
                      → pianoroll.plot_pianoroll → app.py（Gradio）
```

| 模組 | 職責 |
|---|---|
| `src/melody_gen/config.py` | 讀 `config.toml`，再用 `config.local.toml` 覆寫；路徑常數；驗證設定值範圍 |
| `errors.py` | `UserFacingError`，以及子類 `InvalidInputError`、`ProcessingError`。只有這類例外的訊息會原樣顯示在介面 |
| `midi_utils.py` | `Note`、讀寫 MIDI（mido）、`to_monophonic`、`clip_notes` |
| `generate.py` | AMT 載入（固定 revision）、種子、prompt、遮罩、生成 |
| `similarity.py` | cardinality score、滑動視窗比較 |
| `melody_cleanup.py` | 轉譜後的旋律整理（合併碎片、刪極短雜音、修八度誤判）。規則改版時調高 `transcribe.MELODY_VERSION`，舊快取只會重做整理 |
| `key.py` | 調性估計（Krumhansl–Schmuckler）、多首歌種子移調對齊 |
| `ranking.py` | 候選旋律打分，配合 `generate(oversample=…)` 多生成再挑選 |
| `seed_range.py` | 種子範圍：預設起點、範圍修正、用 ffmpeg 切出範圍試聽檔 |
| `render.py` | 找 FluidSynth 和 SoundFont、MIDI 轉 WAV |
| `separate.py` / `ffmpeg.py` | 人聲分離；確保 ffmpeg 可用 |
| `transcribe.py` | 音檔 → 單旋律 MIDI（快取、呼叫 YourMT3 子程序） |
| `app.py` | Gradio 介面、把錯誤轉成中文、log 寫到 `outputs\logs\app.log` |
| `updater.py` | 檢查 GitHub Releases、`update_project`（git pull + uv sync） |
| `server_security.py` | 伺服器模式的資安邏輯：綁定位址檢查、argon2 密碼、登入鎖定、`data/server.json` 讀寫 |
| `server_tls.py` | 自簽 HTTPS 憑證（`data/tls/`）與指紋 |
| `device.py` | 選運算裝置（CUDA → Apple GPU（MPS）→ CPU）；macOS 上在 import torch 之前設定 `PYTORCH_ENABLE_MPS_FALLBACK=1`（由 `melody_gen/__init__.py` 呼叫） |
| `server_mode.py` | 組出 Gradio `launch()` 參數、偵測位址（Linux 用 `ip`，macOS 用 `ifconfig`）；也是 `server.sh` 呼叫的指令（`status`／`set-password`／`run`…） |
| `scripts\menu.py` 等 | 互動選單（questionary） |
| `scripts\server.py`、`server.sh` | 伺服器模式選單：前者用 questionary（start.bat 選單 6），後者用 bash `select`（只有終端機的 Linux 主機） |
| `scripts\yourmt3_runner.py` | **GPL-3.0**，只在 YourMT3 環境裡執行 |
| `scripts\hooks\` | pre-commit 用的檢查（只用標準函式庫） |
| `scripts\bat_messages\` | start.bat 用的中文訊息 |
| `start.command` | macOS 啟動檔（等同 start.bat）：檢查 Apple 晶片、Xcode Command Line Tools、uv，再跑 `scripts/menu.py`。必須相容 macOS 內建的 bash 3.2 |

---

## 5. 設計決定與原因

1. **Python 3.11**：AMT 上游 requirements 釘的 `transformers==4.29.2` 和 `matplotlib==3.7.1` 最高只有 3.11 的 wheel，選 3.11 保留回退到上游版本的空間。實際使用的是 transformers 5.26，已驗證可以正常生成。
2. **多個種子串成 history prompt，不用 anticipation controls**：用 controls 時，AMT 會把 control 的音符原封不動併回輸出，等於把原曲放進結果。代價是 AMT 的上下文只有 1024 token（約 340 個音），排在越後面的種子影響越大。
3. **生成時加 logits 遮罩**（`_MelodyOnlyModel`）：只允許 program 0 和設定的音域，避免模型把篇幅花在鼓或貝斯上。AMT 的 `generate` 只會用到 `model(ids).logits` 和 `model.device`，所以用包裝類別加遮罩，不需要改上游程式碼。
4. **時間軸上限**：AMT 最多 100 秒，所有種子 + 間隔 + 生成長度不能超過 95 秒（`MAX_TOTAL_SEC`）。介面預設的種子長度會依歌曲數量自動縮短。
5. **相似度和論文的差異**：
   - 時間用「秒」、音高用 MIDI 音高。論文用「拍」和 morphetic pitch，但轉譜結果沒有可靠的拍點和記譜拼法。
   - 時間差容許相鄰格（`time_grid_sec = 0.05`，約 ±75 ms），用來吸收轉譜誤差。
   - 視窗內少於 `min_notes` 個音就不比較，否則兩三個音在平移後幾乎一定對得上。
   - `cardinality_score()` 本身維持論文的精確定義。
   - 門檻 0.5 的推導寫在 `config.toml` 的註解。
6. **GPL 隔離**：YourMT3 用自己的 uv 環境，主程式只透過 subprocess 執行 `python -I -X utf8 yourmt3_runner.py`，從不 import。
   - `-I`：隔離模式，不吃外部的 PYTHONPATH。
   - `-X utf8`：`-I` 會讓 `PYTHONIOENCODING` 失效，改用這個在中文 Windows 上強制 UTF-8。
7. **使用者設定放 `config.local.toml`**（不進 git）：使用者直接改 `config.toml` 的話，選單更新會因為有未 commit 的修改而一直被擋。更新前的檢查也加了 `--untracked-files=no`。
8. **錯誤訊息**：只有 `UserFacingError` 的訊息會原樣顯示。torch、numpy 等函式庫的英文錯誤一律換成中文說明，細節寫進 log。
9. **start.bat 只用英文字元**：cmd 在 `chcp 65001` 下讀取含中文的批次檔時會把行切錯位置，印出半行字，甚至把半行文字當成指令執行。中文訊息改放在 `scripts\bat_messages\*.txt`，用 `type` 印出。

---

## 6. 踩過的坑（改相關程式碼前先看）

| 現象 | 原因／解法 |
|---|---|
| `operator torchvision::nms does not exist` | audio-separator 間接拉進來的 torchvision 是 PyPI 版，和 cu128 的 torch 不相容。已把 torchvision 列為**直接依賴**，並在 `[tool.uv.sources]` 指定 cu128 index（sources 只對直接依賴有效）。 |
| Linux ARM64（GX10／GB10）上 `uv sync` 說平台和 lockfile 不相容 | `[tool.uv] environments` 原本只有 Windows 和 Linux x86_64。已加入 `linux aarch64`。 |
| GB10 上轉譜失敗，錯誤是 `nvrtc: error: invalid value for --gpu-architecture` | GB10 的 compute capability 是 12.1。CUDA 12.8 版 PyTorch 的即時編譯器（NVRTC）不認得它，一般運算沒事，但複數運算（torchaudio 算頻譜）會失敗。ARM64 上主程式和 YourMT3 環境都改用 `cu130` index 的 torch 2.11.0（`[tool.uv.sources]` 用 marker 區分）；x86 維持 cu128。YourMT3 在 x86 用的 torch 2.8.0 沒有 ARM64 的 CUDA 版，所以 ARM64 另外釘 2.11.0。 |
| Ubuntu 上 `apt-get download fluidsynth` 回 401 Unauthorized | 預設候選版本來自 ESM（Ubuntu Pro）套件庫，沒訂閱不能下載。`setup_audio.download_targets` 會用 `apt-cache madison` 挑公開套件庫的版本。 |
| 沒有圖形介面的 Linux 主機上 fluidsynth 啟動失敗，缺 `libSDL2-2.0.so.0` | 已把 `libsdl2-2.0-0` 加進下載解壓的套件清單。 |
| 安裝 YourMT3 時偶爾 `Network is unreachable` | 主機沒有 IPv6 路由，某一次 IPv4 連線失敗後退到 IPv6 就會這樣。`_http_get` 已加上重試（最多 3 次）。 |
| `uv lock` 解不出 macOS 的組合 | audio-separator 在 macOS arm64 上要求 torch 2.13 以上。主程式在 Mac 上改釘 PyPI 的 torch 2.13.0／torchvision 0.28.0（`sys_platform == 'darwin'` 的 marker），其他平台維持 2.11.0；CUDA index 的 sources marker 都排除 darwin。YourMT3 環境在 Mac 上用 PyPI 的 torch 2.8.0。 |
| Mac 上 `uv sync` 編譯 `diffq` 失敗 | `diffq`（demucs 的相依）在 Mac 上只有原始碼套件，需要 C 編譯器。`start.command` 會先檢查 Xcode Command Line Tools，沒有就叫出安裝視窗。 |
| Mac 上 Apple GPU 遇到不支援的運算 | `PYTORCH_ENABLE_MPS_FALLBACK=1` 讓那些運算改用 CPU；這個變數要在 import torch 之前設定，所以放在 `melody_gen/__init__.py`。YourMT3 子程序在 MPS 上失敗時，`transcribe.run_yourmt3` 會改用 `--device cpu` 重跑一次。 |
| 從 Finder 雙擊 `start.command` 時找不到 uv 或 brew | Finder 開的終端機 PATH 很精簡。`start.command` 會補上 `~/.local/bin`、`/opt/homebrew/bin`、`/usr/local/bin`；`render.find_fluidsynth` 和 `setup_audio.find_brew` 也會找 Homebrew 的標準位置。 |
| audio-separator 找不到 ffmpeg | `ffmpeg.ensure_ffmpeg()` 會把 imageio-ffmpeg 附的執行檔複製到 `tools\ffmpeg\`，並加進 PATH。 |
| Gradio 的 `track_tqdm` 沒有作用 | `progress=gr.Progress(...)` 必須放在 `*args` **前面**，當位置參數，Gradio 才會注入。有測試 `test_progress_is_injected_by_gradio_for_both_handlers`。 |
| 介面出現英文的「Value … greater than maximum」 | 這是 `gr.Number` 的 `minimum`／`maximum` 觸發的內建英文訊息。已經拿掉，改由 `load_seed` 用中文驗證。 |
| Linux 上 `find_fluidsynth` 抓到設定檔 | 解壓出來的 `etc/default/fluidsynth` 和執行檔同名。現在只接受 `bin/` 底下的檔案。 |
| `mido.KeySignatureError` 沒有被接住 | 它繼承自 `Exception`，不在原本捕捉的例外清單裡。已加入。真實世界的 MIDI 常有不合法的調號。 |
| 照抄的旋律相似度偏低 | 轉譜的時間誤差剛好跨過格子邊界。已改成相鄰格也算對齊。 |
| `.venv\Lib` 刪不掉、環境被重建 | 從 Windows 對 WSL 資料夾執行了 uv。見 2.1 節。 |
| pre-commit 擋下 commit：「files were modified by this hook」 | ruff format 自動改了檔案，重新 `git add` 後再 commit 即可。 |
| 合成音檔轉譜時整段漏抓 | YourMT3+ 對純正弦波或鋸齒波的反應很差。測試用 GM 53「Voice Oohs」渲染的合成人聲比較好。 |
| 合成音檔走完整流程時「轉譜結果沒有任何音符」 | 人聲分離模型會把 SoundFont 的「Voice Oohs」整段判成非人聲，`vocals.wav` 全是 0。上一列的做法只適用於直接呼叫 YourMT3；要測「分離 + 轉譜」請用真人聲音或語音引擎合成的聲音。 |
| 伺服器模式啟動了，但其他裝置連不上 | Windows 防火牆對 uv 的 `cpython-3.11…\python.exe` 留下了「封鎖」規則（防火牆詢問視窗被取消或沒人按時會這樣）。到「允許應用程式通過防火牆」把它改成允許私人網路。伺服器本身可以用本機的 `curl -k https://<綁定位址>:7860/` 確認有在監聽。 |
| Gradio 的登入函式拿不到來源 IP | `launch(auth=fn)` 只傳帳號和密碼。伺服器模式用 `app_kwargs={"middleware": [...]}` 加一層純 ASGI middleware，把來源 IP 放進 ContextVar（`server_security.client_address`）。Gradio 的 `/login` 是同步呼叫登入函式，所以讀得到。升級 Gradio 後要重新確認這一點。 |
| 下載小檔案時顯示「100%（0.0 / 0.0 MB）」 | 只是進度文字的顯示問題（例如音色庫的授權檔），檔案有正常下載。尚未修正。 |

---

## 7. 開發流程

```bat
git switch -c feat/xxx
uv run pytest                              :: 全部測試（含 GPU 和模型）
uv run pytest -m "not slow and not gpu"    :: 和 CI 相同的範圍
uv run ruff check . && uv run ruff format --check .
git commit -m "feat: 說明"                  :: Conventional Commits，hook 會檢查格式
git push -u origin feat/xxx
gh pr create ... ; gh pr checks --watch ; gh pr merge --merge
```

- 需要模型或 GPU 的測試要標上 `@pytest.mark.slow` 和 `@pytest.mark.gpu`。CI 不下載模型、沒有 GPU。
- 開發者請用 `uv sync --frozen` 或 `uv run --frozen`。不加 `--frozen` 時，如果 release-please 改過版本號，uv 會改寫 `uv.lock`（見 8 節）。
- 介面錯誤的細節在 `outputs\logs\app.log`。YourMT3 安裝的記錄在 `external\yourmt3\logs\`。

---

## 8. 待辦與已知問題

**需要你決定或動手：**
- [ ] 建立 PAT，存成 repo secret `RELEASE_PLEASE_TOKEN`，步驟見 README「設定自動發版」。這一項可以不做：沒有這個 secret 時 release-please 會自動跳過，只是不會有發版 PR 和 GitHub Release。
- [ ] 決定專案本身的 LICENSE。`scripts/yourmt3_runner.py` 必須是 GPL-3.0。
- [ ] 刪除已合併的 branch（本機和 GitHub）。

**已知問題：**
- release-please 只會改 `pyproject.toml` 的版本號，不會同步 `uv.lock`。
- 同一段旋律用不同速度演奏時，相似度可能認不出來。大調改小調這類改寫，會被當成不同的旋律。
- 轉譜品質取決於人聲是否清楚；純樂器或人聲被伴奏蓋住的歌會轉出很少音。
- 單旋律整理是「同時間只留最高音」，遇到和聲或第二聲部時可能選錯音。
- 一次最多 8 首歌、5 個候選（`MAX_SONGS`、`MAX_CANDIDATES`）。
- `outputs\sessions\` 不會自動清理。
- **macOS 尚未在實機上驗證**（只驗證了 lockfile 解析、Mac 版 wheel 存在，以及單元測試和啟動檔分支的模擬）。第一次在 Mac 上跑時要確認：`uv sync` 成功、檢查環境顯示 MPS、YourMT3 安裝與轉譜、FluidSynth 試轉、生成速度。

---

## 9. 給 Windows 上的 Claude Code

- 專案規則會隨 repo 帶過去（`CLAUDE.md`）。WSL 上的 Claude 記憶存在 WSL 的 `~/.claude/`，**不會**跟過去。需要的話請重新告訴 Claude 這兩件事：
  1. 這個專案的多階段任務要一路做完，只有需要本人動手的事才停下來問。
  2. 開發環境是 Windows + RTX 5070，PyTorch 必須用 cu128 以上的版本。
- Windows 的 `gh` 已經登入，Claude 可以直接用它開 PR 和看 CI。
