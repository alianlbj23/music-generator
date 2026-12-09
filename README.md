# 🎵 旋律生成器 melody-gen

上傳幾首你喜歡的歌（mp3 或 MIDI），從每首歌各選一段「種子片段」，AI 會生成一段**全新的單旋律**，並列出它和每首原曲的**相似度**，幫你避開跟原曲太像的結果。

> ⚠️ 相似度只是旋律上的參考數值，不代表任何法律判斷。

## 功能

- **上傳歌曲**：可一次上傳多首 mp3、wav、flac、m4a、ogg 或 MIDI。
  - 音檔會先用 RoFormer 模型分離人聲，再用 YourMT3+ 轉成旋律，最後整理一次（接回被切碎的長音、去掉極短的雜音、修正八度誤判）。
  - MIDI 會直接整理成單旋律（同一時間只留最高音）。
  - 同一首歌第二次上傳會直接使用快取。
- **選種子片段**：每首歌用滑桿選起點和長度，旋律圖會標出選定範圍，並可以只試聽選定的那一段。預設起點會自動跳到第一個音，前奏沒有旋律的歌不用自己找。
- **生成**：Anticipatory Music Transformer（`stanford-crfm/music-medium-800k`）會接著種子往下寫，可調整三項：
  - 生成長度
  - 創意程度（保守 ←→ 大膽）
  - 候選數量（預設 3 個）
- **提高生成品質的處理**：
  - 上傳多首歌時，會先把後面幾首的種子移到第一首的調和音域再接起來，生成完會說明移了幾個半音。
  - 每個候選實際會生成 3 段，再自動留下比較像完整旋律的（在調內、沒有長時間空白、不亂跳）。這只是過濾明顯失敗的結果，不代表好不好聽。
- **每個候選都提供**：
  - 試聽播放器
  - 下載 MIDI、下載 WAV
  - 鋼琴卷軸圖（黃色底是最相似的片段）
  - 對每首參考曲的相似度，超過門檻時顯示 ⚠️
- **相似度**：採用 Yin, Reuben, Stepney & Collins (2022) 論文的 cardinality score，用滑動視窗逐段比較；移調或整段平移後仍能認出相同旋律。

## 系統需求

- Windows 10/11（64 位元）。Linux x86_64 也可以使用。
- Linux ARM64 的 NVIDIA 主機也可以使用（已在 ASUS GX10／NVIDIA GB10、Ubuntu 24.04 上實測），用 `bash server.sh` 啟動。這類主機會自動改裝 CUDA 13 版的 PyTorch。
- **Mac**：Apple 晶片（M1 以後）、macOS 14 Sonoma 以上，建議記憶體 16 GB 以上。用 Apple GPU（MPS）運算，速度比 NVIDIA 顯示卡慢；Apple GPU 不支援的少數運算會自動改用 CPU。Intel 處理器的 Mac 不支援。安裝方式見下面的「Mac 的安裝」。
- NVIDIA 顯示卡（Windows／Linux），建議 RTX 40 或 50 系列，顯示卡記憶體 8 GB 以上，並安裝最新版驅動程式。
  - RTX 50 系列需要 CUDA 12.8 以上的 PyTorch，本專案已經設定好。
- 約 **20 GB** 硬碟空間：
  - 主程式環境約 5 GB
  - 轉譜工具環境約 7 GB
  - 各種模型約 3 GB
- 第一次安裝與第一次使用時都需要網路，用來下載套件和模型。

## 安裝與使用（從雙擊 start.bat 開始）

1. **下載專案**：用 Git 下載到**本機硬碟的短路徑**，例如：
   ```
   git clone https://github.com/alianlbj23/music-generator.git C:\melody-gen
   ```
   - 也可以在 GitHub 頁面按「Code → Download ZIP」，但這樣之後就不能用選單自動更新。
   - 不要放在網路磁碟、雲端同步資料夾（OneDrive 等）或 WSL 資料夾。從 WSL 資料夾執行 `start.bat` 時，它會直接停下並說明原因，因為 Windows 和 WSL 會搶同一個 Python 環境而互相弄壞。
2. **雙擊 `start.bat`**：
   - 如果電腦沒有 [uv](https://docs.astral.sh/uv/)，它會用官方安裝程式自動安裝。
   - 接著自動安裝所有 Python 套件。第一次大約需要 5～15 分鐘，要下載約 3 GB。
3. 出現主選單後用方向鍵選擇、Enter 確認：

   ```
   1. 啟動旋律生成器（自動開瀏覽器）
   2. 檢查更新並更新
   3. 檢查環境
   4. 安裝／修復音訊工具
   5. 安裝／修復轉譜工具
   6. 伺服器模式（讓其他裝置用瀏覽器連線）
   0. 離開
   ```

4. **第一次使用請依序做以下三件事**：
   - 選 **3. 檢查環境**，確認有抓到顯示卡。
   - 選 **4. 安裝／修復音訊工具**，再選「一鍵安裝」。這會安裝 FluidSynth 和 GeneralUser GS 音色庫，試聽和下載 WAV 都需要它們。
   - 選 **5. 安裝／修復轉譜工具**，再選「安裝」。這會安裝 YourMT3+，下載約 3 GB，大約需要 10～20 分鐘。
     - 如果你只會上傳 MIDI，可以跳過這一步。
5. 選 **1. 啟動旋律生成器**，瀏覽器會自動打開操作頁面。介面只在本機（127.0.0.1）開放，同網路的其他電腦連不到。要讓其他裝置連進來，請看下面的「伺服器模式」。
   - 第一次生成時會自動下載 AMT 模型（約 1.4 GB）。
   - 第一次上傳音檔時會自動下載人聲分離模型（約 870 MB）。
   - 要結束時，在黑色視窗按 `Ctrl + C`。

### Mac 的安裝

1. **安裝 Homebrew**（音訊工具 FluidSynth 要用它安裝）：依照 https://brew.sh 首頁的說明，在「終端機」貼上那一行指令執行。
2. **下載專案**：打開「終端機」，執行：
   ```
   git clone https://github.com/alianlbj23/music-generator.git ~/melody-gen
   ```
   - 第一次執行 `git` 時，Mac 會跳出視窗要你安裝「Xcode Command Line Tools」，請按「安裝」，裝好後再執行一次上面的指令。
   - 不要放在 iCloud 雲碟（「桌面」與「文件」有開 iCloud 同步時也算）。
3. **在 Finder 打開 `melody-gen` 資料夾，雙擊 `start.command`**：
   - 如果 Mac 說「無法打開，因為無法驗證開發者」：在 `start.command` 上按右鍵 →「打開」→ 再按一次「打開」。只有第一次需要這樣做。
   - 也可以在終端機執行 `bash ~/melody-gen/start.command`。
   - 它會檢查 Xcode Command Line Tools，沒有 [uv](https://docs.astral.sh/uv/) 時會自動安裝，接著安裝所有 Python 套件。
4. 之後的主選單和 Windows 相同，照上面第 3～5 步操作。在 Mac 上：
   - **3. 檢查環境** 應該顯示「顯卡：Apple 晶片的 GPU（MPS）」和「MPS 運算：正常」。
   - **4. 安裝／修復音訊工具** 會用 Homebrew 安裝 FluidSynth（`brew install fluidsynth`）。
   - 要結束時，在終端機視窗按 `Control + C`。

### 使用步驟

1. **① 上傳歌曲**：把檔案拖進上傳區。音檔每首大約要處理 1～3 分鐘，畫面上會顯示進度。
2. **② 選種子片段**：每首歌拖動「種子起點」和「種子長度」滑桿。旋律圖上橘色是音符、黃色底是選定範圍；右邊的「試聽選定範圍」只播放選到的那一段。預設起點已經跳到第一個音；選到沒有音符的地方會出現 ⚠️ 提醒。
   - 建議每段 5～15 秒，最長 30 秒。
3. **③ 生成設定**：設定生成長度、創意程度和候選數量。
   - 創意程度預設 0.90。結果太亂就調低，太呆板就調高。
   - 生成時間大約是「候選數量 × 3」段的時間，因為會多生成再挑選；想要快一點可以把 `config.toml` 的 `oversample` 改成 1。
   - 「進階設定」可以填亂數種子，填同一個數字就能重現同樣的結果。
4. 按 **✨ 生成旋律**。
5. **④ 結果**：試聽每個候選、下載 MIDI 或 WAV，並看相似度表格。出現 ⚠️ 代表這段和某首原曲相當像，建議換一個候選或重新生成。

## 伺服器模式（讓其他裝置用瀏覽器連線）

有顯示卡的電腦當**伺服器（server）**，同一個區域網路或 VPN（例如 Tailscale）裡的其他電腦、手機當 **client**，用瀏覽器登入後使用同一個介面。Client 端不用安裝任何東西。

### 在伺服器這台電腦上

- **Windows**：雙擊 `start.bat`，選 **6. 伺服器模式**。
- **Mac**：雙擊 `start.command`，選 **6. 伺服器模式**。
- **只有終端機的 Linux 主機**：在專案資料夾執行 `bash server.sh`。這個選單也能檢查環境、安裝音訊工具和轉譜工具。Mac 也可以用它。

這些選單的項目相同，第一次請依序做：

1. **設定／變更登入密碼**：至少 10 個字元，所有連線的人共用這一組。
2. **選擇綁定位址**：選單會列出這台電腦的區域網路和 VPN 位址，選 client 連得到的那一個。
3. **啟動伺服器**：畫面會顯示 **Client 網址**（例如 `https://192.168.1.20:7860`）和**憑證指紋**。要結束時按 `Ctrl + C`。

**Windows 防火牆**：第一次啟動時 Windows 會詢問是否允許 Python 連線，請勾選「私人網路」後按允許。（Mac 有開防火牆時也會詢問是否允許 Python 接受連線，請按「允許」。）如果當時按了取消或沒看到視窗，Windows 會留下一條「封鎖」規則，其他裝置就連不進來。修正方式：開啟「Windows 安全性 → 防火牆與網路保護 → 允許應用程式通過防火牆 → 變更設定」，找到 `python.exe`（路徑在 `AppData\Roaming\uv\python\cpython-3.11…`），勾選「私人」。這需要系統管理員權限。

### 在 client 上

1. 用瀏覽器開啟伺服器顯示的 Client 網址。
2. 第一次會看到「連線不是私人連線」之類的憑證警告，因為伺服器用的是自己簽發的憑證。請在瀏覽器檢視憑證，確認 SHA-256 指紋和伺服器畫面顯示的相同，再選擇繼續前往。
3. 在登入頁輸入密碼。帳號可以隨意填，只用來在伺服器的紀錄中辨識是誰登入。

### 安全設計

- **只能綁定區域網路或 VPN 位址**（`192.168.x.x`、`10.x.x.x`、`172.16～31.x.x`、Tailscale 的 `100.64～127.x.x`）。公開 IP 和 `0.0.0.0` 會被拒絕。**請不要用路由器轉埠把它開放到網際網路**，這個模式不是為公開服務設計的。
- **沒有設定密碼就無法啟動**。密碼用 argon2id 雜湊後存在 `data/server.json`，不儲存密碼本身，也不會寫進 log。
- **同一個來源 IP 連續登入失敗 5 次會鎖定 30 秒**，之後每錯一次鎖定時間加倍，最長 15 分鐘。鎖定只針對那個來源，其他裝置不受影響。
- **連線用 HTTPS 加密**，憑證和私鑰自動產生在 `data/tls/`，有效一年，到期前或更換綁定位址時會自動重新產生（指紋會改變）。
- **登入後只能下載生成結果**（`outputs/sessions/`）和 Gradio 暫存資料夾裡的上傳檔，讀不到 log、轉譜快取、密碼設定檔或私鑰。每次生成的資料夾名稱和上傳檔的路徑都帶有無法猜測的隨機字串。
- **單一上傳檔案上限 200 MB**。
- 登入成功與失敗都會記錄在 `outputs/logs/app.log`。

要注意的限制：

- 所有登入的人共用同一組密碼和同一張顯示卡，一次只處理一個工作，其他人會排隊。
- 登入的人彼此是互相信任的：檔案沒有依使用者隔離，只靠路徑裡的隨機字串區分。拿到別人完整檔案路徑的登入者可以下載那個檔案。
- 變更密碼後要重新啟動伺服器才會生效。登入狀態不會自動過期，會維持到伺服器重新啟動為止；想讓所有人登出就重新啟動伺服器。
- `data/` 資料夾裡有密碼雜湊和 HTTPS 私鑰，請不要分享或上傳。建立時會把權限設成只有你的帳號可以存取（Windows 用 ACL，Linux 和 macOS 用 chmod）。忘記密碼時重新設定即可。
- 登入鎖定依來源 IP 區分；同一個區域網路裡能更換自己 IP 的人可以重新取得嘗試次數，所以密碼請設得夠長。

### 檔案放在哪裡

| 資料夾 | 內容 |
|---|---|
| `outputs/sessions/` | 每次生成的 MIDI、WAV、鋼琴卷軸圖 |
| `outputs/cache/` | 音檔的人聲分離和轉譜快取。可以刪除，刪了只是下次要重新處理 |
| `outputs/logs/app.log` | 錯誤記錄，回報問題時請附上這個檔案 |
| `models/` | 模型權重（自動下載） |
| `soundfonts/`、`tools/` | 音色庫、FluidSynth、ffmpeg |
| `external/yourmt3/` | 轉譜工具與它自己的環境 |
| `data/` | 伺服器模式的密碼雜湊（`server.json`）與 HTTPS 憑證（`tls/`） |

這些資料夾都不會進 git。

## 設定（config.toml）

`config.toml` 放的是預設值。**想改設定時，請另外建立 `config.local.toml`**，裡面只寫要改的欄位，例如：

```toml
[similarity]
warn_threshold = 0.6
```

`config.local.toml` 不會進 git，用選單更新時也不會被覆蓋或擋住更新。可以設定的欄位：

- `[similarity] warn_threshold`：相似度超過多少顯示 ⚠️，預設 0.5。
  - 論文沒有提出固定的抄襲門檻，只用人類作品之間的相似度當基準線：平均約 0.30，信賴區間上緣約 0.33。
  - 論文中被點名「抄太多」的生成片段，相似度約 0.51～0.57。
  - 因此預設取 0.5。詳細推導寫在 config.toml 的註解。
- `[similarity]` 的其他欄位：視窗長度、步進、時間容許誤差。
- `[generation]`：介面上的預設值和旋律音域。
- `[server]`：伺服器模式的連線埠（`port`，預設 7860）、是否使用 HTTPS（`https`，預設開啟）、上傳大小上限（`max_upload_mb`，預設 200）。
  - 只經由 Tailscale 這類已加密的 VPN 連線時，可以把 `https` 設成 `false`，瀏覽器就不會跳出憑證警告。區域網路連線請保持開啟，否則同網路的人可以側錄到密碼。
- `[update] github_repo`：GitHub repo 網址，選單用它檢查有沒有新版。
  - 留空就不檢查。
  - 檢查時只查詢最新版本號，不會送出任何使用者資料。

## 授權整理

本專案會用到下列模型、資料與工具。除了 Python 套件和 `scripts/yourmt3_runner.py` 以外，其他都**不隨程式散布**，而是在使用者電腦上另外下載。

| 項目 | 用途 | 授權 | 來源 |
|---|---|---|---|
| Anticipatory Music Transformer（程式碼） | 生成 | Apache-2.0 | https://github.com/jthickstun/anticipation （固定 commit `af37397`） |
| `stanford-crfm/music-medium-800k`（權重） | 生成 | Apache-2.0（HF 模型卡標示） | https://huggingface.co/stanford-crfm/music-medium-800k （固定 revision `93b6eb7`） |
| Lakh MIDI Dataset | AMT 的訓練資料 | CC BY 4.0（資料集本身）。資料集裡各首歌曲的著作權屬於原權利人 | https://colinraffel.com/projects/lmd/ |
| Mel-Band RoFormer 人聲模型（Kimberley Jensen，`vocals_mel_band_roformer.ckpt`） | 人聲分離 | MIT（HF 模型卡 KimberleyJSN/melbandroformer 標示）。原 GitHub repo 沒有附 LICENSE 檔 | 由 audio-separator 從其 GitHub release 鏡像下載。原始出處：https://huggingface.co/KimberleyJSN/melbandroformer |
| audio-separator | 執行 RoFormer | MIT | https://github.com/nomadkaraoke/python-audio-separator |
| YourMT3 / YourMT3+（程式碼） | 轉譜 | **GPL-3.0**（GitHub repo）。HF Space 與模型卡標示 Apache-2.0，本專案一律以較嚴格的 GPL-3.0 處理 | 程式碼：HF Space `mimbres/YourMT3`（revision `5e66c1e`）。GitHub：https://github.com/mimbres/YourMT3 |
| YourMT3+ 權重「YPTF.MoE+Multi (noPS)」 | 轉譜 | 模型卡標示 Apache-2.0 | HF `mimbres/YourMT3`（revision `e45ebd7`） |
| `scripts/yourmt3_runner.py` | 呼叫 YourMT3 的小程式 | **GPL-3.0-or-later**（因為它 import YourMT3） | 本專案 |
| GeneralUser GS v2.0.3 | SoundFont 音色庫 | GeneralUser GS License v2.0：可自由用於個人或商業音樂製作，也可放入軟體專案 | https://github.com/mrbumpy409/GeneralUser-GS |
| FluidSynth 2.6.3 | MIDI 轉 WAV | LGPL-2.1（以獨立執行檔呼叫） | https://github.com/FluidSynth/fluidsynth |
| ffmpeg（imageio-ffmpeg 內附） | audio-separator 需要 | imageio-ffmpeg 本身是 BSD-2-Clause；內附的 ffmpeg 執行檔是 GPL／LGPL（以獨立執行檔呼叫） | https://github.com/imageio/imageio-ffmpeg |
| Gradio | 介面 | Apache-2.0 | https://github.com/gradio-app/gradio |
| argon2-cffi | 伺服器模式的密碼雜湊 | MIT | https://github.com/hynek/argon2-cffi |
| cryptography | 伺服器模式的自簽 HTTPS 憑證 | Apache-2.0 或 BSD-3-Clause | https://github.com/pyca/cryptography |

**GPL 隔離方式**：YourMT3 安裝在 `external/yourmt3/`，有自己獨立的 uv 環境。主程式只用 subprocess 執行 `yourmt3_runner.py`，從不 import YourMT3 的程式碼。

## 已知限制

- **相似度和論文的差異**：論文用「拍」當時間單位、用 morphetic pitch 當音高，本專案改用「秒」和 MIDI 音高，原因是轉譜結果沒有可靠的拍點與記譜拼法。因此：
  - 同一段旋律如果用**不同速度**演奏，可能認不出來。
  - 大調改成小調這類改寫，會被當成不同的旋律。
- **相似度的比較對象**：只比較你上傳的歌，不會跟世界上其他歌曲比對。
- **轉譜品質**：
  - 取決於歌曲的人聲是否清楚。
  - 純樂器的歌，或人聲被伴奏蓋住的歌，可能轉出很少的音符。
  - 用簡單合成音（例如純正弦波）做的音檔，YourMT3+ 可能整段漏抓。
- **生成長度上限**：AMT 的時間軸上限是 100 秒，所以所有種子長度加上生成長度不能超過 95 秒。
  - 模型的上下文約 340 個音，排在越後面的種子影響越大。
- **生成可能和種子非常像**：尤其是簡單、重複性高的旋律。這正是相似度欄位的用途，看到 ⚠️ 請換一個候選。
- 一次最多處理 8 首歌、5 個候選。
- 單旋律整理採「同時間只留最高音」，遇到和聲或第二聲部時，可能會選到非主旋律的音。
- 實測過完整流程的平台：原生 Windows（RTX 5070）、Linux ARM64（ASUS GX10／GB10）。
- **macOS 尚未在實機上測試**：相依套件的版本組合、Apple GPU 的選擇邏輯和啟動檔的各個分支都有自動測試，但沒有在真的 Mac 上跑過完整流程。遇到問題請附上 `outputs/logs/app.log` 回報。
  - 轉譜工具在 Apple GPU 上失敗時，會自動改用 CPU 重跑一次（比較慢，但能完成）。
- 路徑很長時，Windows 可能遇到 260 字元路徑上限。建議把專案放在短路徑，例如 `C:\melody-gen`。

## 開發者

```bash
uv sync                                    # 安裝相依
uv run pytest                              # 全部測試（含需要 GPU/模型的測試）
uv run pytest -m "not slow and not gpu"    # 跟 CI 一樣，跳過需要模型的測試
uv run ruff check . && uv run ruff format --check .
uv run pre-commit install                  # 安裝 git hooks（pre-commit + commit-msg）
```

- **commit 訊息**：使用 Conventional Commits（`feat:`、`fix:`、`chore:`、`docs:`…）。格式不對時，hook 會用繁體中文提示正確寫法。
- **release-please 與 uv.lock**：發版時 release-please 只會改 `pyproject.toml` 的版本號，`uv.lock` 裡本專案的版本不會跟著改。選單與 CI 都用 `--frozen`，不受影響；但開發者在本機直接執行 `uv run` 或 `uv sync`（沒加 `--frozen`）時，uv 會把 `uv.lock` 改掉，記得一起 commit。
- **pre-commit 會擋下**：音檔、MIDI、權重、音色庫、`.env`，以及 gitleaks 偵測到的金鑰。

## 設定自動發版（release-please）

`.github/workflows/release.yml` 會在每次推到 `main` 時，根據 commit 訊息自動開一個「發版 PR」。合併這個 PR 之後，會自動建立 GitHub Release 和 tag，主選單也就能偵測到新版本。

**只有自己用的話可以不設定**：沒有 `RELEASE_PLEASE_TOKEN` 時，這個 workflow 會自動跳過（顯示綠色，並留下一則「跳過自動發版」的提示），不影響任何功能，只是不會有發版 PR 和 GitHub Release，主選單的「檢查更新」也就查不到新版本。

這裡必須用 **Personal Access Token（PAT）**，不能用預設的 `GITHUB_TOKEN`。原因是用 `GITHUB_TOKEN` 開出來的 PR **不會觸發 CI**，發版 PR 會一直等不到檢查結果。

### 步驟

1. **建立 GitHub repo**（已經有 repo 可跳過）
   1. 登入 GitHub，按右上角「＋」→「New repository」，建立 repo（例如 `melody-gen`）。
   2. 在本機專案資料夾執行下面兩行（把網址換成你的）：
      ```bash
      git remote set-url origin https://github.com/你的帳號/melody-gen.git
      git push -u origin main
      ```

2. **建立 PAT（fine-grained token）**
   1. 打開 GitHub →右上角頭像 →「Settings」。
   2. 左側最下面「Developer settings」→「Personal access tokens」→「Fine-grained tokens」→「Generate new token」。
   3. Token name 填 `release-please`。Expiration 依需求選擇，到期後要重新建立。
   4. 「Repository access」選「Only select repositories」，然後選你的 melody-gen repo。
   5. 「Permissions → Repository permissions」設定三項：
      - **Contents**：Read and write
      - **Pull requests**：Read and write
      - **Issues**：Read and write（release-please 會建立標籤）
   6. 按「Generate token」，**馬上複製** token。它只會顯示這一次。

3. **把 PAT 放進 repo secrets**
   1. 打開你的 repo →「Settings」→ 左側「Secrets and variables」→「Actions」。
   2. 按「New repository secret」。
   3. Name 必須填 **`RELEASE_PLEASE_TOKEN`**，Secret 貼上剛剛複製的 token，按「Add secret」。

4. **允許 Actions 建立 PR**
   1. 打開 repo「Settings」→「Actions」→「General」。
   2. 拉到最下面「Workflow permissions」，勾選「Allow GitHub Actions to create and approve pull requests」，按「Save」。

5. **讓選單能檢查更新**：把 `config.toml` 的 `[update] github_repo` 填成你的 repo 網址，例如 `"https://github.com/你的帳號/melody-gen"`，然後 commit 並 push。

6. **之後怎麼發版**
   1. 照常用 `feat:` / `fix:` 寫 commit 並推到 `main`。
   2. 幾分鐘後 repo 會出現一個名為「chore(main): release x.y.z」的 PR。
   3. 等 CI 通過後合併這個 PR，就完成發版。

> gitleaks 檢查：個人帳號的 repo 不需要額外設定。如果 repo 屬於組織（organization），需要到 https://gitleaks.io 申請免費授權碼，並在 repo secrets 加入 `GITLEAKS_LICENSE`。
