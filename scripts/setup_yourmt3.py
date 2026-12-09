"""安裝／檢查 YourMT3+ 轉譜工具（音檔 → MIDI）的互動選單。

用法：uv run python scripts/setup_yourmt3.py（start.bat 選單「安裝／修復轉譜工具」也是呼叫這支）

授權隔離：YourMT3 是 GPL-3.0。程式碼與獨立的 uv 環境放在 external/yourmt3/，
權重放在 models/yourmt3/（兩者都不進 git）。這支檔案「不 import」任何 YourMT3 程式碼，
只用 subprocess 呼叫 external/yourmt3/.venv 的 Python 執行 yourmt3_runner.py。

主程式可重複使用的函式（import 本檔沒有副作用）：
    yourmt3_home() / yourmt3_python() / runner_path() / checkpoint_file()
    is_installed() / check_status() / install(progress_cb=None)
    transcribe(input_audio, output_mid, device="cuda", progress_cb=None)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from melody_gen.config import EXTERNAL_DIR, MODELS_DIR, OUTPUTS_DIR
from melody_gen.downloads import download

log = logging.getLogger("setup_yourmt3")

ProgressCb = Callable[[float, str], None]

# ---------------------------------------------------------------------------
# 固定版本（全部釘死，重裝結果一致）
# ---------------------------------------------------------------------------
# 程式碼：HF Space mimbres/YourMT3（含可用的推論程式 model_helper.py 與 amt/src）
SPACE_REPO = "mimbres/YourMT3"
SPACE_REVISION = "5e66c1ea173a8186e0d20432b841d3180cc015b5"  # 2025-01-31 "Update app.py"
CODE_PATHS = ["model_helper.py", "amt/src/model", "amt/src/utils", "amt/src/config"]

# 授權檔：GitHub mimbres/YourMT3（GPL-3.0）
LICENSE_URL = (
    "https://raw.githubusercontent.com/mimbres/YourMT3/"
    "8a4fbcabdf660f9f06bcb6f12bbf00d9b3139b98/LICENSE"
)
LICENSE_SHA256 = "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"

# 權重：HF model repo mimbres/YourMT3（作者預設的 "YPTF.MoE+Multi (noPS)"）
MODEL_REPO = "mimbres/YourMT3"
MODEL_REVISION = "e45ebd70398682d54b7bb1901a5216e18f3b1824"
CHECKPOINT_NAME = "YPTF.MoE+Multi (noPS)"
CHECKPOINT_REPO_PATH = (
    "logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops/"
    "checkpoints/last.ckpt"
)
CHECKPOINT_SHA256 = "ae38e415c79efd5592dcb9b658cdb99ddb11d4c4e1eaa364cab04a052473fc25"
CHECKPOINT_SIZE = 561_544_628

PYTHON_VERSION = "3.11"
INSTALL_FORMAT = 1  # 安裝格式版本；改了 pin 就加 1，is_installed() 會要求重裝

# YourMT3 自己的環境。上游 requirements 用 cu113 的 torch（不支援 RTX 50 / sm_120），
# 這裡換成 cu128 的 torch 2.8.0（ARM64 用 2.11.0）；其他套件盡量維持上游版本。
# nvidia-* 與 triton 的版本跟著 torch 走，所以這些 pin 只套用在非 ARM64；
# ARM64 上由 torch 2.11.0 自己的相依條件決定（torch 對它們是指定確切版本）。
PYPROJECT_TOML = """\
# 由 scripts/setup_yourmt3.py 自動產生，請勿手動修改。
# YourMT3 (GPL-3.0) 的獨立執行環境；melody-gen 主程式只透過 subprocess 呼叫。
[project]
name = "yourmt3-runtime"
version = "0.0.0"
requires-python = "==3.11.*"
dependencies = [
  "torch==2.8.0; platform_machine != 'aarch64'",
  "torchaudio==2.8.0; platform_machine != 'aarch64'",
  # Linux ARM64（例如 NVIDIA GB10）：用 CUDA 13 的 2.11.0（見下面 [tool.uv.sources] 的說明）
  "torch==2.11.0; platform_machine == 'aarch64'",
  "torchaudio==2.11.0; platform_machine == 'aarch64'",
  "numpy==1.26.4",
  "transformers==4.45.1",
  "pytorch-lightning==2.5.5",
  "einops==0.8.1",
  "mido==1.3.3",
  "deprecated==1.2.18",
  "wandb==0.22.2",
  "mir-eval==0.8.2",
  "scikit-learn==1.7.2",
  "soundfile==0.13.1",
]

[tool.uv]
package = false
# 全部間接相依也釘死（2026-12 在 Linux 與 Windows 解析通過的版本）
constraint-dependencies = [
  # ---- Linux ARM64：跟著 torch 2.11.0+cu130 的版本（2026-12 解析結果）
  "cuda-bindings==13.5.1; platform_machine == 'aarch64'",
  "cuda-pathfinder==1.9.1; platform_machine == 'aarch64'",
  "cuda-toolkit==13.0.2; platform_machine == 'aarch64'",
  "nvidia-cublas==13.1.0.3; platform_machine == 'aarch64'",
  "nvidia-cuda-cupti==13.0.85; platform_machine == 'aarch64'",
  "nvidia-cuda-nvrtc==13.0.88; platform_machine == 'aarch64'",
  "nvidia-cuda-runtime==13.0.96; platform_machine == 'aarch64'",
  "nvidia-cudnn-cu13==9.19.0.56; platform_machine == 'aarch64'",
  "nvidia-cufft==12.0.0.61; platform_machine == 'aarch64'",
  "nvidia-cufile==1.15.1.6; platform_machine == 'aarch64'",
  "nvidia-curand==10.4.0.35; platform_machine == 'aarch64'",
  "nvidia-cusolver==12.0.4.66; platform_machine == 'aarch64'",
  "nvidia-cusparse==12.6.3.3; platform_machine == 'aarch64'",
  "nvidia-cusparselt-cu13==0.8.0; platform_machine == 'aarch64'",
  "nvidia-nccl-cu13==2.28.9; platform_machine == 'aarch64'",
  "nvidia-nvjitlink==13.0.88; platform_machine == 'aarch64'",
  "nvidia-nvshmem-cu13==3.4.5; platform_machine == 'aarch64'",
  "nvidia-nvtx==13.0.85; platform_machine == 'aarch64'",
  "setuptools==81.0.0; platform_machine == 'aarch64'",
  "triton==3.6.0; platform_machine == 'aarch64'",
  # ---- 所有平台共用；nvidia-*-cu12、setuptools、triton 那幾行只套用在非 ARM64
  "aiohappyeyeballs==2.7.1",
  "aiohttp==3.14.5",
  "aiosignal==1.4.0",
  "annotated-types==0.8.0",
  "attrs==26.1.0",
  "certifi==2026.11.20",
  "cffi==2.1.1",
  "charset-normalizer==3.5.3",
  "click==8.5.1",
  "cloudpickle==3.1.3",
  "colorama==0.4.6",
  "decorator==5.3.2",
  "deprecated==1.2.18",
  "einops==0.8.1",
  "filelock==4.3.3",
  "frozenlist==1.8.0",
  "fsspec==2026.9.0",
  "gitdb==4.0.12",
  "gitpython==3.2.1",
  "hf-xet==1.8.0",
  "huggingface-hub==0.36.2",
  "idna==3.21",
  "jinja2==3.1.6",
  "joblib==1.6.0",
  "lightning-utilities==0.15.3",
  "markupsafe==3.0.4",
  "mido==1.3.3",
  "mir-eval==0.8.2",
  "mpmath==1.3.0",
  "multidict==7.2.1",
  "networkx==3.6.1",
  "numpy==1.26.4",
  "nvidia-cublas-cu12==12.8.4.1; platform_machine != 'aarch64'\",
  "nvidia-cuda-cupti-cu12==12.8.90; platform_machine != 'aarch64'\",
  "nvidia-cuda-nvrtc-cu12==12.8.93; platform_machine != 'aarch64'\",
  "nvidia-cuda-runtime-cu12==12.8.90; platform_machine != 'aarch64'\",
  "nvidia-cudnn-cu12==9.10.2.21; platform_machine != 'aarch64'\",
  "nvidia-cufft-cu12==11.3.3.83; platform_machine != 'aarch64'\",
  "nvidia-cufile-cu12==1.13.1.3; platform_machine != 'aarch64'\",
  "nvidia-curand-cu12==10.3.9.90; platform_machine != 'aarch64'\",
  "nvidia-cusolver-cu12==11.7.3.90; platform_machine != 'aarch64'\",
  "nvidia-cusparse-cu12==12.5.8.93; platform_machine != 'aarch64'\",
  "nvidia-cusparselt-cu12==0.7.1; platform_machine != 'aarch64'\",
  "nvidia-nccl-cu12==2.27.3; platform_machine != 'aarch64'\",
  "nvidia-nvjitlink-cu12==12.8.93; platform_machine != 'aarch64'\",
  "nvidia-nvtx-cu12==12.8.90; platform_machine != 'aarch64'\",
  "packaging==26.4",
  "platformdirs==4.14.9",
  "propcache==0.5.4",
  "protobuf==6.33.6",
  "pycparser==3.12",
  "pydantic==2.14.4",
  "pydantic-core==2.50.5",
  "pytorch-lightning==2.5.5",
  "pyyaml==6.0.4",
  "regex==2026.12.6",
  "requests==2.34.2",
  "safetensors==0.8.0",
  "scikit-learn==1.7.2",
  "scipy==1.17.1",
  "sentry-sdk==3.0.2",
  "setuptools==84.2.1; platform_machine != 'aarch64'\",
  "smmap==5.0.3",
  "soundfile==0.13.1",
  "sympy==1.14.0",
  "threadpoolctl==3.8.0",
  "tokenizers==0.20.3",
  "torchmetrics==1.9.0",
  "tqdm==4.70.1",
  "transformers==4.45.1",
  "triton==3.4.0; platform_machine != 'aarch64'\",
  "typing-extensions==4.16.0",
  "typing-inspection==0.4.5",
  "urllib3==2.8.0",
  "wandb==0.22.2",
  "wrapt==1.17.3",
  "yarl==1.25.1",
]
environments = [
  "sys_platform == 'win32' and platform_machine == 'AMD64'",
  "sys_platform == 'linux' and platform_machine == 'x86_64'",
  "sys_platform == 'linux' and platform_machine == 'aarch64'",
  "sys_platform == 'darwin' and platform_machine == 'arm64'",
]

[tool.uv.sources]
# ARM64（NVIDIA GB10）用 CUDA 13 的版本：CUDA 12.8 的 NVRTC 不認得這顆晶片，算頻譜會失敗
# macOS（Apple 晶片）不符合任何一條，從 PyPI 安裝一般版本（用 Apple GPU／MPS）
torch = [
  { index = "pytorch-cu128", marker = "sys_platform != 'darwin' and platform_machine != 'aarch64'" },
  { index = "pytorch-cu130", marker = "platform_machine == 'aarch64'" },
]
torchaudio = [
  { index = "pytorch-cu128", marker = "sys_platform != 'darwin' and platform_machine != 'aarch64'" },
  { index = "pytorch-cu130", marker = "platform_machine == 'aarch64'" },
]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
"""

# 逾時設定（秒）
HTTP_TIMEOUT = 60
HTTP_ATTEMPTS = 3  # 連線類的錯誤最多試幾次
HTTP_RETRY_WAIT = 2.0  # 每次重試前等幾秒（乘上第幾次）
UV_SYNC_TIMEOUT = 60 * 60  # torch + CUDA 函式庫約 3 GB
PROBE_TIMEOUT = 180
TRANSCRIBE_TIMEOUT = 30 * 60

SCRIPTS_DIR = Path(__file__).resolve().parent
RUNNER_SOURCE = SCRIPTS_DIR / "yourmt3_runner.py"
MARKER_NAME = "INSTALL_INFO.json"

# runner 的結束碼（見 yourmt3_runner.py）
_RUNNER_EXIT_MESSAGES = {
    2: "輸入的音檔或參數有問題",
    3: "YourMT3 環境或權重有問題（可以先選「安裝／重新安裝」）",
    4: "轉譜過程失敗",
}


class SetupError(RuntimeError):
    """給使用者看的錯誤（訊息為繁體中文），詳細內容寫在 log。"""


# ---------------------------------------------------------------------------
# 路徑
# ---------------------------------------------------------------------------
def yourmt3_home() -> Path:
    return EXTERNAL_DIR / "yourmt3"


def weights_dir() -> Path:
    return MODELS_DIR / "yourmt3"


def logs_dir() -> Path:
    return yourmt3_home() / "logs"


def yourmt3_python() -> Path:
    """YourMT3 獨立環境的 python 執行檔路徑（不保證存在）。"""
    venv = yourmt3_home() / ".venv"
    if sys.platform == "win32":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def runner_path() -> Path:
    return yourmt3_home() / "yourmt3_runner.py"


def checkpoint_file() -> Path:
    return weights_dir() / Path(CHECKPOINT_REPO_PATH)


def find_uv() -> Path:
    uv = shutil.which("uv")
    if not uv:
        raise SetupError("找不到 uv。請先安裝 uv（https://docs.astral.sh/uv/）並重新開啟終端機。")
    return Path(uv)


def _child_env() -> dict[str, str]:
    """子程序環境：移除主程式 venv 的變數，避免 uv 裝到錯的環境。"""
    env = dict(os.environ)
    for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["WANDB_MODE"] = "disabled"
    if sys.platform == "darwin":
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Apple GPU 不支援的運算改用 CPU
    return env


# ---------------------------------------------------------------------------
# 狀態
# ---------------------------------------------------------------------------
def _read_marker() -> dict | None:
    path = yourmt3_home() / MARKER_NAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("無法讀取 %s：%s", path, exc)
        return None
    return data if isinstance(data, dict) else None


def is_installed() -> bool:
    """快速檢查（不啟動子程序）：環境、程式碼、runner、權重都在，且版本符合。"""
    marker = _read_marker()
    if not marker or marker.get("install_format") != INSTALL_FORMAT:
        return False
    if marker.get("space_revision") != SPACE_REVISION:
        return False
    ckpt = checkpoint_file()
    return (
        yourmt3_python().is_file()
        and runner_path().is_file()
        and (yourmt3_home() / "model_helper.py").is_file()
        and ckpt.is_file()
        and ckpt.stat().st_size == CHECKPOINT_SIZE
    )


@dataclass
class Status:
    env_ok: bool = False
    code_ok: bool = False
    weights_ok: bool = False
    gpu_ok: bool = False
    device: str = "cpu"  # 轉譜要用的裝置：cuda、mps 或 cpu
    details: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.env_ok and self.code_ok and self.weights_ok


_PROBE_CODE = r"""
import json, sys
info = {"python": sys.version.split()[0]}
try:
    import torch
    info["torch"] = torch.__version__
    info["cuda_build"] = torch.version.cuda
    info["cuda"] = torch.cuda.is_available()
    if info["cuda"]:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cap"] = "%d.%d" % torch.cuda.get_device_capability(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        x = torch.ones(8, device="cuda")
        info["cuda_op"] = float((x * 2).sum()) == 16.0
    mps = getattr(torch.backends, "mps", None)
    info["mps"] = bool(mps and mps.is_available())
    if info["mps"] and not info["cuda"]:
        x = torch.ones(8, device="mps")
        info["mps_op"] = float((x * 2).sum().cpu()) == 16.0
    import transformers, pytorch_lightning, soundfile
    info["transformers"] = transformers.__version__
except Exception as exc:
    info["error"] = "%s: %s" % (type(exc).__name__, exc)
print("PROBE " + json.dumps(info))
"""


def _probe_env() -> dict:
    py = yourmt3_python()
    proc = subprocess.run(
        [str(py), "-I", "-X", "utf8", "-c", _PROBE_CODE],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=PROBE_TIMEOUT, env=_child_env(), cwd=tempfile.gettempdir(),
    )  # fmt: skip
    for line in proc.stdout.splitlines():
        if line.startswith("PROBE "):
            data = json.loads(line[6:])
            if isinstance(data, dict):
                return data
    log.error(
        "環境檢查輸出異常 rc=%s\nstdout=%s\nstderr=%s", proc.returncode, proc.stdout, proc.stderr
    )
    raise SetupError("YourMT3 環境無法啟動 Python（環境可能損壞，請重新安裝）")


def check_status(verify_hash: bool = False) -> Status:
    """完整檢查（會啟動 YourMT3 環境的 Python 確認 GPU）。"""
    st = Status()
    home = yourmt3_home()
    marker = _read_marker()
    st.details.append(f"安裝位置：{home}")
    st.details.append(f"權重位置：{weights_dir()}")

    code_files = [
        home / "model_helper.py",
        home / "amt" / "src" / "model" / "ymt3.py",
        runner_path(),
    ]
    st.code_ok = all(p.is_file() for p in code_files)
    if not st.code_ok:
        st.problems.append("YourMT3 程式碼或 runner 不完整")
    elif not marker or marker.get("space_revision") != SPACE_REVISION:
        st.code_ok = False
        st.problems.append("YourMT3 程式碼版本不符或安裝未完成，請重新安裝")
    else:
        st.details.append(f"程式碼版本：HF Space {SPACE_REPO}@{SPACE_REVISION[:10]}")

    ckpt = checkpoint_file()
    if not ckpt.is_file():
        st.problems.append(f"找不到權重檔（{CHECKPOINT_NAME}）")
    elif ckpt.stat().st_size != CHECKPOINT_SIZE:
        st.problems.append("權重檔大小不對（可能下載不完整），請重新安裝")
    elif verify_hash and _sha256(ckpt) != CHECKPOINT_SHA256:
        st.problems.append("權重檔 SHA-256 驗證失敗，請重新安裝")
    else:
        st.weights_ok = True
        st.details.append(f"權重：{CHECKPOINT_NAME}（{ckpt.stat().st_size / 1e6:.0f} MB）")

    if not yourmt3_python().is_file():
        st.problems.append("YourMT3 的獨立 Python 環境不存在")
        return st
    return _check_env_status(st)


def _check_env_status(st: Status) -> Status:
    """啟動 YourMT3 環境的 Python，檢查套件與 GPU（NVIDIA CUDA 或 Apple MPS），結果寫進 st。"""
    try:
        info = _probe_env()
    except subprocess.TimeoutExpired:
        st.problems.append("YourMT3 環境啟動逾時")
        return st
    except (OSError, SetupError) as exc:
        log.exception("環境檢查失敗")
        st.problems.append(str(exc))
        return st
    if "error" in info:
        log.error("環境檢查錯誤：%s", info["error"])
        st.problems.append(f"YourMT3 環境缺少套件或損壞（{info['error']}）")
        return st
    st.env_ok = True
    st.details.append(
        f"環境：Python {info.get('python')}、PyTorch {info.get('torch')}（CUDA {info.get('cuda_build') or '無'}）"
    )
    if info.get("cuda") and info.get("cuda_op"):
        st.gpu_ok = True
        st.device = "cuda"
        st.details.append(
            f"顯卡：{info.get('gpu')}（compute capability {info.get('cap')}，{info.get('vram_gb')} GB）"
        )
    elif info.get("cuda"):
        st.problems.append("抓得到顯卡但無法運算（PyTorch 可能不支援這張顯卡）")
    elif info.get("mps") and info.get("mps_op"):
        st.gpu_ok = True
        st.device = "mps"
        st.details.append("顯卡：Apple 晶片的 GPU（MPS）")
    elif sys.platform == "darwin":
        st.problems.append("YourMT3 環境抓不到 Apple GPU（MPS），會用 CPU，速度很慢")
    else:
        st.problems.append("YourMT3 環境抓不到 CUDA 顯卡（仍可用 CPU，但會很慢）")
    return st


# ---------------------------------------------------------------------------
# 安裝
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get(url: str, timeout: float = HTTP_TIMEOUT) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("只允許 https 下載")
    req = urllib.request.Request(url, headers={"User-Agent": "melody-gen-setup"})
    for attempt in range(1, HTTP_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError:
            raise  # 伺服器有回應（404、403…），重試也一樣
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            # 連線類的錯誤常是暫時的（例如某一次 IPv4 連不上又退到沒有路由的 IPv6）
            if attempt == HTTP_ATTEMPTS:
                raise
            log.warning("下載失敗（第 %d 次），稍後重試：%s", attempt, exc)
            time.sleep(HTTP_RETRY_WAIT * attempt)
    raise AssertionError("unreachable")


def _space_tree(path: str) -> list[dict]:
    url = (
        f"https://huggingface.co/api/spaces/{SPACE_REPO}/tree/{SPACE_REVISION}/"
        f"{urllib.parse.quote(path)}?recursive=true"
    )
    data = json.loads(_http_get(url))
    if not isinstance(data, list):
        raise SetupError("Hugging Face 回傳的檔案清單格式不正確")
    return data


def _list_code_files() -> list[tuple[str, str, int]]:
    """回傳 [(路徑, git blob sha1, 大小)]。"""
    root = {e.get("path"): e for e in _space_tree("") if isinstance(e, dict)}
    files: list[tuple[str, str, int]] = []
    for p in CODE_PATHS:
        if p.endswith(".py"):
            entries = [root.get(p)]
        else:
            entries = _space_tree(p)
        for e in entries:
            if not isinstance(e, dict) or e.get("type") != "file":
                continue
            path, oid, size = e.get("path"), e.get("oid"), e.get("size")
            if not (isinstance(path, str) and isinstance(oid, str) and isinstance(size, int)):
                raise SetupError("Hugging Face 回傳的檔案清單格式不正確")
            if ".." in Path(path).parts or Path(path).is_absolute() or path.endswith(".DS_Store"):
                continue
            files.append((path, oid, size))
    if not any(f[0] == "amt/src/model/ymt3.py" for f in files):
        raise SetupError("下載的 YourMT3 程式碼清單不完整")
    return files


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _download_code(dest: Path, report: Callable[[str], None]) -> int:
    files = _list_code_files()
    for i, (path, oid, size) in enumerate(files, 1):
        url = (
            f"https://huggingface.co/spaces/{SPACE_REPO}/resolve/{SPACE_REVISION}/"
            f"{urllib.parse.quote(path)}"
        )
        data = _http_get(url)
        if len(data) != size or _git_blob_sha1(data) != oid:
            raise SetupError(f"程式碼檔案驗證失敗：{path}")
        target = dest / Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if i % 20 == 0 or i == len(files):
            report(f"  程式碼 {i}/{len(files)} 個檔案")
    return len(files)


def _run_logged(
    cmd: list[str], cwd: Path, timeout: float, log_file: Path, report: Callable[[str], None]
) -> None:
    """執行子程序，輸出寫到 log 檔；每 30 秒回報一次仍在進行中。"""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log_file.open("w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(
            cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, env=_child_env()
        )  # fmt: skip
        next_report = 30.0
        while True:
            try:
                rc = proc.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - start
                if elapsed > timeout:
                    proc.kill()
                    proc.wait(timeout=30)
                    raise SetupError(
                        f"執行逾時（超過 {timeout // 60:.0f} 分鐘），請確認網路後再試；細節見 {log_file}"
                    ) from None
                if elapsed >= next_report:
                    report(f"  仍在進行中…（已 {elapsed / 60:.1f} 分鐘）")
                    next_report += 30
    if rc != 0:
        tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        log.error("指令失敗 rc=%s：%s\n%s", rc, cmd, "\n".join(tail))
        raise SetupError(f"建立 YourMT3 環境失敗（結束碼 {rc}），細節見 {log_file}")


def install(progress_cb: ProgressCb | None = None) -> None:
    """下載程式碼、建立獨立 uv 環境、下載權重。失敗丟 SetupError（繁中訊息）。"""

    def report(msg: str, frac: float | None = None) -> None:
        log.info(msg)
        if progress_cb:
            progress_cb(frac if frac is not None else -1.0, msg)
        else:
            print(msg, flush=True)

    uv = find_uv()
    home = yourmt3_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / MARKER_NAME).unlink(missing_ok=True)  # 安裝完成才寫回
    if not RUNNER_SOURCE.is_file():
        raise SetupError(f"找不到 {RUNNER_SOURCE}")

    # 1) 程式碼：先下載到暫存資料夾、全部驗證通過才替換
    report(f"▶ 下載 YourMT3 程式碼（{SPACE_REPO}@{SPACE_REVISION[:10]}）…", 0.0)
    staging = Path(tempfile.mkdtemp(prefix="code_", dir=home))
    try:
        n = _download_code(staging, report)
        for name in ("amt", "model_helper.py"):
            old = home / name
            if old.is_dir():
                shutil.rmtree(old)
            elif old.exists():
                old.unlink()
            shutil.move(str(staging / name), str(old))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    download(LICENSE_URL, home / "LICENSE", LICENSE_SHA256, timeout=HTTP_TIMEOUT)
    shutil.copyfile(RUNNER_SOURCE, runner_path())
    report(f"  程式碼完成（{n} 個檔案，授權 GPL-3.0，見 {home / 'LICENSE'}）", 0.1)

    # 2) 獨立 uv 環境
    report("▶ 建立 YourMT3 獨立環境（第一次約需下載 3 GB，請耐心等候）…", 0.1)
    (home / "pyproject.toml").write_text(PYPROJECT_TOML, encoding="utf-8")
    _run_logged(
        [str(uv), "sync", "--python", PYTHON_VERSION],
        cwd=home, timeout=UV_SYNC_TIMEOUT, log_file=logs_dir() / "uv_sync.log", report=report,
    )  # fmt: skip
    if not yourmt3_python().is_file():
        raise SetupError("環境建立後找不到 Python 執行檔")
    report("  環境完成", 0.6)

    # 3) 權重（已存在且雜湊正確就略過）
    ckpt = checkpoint_file()
    if (
        ckpt.is_file()
        and ckpt.stat().st_size == CHECKPOINT_SIZE
        and _sha256(ckpt) == CHECKPOINT_SHA256
    ):
        report("▶ 權重已存在且驗證正確，略過下載", 0.95)
    else:
        report(f"▶ 下載權重 {CHECKPOINT_NAME}（約 {CHECKPOINT_SIZE / 1e6:.0f} MB）…", 0.6)
        url = (
            f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/"
            f"{urllib.parse.quote(CHECKPOINT_REPO_PATH)}"
        )
        download(url, ckpt, CHECKPOINT_SHA256, timeout=HTTP_TIMEOUT)
        report("  權重下載完成（SHA-256 已驗證）", 0.95)

    marker = {
        "install_format": INSTALL_FORMAT,
        "space_repo": SPACE_REPO,
        "space_revision": SPACE_REVISION,
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REVISION,
        "checkpoint": CHECKPOINT_NAME,
        "checkpoint_path": str(ckpt),
        "python": PYTHON_VERSION,
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (home / MARKER_NAME).write_text(json.dumps(marker, indent=2, ensure_ascii=False), "utf-8")
    report("✅ YourMT3+ 安裝完成", 1.0)


# ---------------------------------------------------------------------------
# 轉譜（主程式可重複使用）
# ---------------------------------------------------------------------------
def _runner_error_message(rc: int, stderr_text: str) -> str:
    detail = ""
    for line in reversed(stderr_text.splitlines()):
        if line.startswith("ERROR:"):
            detail = line[len("ERROR:") :].strip()
            break
    base = _RUNNER_EXIT_MESSAGES.get(rc, f"轉譜程式異常結束（結束碼 {rc}）")
    if "out of memory" in detail.lower():
        base = "顯示卡記憶體不足"
    return f"{base}（{detail}）" if detail else base


def transcribe(
    input_audio: Path,
    output_mid: Path,
    device: str = "cuda",
    progress_cb: Callable[[float], None] | None = None,
    timeout: float = TRANSCRIBE_TIMEOUT,
) -> Path:
    """用 YourMT3+ 把音檔轉成 MIDI（subprocess）；失敗丟 SetupError（繁中訊息）。"""
    if device not in ("cuda", "mps", "cpu"):
        raise ValueError("device 只能是 cuda、mps 或 cpu")
    input_audio = Path(input_audio).resolve()
    output_mid = Path(output_mid).resolve()
    if not input_audio.is_file():
        raise SetupError(f"找不到音檔：{input_audio}")
    if not is_installed():
        raise SetupError("YourMT3+ 尚未安裝完成，請先執行「安裝／重新安裝 YourMT3+」")
    cmd = [
        str(yourmt3_python()), "-I", "-X", "utf8", str(runner_path()),
        "--input", str(input_audio), "--output", str(output_mid),
        "--device", device, "--home", str(yourmt3_home()), "--weights-dir", str(weights_dir()),
    ]  # fmt: skip
    logs_dir().mkdir(parents=True, exist_ok=True)
    stderr_log = logs_dir() / "last_transcribe.log"
    with stderr_log.open("w+", encoding="utf-8", errors="replace") as err_fh:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=err_fh, text=True, encoding="utf-8",
            errors="replace", env=_child_env(), cwd=yourmt3_home(),
        )  # fmt: skip
        timed_out = threading.Event()

        def _kill() -> None:
            timed_out.set()
            proc.kill()

        timer = threading.Timer(timeout, _kill)
        timer.start()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.startswith("PROGRESS ") and progress_cb:
                    try:
                        progress_cb(float(line.split()[1]))
                    except (IndexError, ValueError):
                        log.debug("無法解析進度：%r", line)
            rc = proc.wait()
        finally:
            timer.cancel()
        err_fh.seek(0)
        stderr_text = err_fh.read()
    if timed_out.is_set():
        raise SetupError(f"轉譜逾時（超過 {timeout / 60:.0f} 分鐘）")
    if rc != 0:
        log.error("yourmt3_runner 失敗 rc=%s，細節見 %s", rc, stderr_log)
        raise SetupError(_runner_error_message(rc, stderr_text) + f"；細節見 {stderr_log}")
    if not output_mid.is_file() or output_mid.stat().st_size == 0:
        raise SetupError("轉譜完成但沒有產生 MIDI 檔")
    return output_mid


_TEST_WAV_CODE = r"""
import sys
import numpy as np
import soundfile as sf
sr = 22050
pitches = [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60, 67]  # 16 notes
dur = 0.75
out = []
for p in pitches:
    f = 440.0 * 2 ** ((p - 69) / 12)
    t = np.arange(int(sr * dur)) / sr
    wave = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 8))  # band-limited sawtooth
    env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (dur - 0.08 - t).clip(0) / 0.05)
    out.append(0.25 * wave * env)
sf.write(sys.argv[1], np.concatenate(out).astype("float32"), sr, subtype="PCM_16")
print("WAV", sys.argv[1])
"""

_LIST_NOTES_CODE = r"""
import sys
import mido
mid = mido.MidiFile(sys.argv[1])
t, on, notes = 0.0, {}, []
for msg in mid:
    t += msg.time
    if msg.type == "note_on" and msg.velocity > 0:
        on[(msg.channel, msg.note)] = t
    elif msg.type in ("note_off", "note_on") and (msg.channel, msg.note) in on:
        notes.append((on.pop((msg.channel, msg.note)), t, msg.note, msg.channel))
for s, e, n, ch in sorted(notes):
    print("NOTE %.2f %.2f %d %d" % (s, e, n, ch))
"""


def make_test_wav(dest: Path) -> Path:
    """在 YourMT3 環境裡合成 12 秒的測試旋律（C 大調音階上下行）。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(yourmt3_python()), "-I", "-X", "utf8", "-c", _TEST_WAV_CODE, str(dest)],
        check=True, capture_output=True, text=True, timeout=PROBE_TIMEOUT, env=_child_env(),
        cwd=tempfile.gettempdir(),
    )  # fmt: skip
    return dest


def list_midi_notes(mid: Path) -> list[tuple[float, float, int, int]]:
    """用 YourMT3 環境的 mido 讀出 (onset, offset, pitch, channel)。"""
    proc = subprocess.run(
        [str(yourmt3_python()), "-I", "-X", "utf8", "-c", _LIST_NOTES_CODE, str(mid)],
        check=True, capture_output=True, text=True, timeout=PROBE_TIMEOUT, env=_child_env(),
        cwd=tempfile.gettempdir(),
    )  # fmt: skip
    notes = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] == "NOTE":
            notes.append((float(parts[1]), float(parts[2]), int(parts[3]), int(parts[4])))
    return notes


# ---------------------------------------------------------------------------
# 互動選單
# ---------------------------------------------------------------------------
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _note_name(pitch: int) -> str:
    return f"{_NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


def _menu_install() -> None:
    import questionary

    if (
        is_installed()
        and not questionary.confirm("已經安裝過了，要重新安裝嗎？", default=False).ask()
    ):
        return
    try:
        install()
    except SetupError as exc:
        log.debug("安裝失敗", exc_info=True)
        print(f"❌ 安裝失敗：{exc}")
    except subprocess.TimeoutExpired:
        log.exception("安裝逾時")
        print("❌ 安裝逾時，請確認網路後再試一次")
    except (OSError, ValueError) as exc:  # 網路錯誤（URLError 是 OSError）、雜湊不符等
        log.exception("安裝失敗")
        print(f"❌ 安裝失敗：{exc}")
        print("   請確認網路連線與磁碟空間（約需 6 GB）後再試一次。")


def _menu_status() -> None:
    print("檢查中…")
    st = check_status(verify_hash=True)
    for d in st.details:
        print(f"  {d}")
    print(f"  環境：{'✅' if st.env_ok else '❌'}  程式碼：{'✅' if st.code_ok else '❌'}  "
          f"權重：{'✅' if st.weights_ok else '❌'}  GPU：{'✅' if st.gpu_ok else '❌'}")  # fmt: skip
    for p in st.problems:
        print(f"  ⚠️ {p}")
    if st.ready:
        print("YourMT3+ 可以使用 ✅" + ("" if st.gpu_ok else "（但只能用 CPU，速度很慢）"))


def _menu_test_run() -> None:
    import questionary

    if not is_installed():
        print("❌ 還沒安裝完成，請先選「安裝／重新安裝 YourMT3+」")
        return
    source = questionary.select(
        "要用哪個音檔試跑？",
        choices=["自動產生測試旋律（12 秒 C 大調音階）", "自己指定音檔路徑", "返回"],
    ).ask()
    if source is None or source == "返回":
        return
    out_dir = OUTPUTS_DIR / "yourmt3_test"
    try:
        if source.startswith("自動"):
            audio = make_test_wav(out_dir / "test_melody.wav")
            print(f"已產生測試音檔：{audio}")
        else:
            answer = questionary.path("請輸入音檔路徑（wav / mp3 / flac）：").ask()
            if not answer:
                return
            audio = Path(answer.strip().strip('"')).expanduser()
            if not audio.is_file():
                print(f"❌ 找不到檔案：{audio}")
                return
        st = check_status()
        device = st.device
        if device == "cpu":
            print("⚠️ 抓不到可用的 GPU，改用 CPU（會比較慢）")
        print("轉譜中…（第一次載入模型約需 10～30 秒）")
        last = [-1]

        def show(p: float) -> None:
            pct = int(p * 100)
            if pct >= last[0] + 10 or pct == 100:
                print(f"  進度 {pct}%")
                last[0] = pct

        start = time.monotonic()
        mid = transcribe(audio, out_dir / f"{audio.stem}.mid", device=device, progress_cb=show)
        elapsed = time.monotonic() - start
        notes = list_midi_notes(mid)
        print(f"✅ 完成（{elapsed:.1f} 秒）：{mid}，共 {len(notes)} 個音符")
        for s, e, n, _ch in notes[:20]:
            print(f"   {s:6.2f}–{e:6.2f} 秒  {_note_name(n):>4}（{n}）")
        if len(notes) > 20:
            print(f"   …其餘 {len(notes) - 20} 個略過")
    except SetupError as exc:
        print(f"❌ {exc}")
    except subprocess.TimeoutExpired:
        log.exception("試跑逾時")
        print("❌ 執行逾時")
    except (OSError, subprocess.CalledProcessError) as exc:
        log.exception("試跑失敗")
        print(f"❌ 試跑失敗：{exc}")


def main() -> int:
    import questionary

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    actions = {
        "安裝／重新安裝 YourMT3+（下載程式碼、建立獨立環境、下載權重）": _menu_install,
        "檢查安裝狀態（環境、權重、GPU 是否可用）": _menu_status,
        "用測試音檔試跑一次": _menu_test_run,
    }
    while True:
        choice = questionary.select(
            "YourMT3+ 轉譜工具（音檔 → MIDI）要做什麼？", choices=[*actions, "離開"]
        ).ask()
        if choice is None or choice == "離開":
            return 0
        try:
            actions[choice]()
        except KeyboardInterrupt:
            print("\n已中斷，回到選單。")
        print()


if __name__ == "__main__":
    sys.exit(main())
