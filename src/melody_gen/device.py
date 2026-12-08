"""選擇運算裝置：NVIDIA 顯卡（CUDA）→ Apple 晶片的 GPU（MPS）→ CPU。"""

from __future__ import annotations

import os
import sys

_LABELS = {
    "cuda": "NVIDIA 顯卡（CUDA）",
    "mps": "Apple 晶片的 GPU（MPS）",
    "cpu": "CPU（沒有可用的 GPU，會比較慢）",
}


def pick_device(cuda_available: bool, mps_available: bool) -> str:
    if cuda_available:
        return "cuda"
    if mps_available:
        return "mps"
    return "cpu"


def best_device() -> str:
    import torch

    mps = getattr(torch.backends, "mps", None)
    return pick_device(torch.cuda.is_available(), bool(mps and mps.is_available()))


def device_label(device: str) -> str:
    return _LABELS.get(device, device)


def enable_mps_fallback(platform: str = sys.platform) -> None:
    """macOS：MPS 不支援的運算自動改用 CPU，而不是直接失敗。

    PyTorch 只在初始化時讀這個環境變數，所以要在 import torch 之前呼叫。
    使用者自己設定過的值不覆蓋。
    """
    if platform == "darwin":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
