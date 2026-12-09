"""檢查執行環境：Python、PyTorch、顯卡（NVIDIA CUDA 或 Apple GPU），以及 anticipation 是否可 import。

用法：uv run python scripts/check_env.py（或從 start.bat 選單選「檢查環境」）
回傳碼：全部正常 0，有問題 1。
"""

from __future__ import annotations

import platform
import sys


def _mps_available(torch) -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps and mps.is_available())


def check() -> list[str]:
    """印出環境資訊，回傳問題清單（空清單代表一切正常）。"""
    problems: list[str] = []
    print(f"Python      : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")

    try:
        import torch
    except ImportError as exc:
        print(f"PyTorch     : 未安裝（{exc}）")
        return ["PyTorch 未安裝，請執行 uv sync"]

    print(f"PyTorch     : {torch.__version__}")
    if torch.version.cuda:
        print(f"CUDA (編譯) : {torch.version.cuda}")
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        name = torch.cuda.get_device_name(idx)
        cap = torch.cuda.get_device_capability(idx)
        mem_gb = torch.cuda.get_device_properties(idx).total_memory / 1024**3
        print(f"顯卡        : {name}（compute capability {cap[0]}.{cap[1]}，{mem_gb:.1f} GB）")
        try:
            x = torch.ones(8, device="cuda")
            assert float((x * 2).sum()) == 16.0
            print("CUDA 運算   : 正常")
        except Exception as exc:  # noqa: BLE001 - 回報給使用者看
            print(f"CUDA 運算   : 失敗（{exc}）")
            problems.append("顯卡無法執行 PyTorch 運算，可能是 PyTorch 版本不支援此顯卡")
    elif _mps_available(torch):
        print("顯卡        : Apple 晶片的 GPU（MPS）")
        try:
            x = torch.ones(8, device="mps")
            assert float((x * 2).sum().cpu()) == 16.0
            print("MPS 運算    : 正常")
        except Exception as exc:  # noqa: BLE001 - 回報給使用者看
            print(f"MPS 運算    : 失敗（{exc}）")
            problems.append("Apple GPU 無法執行 PyTorch 運算，請確認 macOS 是 14 以上")
    elif sys.platform == "darwin":
        print("顯卡        : 抓不到 Apple GPU（MPS），會用 CPU 運算（比較慢）")
        problems.append("Apple GPU（MPS）不可用：需要 Apple 晶片（M1 以後）與 macOS 14 以上")
    else:
        print("顯卡        : 抓不到 CUDA 顯卡")
        problems.append("CUDA 不可用：請確認已安裝 NVIDIA 驅動，且 PyTorch 是 CUDA 版")

    try:
        import anticipation  # noqa: F401
        from anticipation.sample import generate  # noqa: F401

        print("anticipation: 可 import")
    except ImportError as exc:
        print(f"anticipation: 無法 import（{exc}）")
        problems.append("anticipation 套件無法 import，請執行 uv sync")

    return problems


def main() -> int:
    problems = check()
    print()
    if problems:
        print("發現問題：")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("環境檢查通過 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
