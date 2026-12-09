# macOS：讓 Apple GPU（MPS）不支援的運算自動改用 CPU。要在任何地方 import torch 之前設定。
from melody_gen.device import enable_mps_fallback as _enable_mps_fallback  # noqa: E402

_enable_mps_fallback()
