# -*- coding: utf-8 -*-
"""设备 / 后端定义与探测。

五个可选后端：
  xpu     —— Intel Xe3 核显 / Arc（PyTorch XPU，共享系统内存）  ← 保留的核显选项
  cu130   —— NVIDIA CUDA 13.0（最新，新卡/新驱动）
  cu126   —— NVIDIA CUDA 12.6（主流，RTX 20/30/40/50）
  cu118   —— NVIDIA CUDA 11.8（旧卡/老驱动）
  mps     —— Apple Silicon GPU（Metal / PyTorch MPS，M1–M6；仅 macOS 13+）
  cpu     —— 纯 CPU（兜底）

「后端」指的是要安装哪一种 torch 轮子；运行时设备由 torch 检测得到。
（mps 是 macOS arm64 默认 PyTorch 轮子自带，无需单独 index。）
"""
from __future__ import annotations

import re
import subprocess
import sys

PYTORCH_INDEX = "https://download.pytorch.org/whl"

BACKENDS = [
    {
        "id": "xpu",
        "kind": "xpu",
        "label": "Intel Xe3 核显 (XPU)",
        "short": "Xe3 核显",
        "torch_version": "2.14.1+xpu",
        "index": f"{PYTORCH_INDEX}/xpu",
        "install": "setup\\install_backend.ps1 -Backend xpu",
        "hint": "本机核显选项（Arc B370 / Panther Lake Xe3，也兼容 Arc 独显与 Xe2）。"
                "使用系统共享内存，建议 ≥8GB 空闲内存。",
        "cuda_series": None,
        "device_type": "xpu",
    },
    {
        "id": "cu130",
        "kind": "cuda",
        "label": "NVIDIA CUDA 13.0",
        "short": "CUDA 13.0",
        "torch_version": "2.14.1+cu130",
        "index": f"{PYTORCH_INDEX}/cu130",
        "install": "setup\\install_backend.ps1 -Backend cu130",
        "hint": "最新 CUDA 13 轮子；适合 RTX 50 / 新驱动（NVIDIA 驱动 580+）。",
        "cuda_series": "13.0",
        "device_type": "cuda",
    },
    {
        "id": "cu126",
        "kind": "cuda",
        "label": "NVIDIA CUDA 12.6",
        "short": "CUDA 12.6",
        "torch_version": "2.14.1+cu126",
        "index": f"{PYTORCH_INDEX}/cu126",
        "install": "setup\\install_backend.ps1 -Backend cu126",
        "hint": "主流 CUDA 12 轮子；RTX 20/30/40/50 通用（驱动 560+）。",
        "cuda_series": "12.6",
        "device_type": "cuda",
    },
    {
        "id": "cu118",
        "kind": "cuda",
        "label": "NVIDIA CUDA 11.8",
        "short": "CUDA 11.8",
        "torch_version": "2.7.1+cu118",
        "index": f"{PYTORCH_INDEX}/cu118",
        "install": "setup\\install_backend.ps1 -Backend cu118",
        "hint": "老卡/老驱动兼容（GTX 10/16、RTX 20 早期驱动）；torch 最高 2.7.1。",
        "cuda_series": "11.8",
        "device_type": "cuda",
    },
    {
        "id": "mps",
        "kind": "mps",
        "label": "Apple Silicon GPU (Metal / MPS)",
        "short": "Apple MPS",
        "torch_version": "PyTorch（macOS arm64 默认轮子）",
        "index": "",
        "install": "pip install torch（macOS 默认轮子已含 MPS，或 ./setup/install_backend.sh mps）",
        "hint": "Apple M1–M6 芯片：Metal GPU 训练、统一内存。仅 macOS 13+ 的 Apple Silicon 可用；"
                "SDXL 建议 24–32GB 统一内存，16GB 版建议 SD1.5。",
        "cuda_series": None,
        "device_type": "mps",
    },
    {
        "id": "cpu",
        "kind": "cpu",
        "label": "CPU（兜底）",
        "short": "CPU",
        "torch_version": "2.14.1+cpu",
        "index": f"{PYTORCH_INDEX}/cpu",
        "install": "setup\\install_backend.ps1 -Backend cpu",
        "hint": "没有任何 GPU 时的兜底。512 分辨率约 6 秒/步（Core Ultra 5 338H 实测）。",
        "cuda_series": None,
        "device_type": "cpu",
    },
]

BACKEND_BY_ID = {b["id"]: b for b in BACKENDS}

_CACHE: dict | None = None


def _torch_build_id(version: str) -> str:
    """把 torch 版本串映射到后端 id。torch 2.14.1+xpu -> xpu; 2.14.1+cu130 -> cu130."""
    if "+xpu" in version:
        return "xpu"
    m = re.search(r"\+cu(\d+)", version)
    if m:
        return "cu" + m.group(1)
    if "+cpu" in version:
        return "cpu"
    return ""


def probe_environment(refresh: bool = False) -> dict:
    """探测当前 Python 环境：torch 版本、各后端可用性。结果带缓存。"""
    global _CACHE
    if _CACHE is not None and not refresh:
        return _CACHE

    info: dict = {
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
        "torch": None,
        "torch_build": "",          # xpu / cu130 / cu126 / cu118 / cpu / ""
        "cuda_version": "",
        "cuda_available": False,
        "cuda_device": "",
        "xpu_available": False,
        "xpu_device": "",
        "mps_available": False,
        "mps_device": "",
        "error": "",
        "backends": [],
    }
    try:
        import torch  # noqa: PLC0415
        info["torch"] = torch.__version__
        info["torch_build"] = _torch_build_id(torch.__version__)
        info["cuda_version"] = str(torch.version.cuda or "")
        try:
            if torch.cuda.is_available():
                info["cuda_available"] = True
                info["cuda_device"] = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            pass
        try:
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and xpu.is_available():
                info["xpu_available"] = True
                try:
                    info["xpu_device"] = xpu.get_device_name(0)
                except Exception:  # noqa: BLE001
                    info["xpu_device"] = "Intel XPU"
        except Exception:  # noqa: BLE001
            pass
        try:
            mps_b = getattr(torch.backends, "mps", None)
            if mps_b is not None and mps_b.is_available():
                info["mps_available"] = True
                info["mps_device"] = "Apple Silicon GPU (Metal)"
        except Exception:  # noqa: BLE001
            pass
    except Exception as e:  # noqa: BLE001
        info["error"] = f"未安装 torch（{type(e).__name__}: {str(e)[:80]}）"

    used_by_other: set[str] = set()
    for b in BACKENDS:
        avail = False
        reason = ""
        if info["torch"] is None:
            reason = "未安装 torch"
        elif b["id"] == "xpu":
            avail = bool(info["xpu_available"])
            if not avail:
                if info["torch_build"] == "xpu":
                    reason = "已装 torch+xpu，但未检测到 Intel XPU 设备（驱动/核显不支持）"
                else:
                    reason = f"未安装 XPU 版 torch（当前 {info['torch']}）"
        elif b["kind"] == "cuda":
            if info["torch_build"] == b["id"]:
                avail = bool(info["cuda_available"])
                if not avail:
                    reason = "已装该 CUDA 版 torch，但没有可用的 NVIDIA GPU/驱动"
            elif info["torch_build"] in BACKEND_BY_ID and BACKEND_BY_ID[info["torch_build"]]["kind"] == "cuda":
                reason = f"当前装的是 {BACKEND_BY_ID[info['torch_build']]['short']} 版 torch，不是 {b['short']}"
            else:
                reason = f"未安装 CUDA 版 torch（当前 {info['torch']}）"
        elif b["kind"] == "mps":
            avail = bool(info["mps_available"])
            if not avail:
                if sys.platform != "darwin":
                    reason = "仅 macOS 的 Apple Silicon（M1–M6）可用（当前系统不是 macOS）"
                elif info["torch_build"] in ("xpu",) or str(info["torch_build"]).startswith("cu"):
                    reason = f"当前 torch（{info['torch']}）不是 macOS arm64 版；Apple 芯片请安装默认轮子：pip install torch"
                else:
                    reason = "已装 torch 但 MPS 不可用（需要 Apple Silicon Mac + macOS 13+）"
        else:  # cpu
            avail = info["torch"] is not None
            if not avail:
                reason = "未安装 torch"
        if avail and b["id"] != "cpu":
            used_by_other.add(b["id"])
        info["backends"].append({
            "id": b["id"], "label": b["label"], "short": b["short"],
            "kind": b["kind"], "available": avail, "reason": reason,
            "install": b["install"], "index": b["index"],
            "torch_version": b["torch_version"], "hint": b["hint"],
        })
    # cpu 总是“可用”只要有 torch；但如果装的是 GPU 版 torch 也能当 cpu 用
    _CACHE = info
    return info


def backend_available(backend_id: str) -> tuple[bool, str]:
    """训练前检查：选中的后端是否可用，不可用时给出原因与恢复建议。"""
    env = probe_environment()
    for b in env["backends"]:
        if b["id"] == backend_id:
            if b["available"]:
                return True, ""
            msg = b["reason"]
            if backend_id == "cpu" and env["torch"] is None:
                msg += "；请先运行 " + b["install"]
            return False, msg
    return False, f"未知后端: {backend_id}"


def has_nvidia_smi() -> bool:
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=4)
        return r.returncode == 0 and b"GPU" in r.stdout
    except Exception:  # noqa: BLE001
        return False
