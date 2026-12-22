"""Hardware and software provenance collector for experiment logs."""

from __future__ import annotations

import os
import platform


def _read_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _read_ram_total_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    return 0.0


def collect_hardware_info(device: str = "cpu") -> dict:
    """Return machine-readable hardware and software provenance for the current host."""
    gpu_desc = "none (CPU-only)"
    torch_ver = None
    try:
        import torch

        torch_ver = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_desc = f"{props.name} ({round(props.total_memory / (1024**3), 1)} GB VRAM)"
    except Exception:
        pass

    lgb_ver = None
    try:
        import lightgbm

        lgb_ver = lightgbm.__version__
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_model": _read_cpu_model(),
        "cpu_count_logical": os.cpu_count() or 1,
        "ram_total_gb": _read_ram_total_gb(),
        "device": device,
        "gpu": gpu_desc,
        "python": platform.python_version(),
        "torch": torch_ver,
        "lightgbm": lgb_ver,
    }
