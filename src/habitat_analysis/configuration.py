"""Loading the YAML experiment configuration, resolving project-relative paths, choosing the compute device."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(project_path(path).read_text())


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device(requested)


def device_description(device: torch.device) -> dict:
    info = {"device": str(device), "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if device.type == "cuda":
        info |= {
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_compute_capability": ".".join(map(str, torch.cuda.get_device_capability(device))),
            "gpu_memory_gb": round(torch.cuda.get_device_properties(device).total_memory / 1e9, 1),
            "cuda_runtime_version": torch.version.cuda,
        }
    return info
