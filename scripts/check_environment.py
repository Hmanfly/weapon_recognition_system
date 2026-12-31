"""Record the current interpreter, dependency versions and CUDA visibility."""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


def gpu_inventory():
    command = shutil.which("nvidia-smi")
    if command is None:
        return []
    result = subprocess.run([
        command, "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,driver_version",
        "--format=csv",
    ], capture_output=True, text=True, timeout=10, check=False)
    return result.stdout.strip().splitlines() if result.returncode == 0 else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-single-cuda", action="store_true")
    args = parser.parse_args()
    packages = {}
    for package in ("numpy", "scipy", "pandas", "openpyxl", "librosa", "soundfile",
                    "scikit-learn", "matplotlib", "PySide6", "argon2-cffi", "torch", "torchaudio"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    cuda_count = torch.cuda.device_count()
    data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "python": sys.version, "interpreter": sys.executable,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"), "logical_cpu_count": os.cpu_count(),
        "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "visible_gpu_count": cuda_count, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_gpus": [{
            "index": i, "name": torch.cuda.get_device_name(i),
            "total_mib": torch.cuda.get_device_properties(i).total_memory / 2**20,
        } for i in range(cuda_count)],
        "nvidia_smi_global_inventory": gpu_inventory(), "packages": packages,
    }
    if args.require_single_cuda:
        if not torch.cuda.is_available() or cuda_count != 1:
            raise SystemExit("单卡 CUDA 检查失败。请核对 GPU 分配或使用 --device cpu。")
        value = torch.tensor([2.0, 3.0], device="cuda").square().sum().item()
        data["single_gpu_kernel_smoke"] = value == 13
    content = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    print(content, end="")


if __name__ == "__main__":
    main()
