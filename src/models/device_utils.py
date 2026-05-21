"""
设备检测工具 —— 自动适配沐曦 MetaX (maca) / NVIDIA (cuda) / CPU
"""
import os


def get_device() -> str:
    """
    优先级：maca(沐曦GPU) > cuda(NVIDIA) > cpu
    通过环境变量 FORCE_DEVICE 可强制指定
    """
    forced = os.environ.get("FORCE_DEVICE", "").strip().lower()
    if forced:
        return forced

    # 沐曦 MetaX GPU 检测
    try:
        import torch_maca
        if torch_maca.is_available():
            return "maca"
    except ImportError:
        pass

    # NVIDIA GPU 检测
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass

    return "cpu"


def get_torch_dtype():
    """fp16 在 maca/cuda 上均支持；cpu 用 fp32"""
    import torch
    device = get_device()
    return torch.float16 if device in ("maca", "cuda") else torch.float32


def is_gpu_available() -> bool:
    return get_device() in ("maca", "cuda")
