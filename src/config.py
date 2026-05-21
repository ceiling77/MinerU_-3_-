"""
全局配置加载器
从 configs/ 读取 YAML，环境变量优先级最高
"""
import os
import yaml
from pathlib import Path
from functools import lru_cache

_ROOT = Path(__file__).parent.parent   # 项目根目录


def _load_yaml(name: str) -> dict:
    path = _ROOT / "configs" / name
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=None)
def get_model_config() -> dict:
    cfg = _load_yaml("model_config.yaml")
    # 环境变量覆盖
    if root := os.environ.get("MODEL_ROOT"):
        cfg["model_root"] = root
    return cfg


@lru_cache(maxsize=None)
def get_audit_rules() -> dict:
    return _load_yaml("audit_rules.yaml")


@lru_cache(maxsize=None)
def get_rag_config() -> dict:
    cfg = _load_yaml("rag_config.yaml")
    if vdb := os.environ.get("VECTORDB_PATH"):
        cfg["vectordb_path"] = vdb
    return cfg


def model_root() -> str:
    return get_model_config().get("model_root", "/mnt/models")


def find_model(candidates: list[str]) -> str:
    """在 model_root 下找第一个存在的模型目录，找不到返回第一个候选名"""
    root = Path(model_root())
    for name in candidates:
        p = root / name
        if p.exists():
            return str(p)
    return candidates[0]
