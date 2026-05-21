"""
竞赛平台兼容性自检脚本
上传代码后第一步运行：python scripts/check_platform.py

检查内容：
  1. Python 版本
  2. GPU 设备（maca / cuda / cpu）
  3. 必须的 pip 包
  4. MinerU (magic-pdf) 是否可用
  5. LibreOffice 是否可用（.doc 转换）
  6. 模型目录是否存在
  7. 数据目录权限
"""
import sys
import os
import shutil
import subprocess
from pathlib import Path

OK = "✓"
WARN = "⚠"
FAIL = "✗"

results = []

def check(label: str, ok: bool, detail: str = "", warn_only: bool = False):
    icon = OK if ok else (WARN if warn_only else FAIL)
    line = f"  {icon}  {label}"
    if detail:
        line += f"  →  {detail}"
    print(line)
    results.append((label, ok or warn_only, icon))


# ── 1. Python 版本 ────────────────────────────────────────────────
v = sys.version_info
check("Python 版本", v >= (3, 9),
      f"当前 {v.major}.{v.minor}.{v.micro}（要求 ≥ 3.9）")


# ── 2. GPU 设备 ──────────────────────────────────────────────────
print("\n[GPU 检测]")
device = "cpu"
try:
    import torch_maca
    if torch_maca.is_available():
        device = "maca"
        check("沐曦 MetaX GPU (maca)", True,
              f"设备数: {torch_maca.device_count()}")
except ImportError:
    check("沐曦 MetaX GPU (maca)", False, "torch_maca 未安装", warn_only=True)

try:
    import torch
    if torch.cuda.is_available():
        device = "cuda"
        check("NVIDIA CUDA GPU", True,
              f"设备: {torch.cuda.get_device_name(0)}")
    elif device == "cpu":
        check("NVIDIA CUDA GPU", False, "无可用 GPU，将使用 CPU", warn_only=True)
except ImportError:
    check("torch", False, "PyTorch 未安装")

print(f"     → 实际使用设备: {device}")


# ── 3. pip 包检查 ────────────────────────────────────────────────
print("\n[依赖包检测]")
required_pkgs = {
    "magic_pdf": ("MinerU", False),         # False = 可选
    "docx": ("python-docx", True),
    "pdfplumber": ("pdfplumber", True),
    "chromadb": ("chromadb", True),
    "sentence_transformers": ("sentence-transformers", True),
    "rank_bm25": ("rank-bm25", True),
    "jieba": ("jieba", True),
    "fastapi": ("fastapi", True),
    "uvicorn": ("uvicorn", True),
    "gradio": ("gradio", True),
    "transformers": ("transformers", False),
    "PIL": ("Pillow", True),
    "yaml": ("PyYAML", True),
}
missing_required = []
for module, (pkg_name, required) in required_pkgs.items():
    try:
        __import__(module)
        check(pkg_name, True)
    except ImportError:
        check(pkg_name, not required, f"未安装，pip install {pkg_name}", warn_only=not required)
        if required:
            missing_required.append(pkg_name)


# ── 4. MinerU 命令行 ─────────────────────────────────────────────
print("\n[工具检测]")
mineru_path = shutil.which("magic-pdf")
check("magic-pdf (MinerU)", mineru_path is not None,
      mineru_path or "未找到，.doc/.pdf 解析需要 MinerU GPU 镜像", warn_only=True)

# LibreOffice（.doc 转换）
lo_path = shutil.which("libreoffice") or shutil.which("soffice")
check("libreoffice (.doc 转换)", lo_path is not None,
      lo_path or "未找到。.doc 文件在 Linux 上需要 LibreOffice", warn_only=True)
if lo_path is None and sys.platform != "win32":
    print("     → 安装命令: apt-get install -y libreoffice")


# ── 5. 模型目录 ──────────────────────────────────────────────────
print("\n[模型目录检测]")
model_root = os.environ.get("MODEL_ROOT", "/mnt/models")
model_path = Path(model_root)
check("MODEL_ROOT 环境变量", "MODEL_ROOT" in os.environ,
      f"当前值: {model_root}（未设置则用默认值）", warn_only=True)
check("模型目录存在", model_path.exists(),
      str(model_path), warn_only=True)

if model_path.exists():
    model_candidates = [
        "Qwen2.5-14B-Instruct", "Qwen2.5-7B-Instruct",
        "Qwen2-VL-7B-Instruct", "InternVL2-8B", "bge-m3",
    ]
    for m in model_candidates:
        p = model_path / m
        check(f"  模型: {m}", p.exists(),
              str(p) if p.exists() else "未找到", warn_only=True)


# ── 6. 数据目录 ──────────────────────────────────────────────────
print("\n[数据目录检测]")
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
try:
    (data_dir / ".write_test").write_text("ok")
    (data_dir / ".write_test").unlink()
    check("data/ 目录可写", True, str(data_dir.resolve()))
except Exception as e:
    check("data/ 目录可写", False, str(e))

# 附件数据
for sub in ("附件文件/提交训练集/作业指导书",
             "附件文件/提交训练集/一区一案"):
    p = Path(sub)
    files = list(p.glob("*")) if p.exists() else []
    check(f"  {sub}", p.exists(), f"{len(files)} 个文件", warn_only=True)


# ── 7. 汇总 ──────────────────────────────────────────────────────
print("\n" + "=" * 55)
passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, icon in results if not ok and icon == FAIL)
warned = sum(1 for _, ok, icon in results if not ok and icon == WARN)

print(f"  通过: {passed}  警告: {warned}  失败: {failed}")
if missing_required:
    print(f"\n  需要安装的包:")
    install_cmd = "pip install " + " ".join(missing_required)
    print(f"    {install_cmd}")
if failed > 0:
    print(f"\n  {FAIL} 有 {failed} 个必须项未通过，请解决后再运行主程序")
elif warned > 0:
    print(f"\n  {WARN} 有 {warned} 个警告项，部分功能可能受限")
else:
    print(f"\n  {OK} 全部检查通过，可以运行主程序")
