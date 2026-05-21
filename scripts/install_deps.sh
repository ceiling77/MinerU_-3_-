#!/bin/bash
# 竞赛平台一键安装依赖
# 在任何授权镜像中运行（基础镜像/大语言模型基础镜像/MinerU GPU镜像）
set -e

echo "========================================"
echo "  安装项目依赖"
echo "========================================"

# LibreOffice（.doc 文件转换）
if ! command -v libreoffice &>/dev/null && ! command -v soffice &>/dev/null; then
    echo "[安装] LibreOffice..."
    apt-get update -q && apt-get install -y -q libreoffice --no-install-recommends
fi

# Python 依赖
echo "[安装] Python 依赖包..."
pip install -q --no-cache-dir \
    python-docx \
    pdfplumber \
    chromadb \
    sentence-transformers \
    rank-bm25 \
    jieba \
    fastapi \
    "uvicorn[standard]" \
    gradio \
    Pillow \
    pyyaml \
    aiofiles \
    python-multipart

# transformers / torch 通常在镜像中已有，按需补装
pip install -q --no-cache-dir \
    transformers \
    accelerate

echo ""
echo "========================================"
echo "  依赖安装完成"
echo "  运行自检: python scripts/check_platform.py"
echo "========================================"
