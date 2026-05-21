#!/bin/bash
# 竞赛平台启动脚本
# 在「大语言模型基础镜像」或「基础镜像（2025版）」中执行

set -e

# ── 1. 环境变量配置 ──────────────────────────────────────────────
export MODEL_ROOT="${MODEL_ROOT:-/mnt/models}"          # 平台模型挂载路径
export DATA_DIR="${DATA_DIR:-/mnt/data}"                 # 共享数据目录
export LLM_API_BASE="${LLM_API_BASE:-}"                  # 若有 vLLM 服务则填写
export FORCE_DEVICE="${FORCE_DEVICE:-}"                  # 留空=自动检测 maca/cuda

echo "=========================================="
echo "  MinerU 智能审核系统 - 竞赛平台启动"
echo "  MODEL_ROOT = $MODEL_ROOT"
echo "  DATA_DIR   = $DATA_DIR"
echo "=========================================="

# ── 2. 安装依赖（镜像中未预装的部分）───────────────────────────────
pip install -q \
    chromadb \
    rank-bm25 \
    jieba \
    python-docx \
    fastapi \
    uvicorn \
    gradio \
    sentence-transformers \
    Pillow

# ── 3. 构建 RAG 知识库（首次运行）──────────────────────────────────
if [ ! -d "$DATA_DIR/vectordb/work_instruction_standards" ]; then
    echo "[知识库] 首次构建，正在处理标准规范文档..."
    mkdir -p "$DATA_DIR/vectordb"
    python scripts/build_knowledge_base.py \
        --standards_dir "$DATA_DIR/standards/" \
        --vectordb_path "$DATA_DIR/vectordb" \
        --embed_model "$MODEL_ROOT/bge-m3"
    echo "[知识库] 构建完成"
else
    echo "[知识库] 已存在，跳过构建"
fi

# ── 4. 启动 FastAPI 服务 ────────────────────────────────────────
echo "[API] 启动审核服务..."
uvicorn src.api.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --timeout-keep-alive 300 &

API_PID=$!
echo "[API] PID=$API_PID，等待启动..."
sleep 10

# ── 5. 启动 Gradio UI ───────────────────────────────────────────
echo "[UI] 启动 Gradio Web 界面..."
python ui/gradio_app.py &
UI_PID=$!

echo "=========================================="
echo "  API 服务: http://0.0.0.0:8000"
echo "  API 文档: http://0.0.0.0:8000/docs"
echo "  Web UI:   http://0.0.0.0:7860"
echo "=========================================="

# 保持前台运行
wait $API_PID $UI_PID
