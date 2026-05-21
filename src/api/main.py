"""
FastAPI 主入口
提供 REST API 接口，支持单文档审核、批量审核、结果下载
"""
import uuid
import shutil
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

# ── 全局资源（懒加载，避免启动 OOM）─────────────────────────────────
_parser = None
_llm = None
_vlm = None
_retriever = None
_wi_agent = None
_rc_agent = None
_scheduler = None


def _get_components():
    global _parser, _llm, _vlm, _retriever, _wi_agent, _rc_agent, _scheduler
    if _scheduler is not None:
        return

    from src.parsers.mineru_parser import MinerUParser
    from src.models.transformers_llm_client import create_llm_client
    from src.models.metax_vlm_client import MetaXVLMClient
    from src.knowledge_base.retriever import KnowledgeRetriever
    from src.agents.work_instruction_agent import WorkInstructionAgent
    from src.agents.risk_control_agent import RiskControlAgent
    from src.agents.batch_scheduler import BatchScheduler

    _parser = MinerUParser()
    _llm = create_llm_client(backend="auto")
    _vlm = MetaXVLMClient()
    _retriever = KnowledgeRetriever()
    _wi_agent = WorkInstructionAgent(_llm, _retriever)
    _rc_agent = RiskControlAgent(_llm, _vlm, _retriever)
    _scheduler = BatchScheduler(_parser, _wi_agent, _rc_agent)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时不预加载模型，等第一次请求时再加载
    yield


app = FastAPI(
    title="MinerU 智能文档审核系统",
    description="基于 MinerU + 开源大模型的作业指导书与风控方案审核 API",
    version="1.0.0",
    lifespan=lifespan,
)

# ── 任务状态 ─────────────────────────────────────────────────────
_tasks: dict[str, dict] = {}

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = Path("data/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Schema ───────────────────────────────────────────────────────

class TaskStatus(BaseModel):
    task_id: str
    status: str
    progress: Optional[int] = None
    total: Optional[int] = None
    results: Optional[list] = None
    error: Optional[str] = None


# ── 接口 ─────────────────────────────────────────────────────────

@app.get("/health", summary="健康检查")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/audit/single", summary="单文档审核")
async def audit_single(
    file: UploadFile = File(...),
    doc_type: str = Query("auto", description="auto | work_instruction | risk_control"),
    background_tasks: BackgroundTasks = None,
):
    task_id = str(uuid.uuid4())[:8]
    save_path = UPLOAD_DIR / f"{task_id}_{file.filename}"
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    _tasks[task_id] = {"status": "pending", "total": 1, "progress": 0}
    background_tasks.add_task(_run_single, task_id, str(save_path), doc_type)
    return {"task_id": task_id, "message": "审核任务已提交，请通过 /task/{task_id} 查询进度"}


@app.post("/audit/batch", summary="批量文档审核")
async def audit_batch(
    files: list[UploadFile] = File(...),
    doc_type: str = Query("auto"),
    background_tasks: BackgroundTasks = None,
):
    task_id = str(uuid.uuid4())[:8]
    saved = []
    for f in files:
        p = UPLOAD_DIR / f"{task_id}_{f.filename}"
        with open(p, "wb") as fp:
            shutil.copyfileobj(f.file, fp)
        saved.append(str(p))

    _tasks[task_id] = {"status": "pending", "total": len(saved), "progress": 0}
    background_tasks.add_task(_run_batch, task_id, saved, doc_type)
    return {"task_id": task_id, "total": len(saved), "message": "批量审核已提交"}


@app.get("/task/{task_id}", response_model=TaskStatus, summary="查询任务状态与结果")
def get_task(task_id: str):
    if task_id not in _tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    t = _tasks[task_id]
    return TaskStatus(
        task_id=task_id, status=t["status"],
        progress=t.get("progress"), total=t.get("total"),
        results=t.get("results"), error=t.get("error"),
    )


@app.get("/download/{task_id}/{filename}", summary="下载审核报告")
def download(task_id: str, filename: str):
    path = OUTPUT_DIR / task_id / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(str(path), filename=filename,
                        media_type="application/octet-stream")


@app.get("/tasks", summary="列出所有任务（调试用）")
def list_tasks():
    return [
        {"task_id": k, "status": v["status"],
         "progress": v.get("progress"), "total": v.get("total")}
        for k, v in _tasks.items()
    ]


# ── 后台任务 ─────────────────────────────────────────────────────

def _run_single(task_id: str, file_path: str, doc_type: str):
    _tasks[task_id]["status"] = "running"
    try:
        _get_components()
        result = _scheduler._process_one(
            file_path, doc_type, output_dir=str(OUTPUT_DIR / task_id)
        )
        _tasks[task_id].update({"status": "done", "progress": 1, "results": [result]})
    except Exception as e:
        _tasks[task_id].update({"status": "failed", "error": str(e)})


def _run_batch(task_id: str, file_paths: list[str], doc_type: str):
    _tasks[task_id]["status"] = "running"

    def cb(i, total, fp, result, error):
        _tasks[task_id]["progress"] = i
        _tasks[task_id].setdefault("results", [])
        if result:
            _tasks[task_id]["results"].append(result)

    try:
        _get_components()
        results = _scheduler.run(
            file_paths, doc_type, progress_callback=cb,
            output_dir=str(OUTPUT_DIR / task_id)
        )
        _tasks[task_id].update({"status": "done", "results": results})
    except Exception as e:
        _tasks[task_id].update({"status": "failed", "error": str(e)})
