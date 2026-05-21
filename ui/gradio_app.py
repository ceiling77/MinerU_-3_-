"""
Gradio Web UI
支持单文档审核、批量审核、结果预览与下载
"""
import os
import sys
import json
import time
import requests
import gradio as gr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")
POLL_INTERVAL = 4       # 轮询间隔（秒）
MAX_WAIT = 600          # 最大等待时间（秒）


# ── API 辅助 ──────────────────────────────────────────────────────

def _wait_task(task_id: str, progress: gr.Progress = None) -> dict:
    total_wait = 0
    while total_wait < MAX_WAIT:
        time.sleep(POLL_INTERVAL)
        total_wait += POLL_INTERVAL
        try:
            status = requests.get(f"{API_BASE}/task/{task_id}", timeout=10).json()
        except Exception:
            continue
        done = status.get("progress", 0)
        total = max(status.get("total", 1), 1)
        if progress:
            progress(done / total, desc=f"已完成 {done}/{total}")
        if status["status"] == "done":
            return status
        if status["status"] == "failed":
            raise RuntimeError(status.get("error", "未知错误"))
    raise TimeoutError("审核超时，请检查服务状态")


def _format_single_result(result: dict) -> str:
    if not result:
        return "无结果"
    lines = [
        f"## {result.get('doc_name', result.get('file', ''))}",
        f"**类型：** {_type_cn(result.get('doc_type', ''))}",
        f"**综合评分：** {result.get('overall_score', '—')} / 10  [{result.get('grade', '')}]",
        f"**高风险项：** {result.get('high_risk_count', 0)} 个",
        "",
        "### 分项得分",
    ]
    if result.get("doc_type") == "work_instruction":
        lines += [
            f"- 结构完整性：{result.get('structure_score', '—')} / 10",
            f"- 技术参数：{result.get('tech_param_score', '—')} / 10",
            f"- 合规性：{result.get('compliance_score', '—')} / 10",
        ]
    else:
        lines += [
            f"- 合规性：{result.get('compliance_score', '—')} / 10",
            f"- 准确性：{result.get('accuracy_score', '—')} / 10",
            f"- 完整性：{result.get('completeness_score', '—')} / 10",
            f"- 签章有效：{'是 ✓' if result.get('signature_valid') else '否 ✗'}",
            f"- 签章日期：{result.get('signature_date', '—')}",
            f"- 图像数量：{result.get('image_count', 0)} 张",
        ]
    lines += ["", "### 审核总结", result.get("summary", "—")]
    return "\n".join(lines)


def _format_batch_results(results: list) -> tuple[str, str]:
    success = [r for r in results if r.get("status") == "success"]
    failed = [r for r in results if r.get("status") != "success"]
    avg = sum(r.get("overall_score", 0) for r in success) / max(len(success), 1)

    md_lines = [
        f"## 批量审核完成",
        f"**总计：** {len(results)}  |  **成功：** {len(success)}  |  **失败：** {len(failed)}",
        f"**平均评分：** {avg:.1f} / 10",
        "",
        "| 文档名称 | 类型 | 评分 | 等级 | 高风险项 | 状态 |",
        "|---------|------|------|------|---------|------|",
    ]
    for r in results:
        md_lines.append(
            f"| {Path(r.get('file','')).name} "
            f"| {_type_cn(r.get('doc_type',''))} "
            f"| {r.get('overall_score','—')} "
            f"| {r.get('grade','—')} "
            f"| {r.get('high_risk_count','—')} "
            f"| {'✓' if r.get('status')=='success' else '✗ '+r.get('error','')[:20]} |"
        )
    return "\n".join(md_lines), json.dumps(results, ensure_ascii=False, indent=2)


def _type_cn(t: str) -> str:
    return {"work_instruction": "作业指导书", "risk_control": "风控方案"}.get(t, t)


def _get_download_links(task_id: str, results: list) -> str:
    links = []
    for r in results:
        for key in ("report_path", "annotated_path"):
            p = r.get(key)
            if p:
                fname = Path(p).name
                links.append(f"- [{fname}]({API_BASE}/download/{task_id}/{fname})")
    return "\n".join(links) if links else "暂无下载文件"


# ── 单文档审核 ────────────────────────────────────────────────────

def audit_single(file, doc_type: str, progress=gr.Progress()):
    if file is None:
        return "请先上传文档", "", ""
    progress(0.05, desc="上传中...")
    try:
        with open(file.name, "rb") as f:
            resp = requests.post(
                f"{API_BASE}/audit/single",
                files={"file": (Path(file.name).name, f)},
                params={"doc_type": doc_type},
                timeout=30,
            )
        resp.raise_for_status()
        task_id = resp.json()["task_id"]
        progress(0.1, desc="等待审核...")
        status = _wait_task(task_id, progress)
        results = status.get("results", [])
        result_md = _format_single_result(results[0]) if results else "无结果"
        download_md = _get_download_links(task_id, results)
        return result_md, download_md, task_id
    except Exception as e:
        return f"错误：{e}", "", ""


# ── 批量审核 ─────────────────────────────────────────────────────

def audit_batch(files, doc_type: str, progress=gr.Progress()):
    if not files:
        return "请先上传文档", "", ""
    progress(0.05, desc="上传中...")
    try:
        file_tuples = [
            ("files", (Path(f.name).name, open(f.name, "rb")))
            for f in files
        ]
        resp = requests.post(
            f"{API_BASE}/audit/batch",
            files=file_tuples,
            params={"doc_type": doc_type},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        task_id = data["task_id"]
        progress(0.1, desc="批量审核中...")
        status = _wait_task(task_id, progress)
        results = status.get("results", [])
        summary_md, detail_json = _format_batch_results(results)
        download_md = _get_download_links(task_id, results)
        return summary_md, download_md, detail_json
    except Exception as e:
        return f"错误：{e}", "", ""


# ── UI 布局 ───────────────────────────────────────────────────────

_CSS = """
.score-box { border: 2px solid #ccc; border-radius: 8px; padding: 12px; }
"""

with gr.Blocks(title="MinerU 智能审核系统", theme=gr.themes.Soft(), css=_CSS) as demo:
    gr.Markdown("""
# 基于 MinerU 的作业指导书与风险管控方案智能审核系统
> 使用开源大模型（Qwen2.5 + Qwen2-VL）本地推理，不依赖商业 API
    """)

    with gr.Tab("单文档审核"):
        with gr.Row():
            with gr.Column(scale=1):
                upload_file = gr.File(label="上传文档（PDF 或 DOCX）",
                                       file_types=[".pdf", ".docx"])
                doc_type_single = gr.Radio(
                    choices=["auto", "work_instruction", "risk_control"],
                    value="auto",
                    label="文档类型",
                    info="auto=根据文件名自动判断",
                )
                audit_btn = gr.Button("开始审核", variant="primary", size="lg")
            with gr.Column(scale=2):
                result_md = gr.Markdown(label="审核结果")
        download_md = gr.Markdown(label="下载链接")
        task_id_box = gr.Textbox(label="任务ID（用于手动查询）", interactive=False)

        audit_btn.click(
            audit_single,
            inputs=[upload_file, doc_type_single],
            outputs=[result_md, download_md, task_id_box],
        )

    with gr.Tab("批量审核"):
        with gr.Row():
            with gr.Column(scale=1):
                batch_files = gr.File(
                    label="批量上传（可多选，PDF/DOCX）",
                    file_count="multiple",
                    file_types=[".pdf", ".docx"],
                )
                doc_type_batch = gr.Radio(
                    choices=["auto", "work_instruction", "risk_control"],
                    value="auto", label="文档类型",
                )
                batch_btn = gr.Button("开始批量审核", variant="primary", size="lg")
            with gr.Column(scale=2):
                batch_summary = gr.Markdown(label="批量审核汇总")
        batch_download = gr.Markdown(label="下载链接")
        batch_json = gr.Code(label="详细结果（JSON）", language="json")

        batch_btn.click(
            audit_batch,
            inputs=[batch_files, doc_type_batch],
            outputs=[batch_summary, batch_download, batch_json],
        )

    with gr.Tab("使用说明"):
        gr.Markdown("""
## 使用说明

### 支持的文档格式
- **PDF**：原生 PDF 或扫描件（MinerU 自动 OCR）
- **DOCX**：Word 文档

### 文档类型
| 类型 | 适用场景 | 审核维度 |
|------|---------|---------|
| **作业指导书** | 管道焊接、维修等作业程序文档 | 结构 + 技术参数 + 合规性 |
| **风险管控方案** | 高后果区管道风险管控文档 | 合规 + 准确 + 完整 + 图像分析 |
| **auto** | 根据文件名自动判断 | — |

### 输出说明
每份文档审核完成后输出：
1. **审核报告（DOCX）**：含评分、风险点、改进建议
2. **带批注文档（DOCX）**：原文档 + AI 批注（仅 DOCX 输入有效）

### API 说明
系统同时提供 REST API，文档地址：`http://服务地址:8000/docs`
        """)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
