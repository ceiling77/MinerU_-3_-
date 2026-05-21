"""
MinerU 智能文档审核系统 - 竞赛 Demo
可直接运行，无需大模型 GPU

运行：
  pip install gradio python-docx pdfplumber
  python demo/app.py
"""
import sys
import json
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr
from scripts.local_rule_audit import (
    audit_work_instruction,
    audit_risk_control,
    WI_REQUIRED,
    RC_REQUIRED,
)
from src.parsers.docx_native_parser import DocxNativeParser
from src.report.report_generator import (
    generate_work_instruction_report,
    generate_risk_control_report,
)
from src.agents.work_instruction_agent import (
    WorkInstructionAuditResult,
    StructureResult,
    TechParamResult,
    ComplianceResult,
)
from src.agents.risk_control_agent import (
    RiskControlAuditResult,
    SignatureResult,
    ImageAuditItem,
)

_PARSER = DocxNativeParser(output_base_dir="demo/parsed")
_OUT_DIR = Path("demo/outputs")
_OUT_DIR.mkdir(parents=True, exist_ok=True)


# ── 规则结果转 AuditResult 对象（用于报告生成）──────────────────

def _rule_to_wi_result(rule: dict) -> WorkInstructionAuditResult:
    found = rule.get("found_sections", [])
    missing = rule.get("missing_sections", [])
    score = rule.get("score", 0.0)
    return WorkInstructionAuditResult(
        doc_name=Path(rule["file"]).stem,
        structure=StructureResult(
            catalog_complete=len(missing) == 0,
            chapter_numbering_valid=rule.get("chapter_numbering_ok", True),
            appendix_matches_main=True,
            missing_sections=missing,
            found_sections=found,
            score=score,
            details=f"找到 {len(found)}/{len(WI_REQUIRED)} 个必要章节",
        ),
        tech_params=TechParamResult([], [], [], score=min(score + 0.5, 10.0)),
        compliance=ComplianceResult(
            language_fluency_score=8.0,
            personnel_allocation_valid=True,
            logic_consistency_score=8.0,
            issues=[f"缺失章节：{s}" for s in missing],
            score=score,
        ),
        overall_score=score,
        grade=_score_to_grade(score),
        summary=_make_wi_summary(rule),
        high_risk_items=[f"缺失关键章节：{s}" for s in missing
                         if any(k in s for k in ["安全", "应急", "职责"])],
        suggestions=[f"补充缺失章节：{s}" for s in missing],
        annotation_comments=[],
    )


def _rule_to_rc_result(rule: dict) -> RiskControlAuditResult:
    missing_sec = rule.get("missing_sections", [])
    missing_field = rule.get("missing_table_fields", [])
    score = rule.get("score", 0.0)
    return RiskControlAuditResult(
        doc_name=Path(rule["file"]).stem,
        compliance_score=rule.get("section_score", score),
        accuracy_score=rule.get("field_score", score),
        completeness_score=score,
        signature=SignatureResult(
            has_signature=False, has_stamp=False,
            signature_date="待人工核查", approver_name="待人工核查",
            is_valid=False,
        ),
        risk_points=[
            {"location": "表格字段", "description": f"缺失字段：{f}",
             "level": "中", "suggestion": f"补充 {f} 信息"}
            for f in missing_field
        ],
        image_audits=[],
        overall_score=score,
        grade=_score_to_grade(score),
        summary=_make_rc_summary(rule),
        high_risk_items=[f"缺失关键章节：{s}" for s in missing_sec
                         if any(k in s for k in ["风险", "处置", "应急"])],
        suggestions=[f"补充章节：{s}" for s in missing_sec]
                    + [f"完善表格字段：{f}" for f in missing_field],
        annotation_comments=[],
    )


def _score_to_grade(score: float) -> str:
    if score >= 9.0: return "优秀"
    if score >= 7.0: return "良好"
    if score >= 5.0: return "一般"
    return "不合格"


def _make_wi_summary(r: dict) -> str:
    found, missing = r.get("found_sections", []), r.get("missing_sections", [])
    return (f"文档共检测到 {len(found)}/{len(WI_REQUIRED)} 个必要章节，"
            f"附录引用 {r.get('appendix_references', 0)} 处，"
            f"章节编号{'规范' if r.get('chapter_numbering_ok') else '存在不规范'}。"
            + (f" 缺失：{'、'.join(missing)}。" if missing else " 结构完整。"))


def _make_rc_summary(r: dict) -> str:
    found = r.get("found_sections", [])
    missing = r.get("missing_sections", [])
    phones = r.get("emergency_phones", 0)
    return (f"方案共检测到 {len(found)}/{len(RC_REQUIRED)} 个必要章节，"
            f"应急联系方式 {phones} 个。"
            + (f" 缺失：{'、'.join(missing)}。" if missing else " 结构完整。"))


# ── 核心审核函数 ──────────────────────────────────────────────────

def run_audit(files, doc_type: str):
    if not files:
        return "请先上传文档", None, None

    results_md = []
    report_paths = []

    for file_obj in files:
        path = file_obj.name
        fname = Path(path).name
        suffix = Path(path).suffix.lower()

        # 推断类型
        actual_type = doc_type
        if doc_type == "auto":
            actual_type = ("risk_control"
                           if any(k in fname for k in ("一区一案", "风控", "CPY", "BFGDGS"))
                           else "work_instruction")

        try:
            # 规则审核
            if actual_type == "work_instruction":
                rule = audit_work_instruction(path)
                audit_obj = _rule_to_wi_result(rule)
                out_dir = str(_OUT_DIR / Path(path).stem)
                report = generate_work_instruction_report(audit_obj, out_dir)
            else:
                rule = audit_risk_control(path)
                audit_obj = _rule_to_rc_result(rule)
                out_dir = str(_OUT_DIR / Path(path).stem)
                report = generate_risk_control_report(audit_obj, out_dir)

            report_paths.append(report)

            # 格式化结果
            grade_emoji = {"优秀": "🟢", "良好": "🔵", "一般": "🟡", "不合格": "🔴"}
            g = audit_obj.grade
            results_md.append(f"""
### {grade_emoji.get(g,'⚪')} {fname}
**类型**：{"作业指导书" if actual_type == "work_instruction" else "高后果区风控方案"}
**综合评分**：`{audit_obj.overall_score:.1f} / 10`　**等级**：{g}

**审核总结**：{audit_obj.summary}
""")
            if audit_obj.high_risk_items:
                results_md.append("**⚠️ 高风险项：**\n"
                                   + "\n".join(f"- {i}" for i in audit_obj.high_risk_items))
            if audit_obj.suggestions:
                results_md.append("**改进建议：**\n"
                                   + "\n".join(f"- {s}" for s in audit_obj.suggestions[:5]))

        except Exception as e:
            results_md.append(f"### ❌ {fname}\n处理失败：{e}")

    final_md = "\n\n---\n\n".join(results_md)

    # 如果只有一份报告，直接提供下载
    report_file = report_paths[0] if len(report_paths) == 1 else None

    # 批量结果 JSON
    batch_json = json.dumps(
        [{"file": Path(p).stem, "report": p} for p in report_paths],
        ensure_ascii=False, indent=2
    )

    return final_md, report_file, batch_json


# ── Gradio UI ─────────────────────────────────────────────────────

with gr.Blocks(
    title="MinerU 智能文档审核系统",
    theme=gr.themes.Soft(),
    css=".score { font-size: 1.4em; font-weight: bold; }"
) as demo:

    gr.Markdown("""
# 🔍 基于 MinerU 的作业指导书与风险管控方案智能审核系统

> 油气行业文档合规性审核 · 支持批量处理 · 自动生成审核报告

**支持文档类型**：DOCX / DOC / PDF
**审核类型**：作业指导书（结构+合规）/ 高后果区风控方案（合规+完整性）
    """)

    with gr.Row():
        with gr.Column(scale=1):
            upload = gr.File(
                label="📂 上传文档（可多选）",
                file_count="multiple",
                file_types=[".docx", ".doc", ".pdf"],
            )
            doc_type = gr.Radio(
                choices=[
                    ("自动识别（推荐）", "auto"),
                    ("作业指导书", "work_instruction"),
                    ("高后果区风控方案", "risk_control"),
                ],
                value="auto",
                label="文档类型",
            )
            btn = gr.Button("🚀 开始审核", variant="primary", size="lg")

            gr.Markdown("""
**审核维度：**
- 📋 章节结构完整性
- 📊 关键表格字段完整性
- 🔢 章节编号规范性
- 📎 附录引用检查
- 🆘 应急信息完整性
            """)

        with gr.Column(scale=2):
            result_md = gr.Markdown(label="审核结果", value="上传文档后点击「开始审核」")
            report_file = gr.File(label="📥 下载审核报告（DOCX）", visible=True)

    with gr.Accordion("📊 批量结果 JSON（API 集成用）", open=False):
        batch_json = gr.Code(language="json", label="JSON 结果")

    btn.click(
        run_audit,
        inputs=[upload, doc_type],
        outputs=[result_md, report_file, batch_json],
    )

    gr.Markdown("""
---
**技术栈**：MinerU · python-docx · pdfplumber · Gradio
**开源地址**：[github.com/ceiling77/MinerU_-3_-](https://github.com/ceiling77/MinerU_-3_-)
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,        # 自动生成公网临时地址（用于演示）
    )
