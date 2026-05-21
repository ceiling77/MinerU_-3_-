"""
审核报告生成器
输出带评分、高风险项、改进建议的 DOCX 报告
"""
from pathlib import Path
from datetime import datetime
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


# 颜色常量
_RED = RGBColor(0xC0, 0x00, 0x00)
_ORANGE = RGBColor(0xFF, 0x80, 0x00)
_BLUE = RGBColor(0x00, 0x70, 0xC0)
_GRAY = RGBColor(0x60, 0x60, 0x60)
_GREEN = RGBColor(0x00, 0x70, 0x00)

_LEVEL_COLOR = {"高": _RED, "中": _ORANGE, "低": _BLUE}
_GRADE_COLOR = {"优秀": _GREEN, "良好": _BLUE, "一般": _ORANGE, "不合格": _RED}


def _add_colored_para(doc, text: str, color: RGBColor = None, bold: bool = False,
                       style: str = None):
    p = doc.add_paragraph(style=style)
    run = p.add_run(text)
    if color:
        run.font.color.rgb = color
    if bold:
        run.bold = True
    return p


def _add_kv_table(doc, rows: list[tuple], header: bool = True):
    """添加简单键值表格"""
    t = doc.add_table(rows=len(rows), cols=2)
    t.style = "Table Grid"
    for i, (k, v) in enumerate(rows):
        t.rows[i].cells[0].text = str(k)
        t.rows[i].cells[1].text = str(v)
    return t


# ── 作业指导书审核报告 ────────────────────────────────────────────

def generate_work_instruction_report(audit_result, output_dir: str) -> str:
    from src.agents.work_instruction_agent import WorkInstructionAuditResult
    result: WorkInstructionAuditResult = audit_result

    doc = Document()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 标题
    title = doc.add_heading("作业指导书 AI 审核报告", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 基本信息
    doc.add_heading("一、基本信息", 1)
    _add_kv_table(doc, [
        ("文档名称", result.doc_name),
        ("审核时间", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("审核系统", "MinerU 智能审核系统 v1.0"),
    ])
    doc.add_paragraph()

    # 综合评分
    doc.add_heading("二、综合评分", 1)
    score_color = _GRADE_COLOR.get(result.grade, _GRAY)
    _add_colored_para(doc,
        f"综合评分：{result.overall_score} / 10.0  【{result.grade}】",
        color=score_color, bold=True)
    _add_kv_table(doc, [
        ("审核维度", "得分"),
        ("文档结构完整性（权重35%）", f"{result.structure.score} / 10"),
        ("技术参数准确性（权重40%）", f"{result.tech_params.score} / 10"),
        ("合规性与语言逻辑（权重25%）", f"{result.compliance.score} / 10"),
    ])
    doc.add_paragraph()

    # 结构审核详情
    doc.add_heading("三、文档结构审核", 1)
    _add_kv_table(doc, [
        ("目录完整性", "通过 ✓" if result.structure.catalog_complete else "不通过 ✗"),
        ("章节编号规范", "通过 ✓" if result.structure.chapter_numbering_valid else "不通过 ✗"),
        ("附录对应关系", "通过 ✓" if result.structure.appendix_matches_main else "需确认"),
    ])
    if result.structure.missing_sections:
        doc.add_paragraph("缺失章节：")
        for sec in result.structure.missing_sections:
            _add_colored_para(doc, f"  ✗ {sec}", color=_RED, style="List Bullet")
    if result.structure.details:
        doc.add_paragraph(f"说明：{result.structure.details}")
    doc.add_paragraph()

    # 技术参数详情
    doc.add_heading("四、技术参数审核", 1)
    if result.tech_params.params_found:
        t = doc.add_table(rows=1, cols=4)
        t.style = "Table Grid"
        hdr = t.rows[0].cells
        hdr[0].text, hdr[1].text, hdr[2].text, hdr[3].text = \
            "参数名", "文档值", "标准值", "合规"
        for p in result.tech_params.params_found:
            row = t.add_row().cells
            row[0].text = p.get("name", "")
            row[1].text = str(p.get("value", ""))
            row[2].text = str(p.get("standard_value", "—"))
            compliant = p.get("compliant", True)
            row[3].text = "✓" if compliant else "✗"
            if not compliant:
                for cell in row:
                    for para in cell.paragraphs:
                        for run in para.runs:
                            run.font.color.rgb = _RED
    else:
        doc.add_paragraph("未检测到明确的技术参数，请人工复核。")
    if result.tech_params.outdated_standards:
        doc.add_paragraph("过时标准引用：")
        for s in result.tech_params.outdated_standards:
            _add_colored_para(doc, f"  ! {s}", color=_ORANGE)
    if result.tech_params.critical_errors:
        doc.add_paragraph("严重错误：")
        for e in result.tech_params.critical_errors:
            _add_colored_para(doc, f"  ✗ {e}", color=_RED)
    doc.add_paragraph()

    # 高风险项
    doc.add_heading("五、高风险审核项", 1)
    if result.high_risk_items:
        for item in result.high_risk_items:
            _add_colored_para(doc, f"▸ {item}", color=_RED, style="List Bullet")
    else:
        doc.add_paragraph("未发现高风险项。")
    doc.add_paragraph()

    # 改进建议
    doc.add_heading("六、改进建议", 1)
    for i, s in enumerate(result.suggestions, 1):
        doc.add_paragraph(f"{i}. {s}", style="List Number")
    doc.add_paragraph()

    # 审核总结
    doc.add_heading("七、审核总结", 1)
    doc.add_paragraph(result.summary)

    output_path = out_dir / f"{result.doc_name}_审核报告.docx"
    doc.save(str(output_path))
    return str(output_path)


# ── 风控方案审核报告 ──────────────────────────────────────────────

def generate_risk_control_report(audit_result, output_dir: str) -> str:
    from src.agents.risk_control_agent import RiskControlAuditResult
    result: RiskControlAuditResult = audit_result

    doc = Document()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    title = doc.add_heading("高后果区风险管控方案 AI 审核报告", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 基本信息
    doc.add_heading("一、基本信息", 1)
    _add_kv_table(doc, [
        ("文档名称", result.doc_name),
        ("审核时间", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("审核系统", "MinerU 智能审核系统 v1.0"),
    ])
    doc.add_paragraph()

    # 综合评分
    doc.add_heading("二、综合评分", 1)
    score_color = _GRADE_COLOR.get(result.grade, _GRAY)
    _add_colored_para(doc,
        f"综合评分：{result.overall_score} / 10.0  【{result.grade}】",
        color=score_color, bold=True)
    _add_kv_table(doc, [
        ("审核维度", "得分"),
        ("合规性（权重25%）", f"{result.compliance_score} / 10"),
        ("准确性（权重25%）", f"{result.accuracy_score} / 10"),
        ("完整性（权重20%）", f"{result.completeness_score} / 10"),
        ("图像审核（权重30%）", f"{_calc_img_avg(result.image_audits)} / 10"),
    ])
    doc.add_paragraph()

    # 签章审核
    doc.add_heading("三、签章审核", 1)
    sig = result.signature
    sig_valid = sig.is_valid
    _add_colored_para(doc,
        f"有效签章：{'是 ✓' if sig_valid else '否 ✗ (需补充审批)'}",
        color=_GREEN if sig_valid else _RED, bold=True)
    _add_kv_table(doc, [
        ("签章日期", sig.signature_date),
        ("审批人", sig.approver_name),
        ("公章", "有 ✓" if sig.has_stamp else "无 ✗"),
    ])
    doc.add_paragraph()

    # 风险点清单
    doc.add_heading("四、风险点清单", 1)
    if result.risk_points:
        t = doc.add_table(rows=1, cols=4)
        t.style = "Table Grid"
        hdr = t.rows[0].cells
        hdr[0].text, hdr[1].text, hdr[2].text, hdr[3].text = \
            "位置", "风险描述", "等级", "改进建议"
        for rp in result.risk_points:
            row = t.add_row().cells
            row[0].text = rp.get("location", "")[:30]
            row[1].text = rp.get("description", "")
            row[2].text = rp.get("level", "中")
            row[3].text = rp.get("suggestion", "")
            level_color = _LEVEL_COLOR.get(rp.get("level", "中"), _GRAY)
            for cell in row:
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.color.rgb = level_color
    else:
        doc.add_paragraph("未发现明显风险点。")
    doc.add_paragraph()

    # 图像审核
    doc.add_heading("五、图像专项审核", 1)
    if result.image_audits:
        for ia in result.image_audits:
            doc.add_paragraph(
                f"【{_type_label(ia.image_type)}】"
                f"完整性评分：{ia.completeness_score}/10"
                f"  逃生路线规范：{'是' if ia.escape_routes_compliant else '否'}"
                f"  影响半径标注：{'是' if ia.influence_radius_marked else '否'}",
                style="List Bullet"
            )
            for issue in ia.issues:
                _add_colored_para(doc, f"  · {issue}", color=_ORANGE)
    else:
        _add_colored_para(doc, "未检测到路线图或影像资料，请人工检查图像附件。", color=_ORANGE)
    doc.add_paragraph()

    # 高风险项
    doc.add_heading("六、高风险审核项", 1)
    if result.high_risk_items:
        for item in result.high_risk_items:
            _add_colored_para(doc, f"▸ {item}", color=_RED, style="List Bullet")
    else:
        doc.add_paragraph("未发现高风险项。")
    doc.add_paragraph()

    # 改进建议
    doc.add_heading("七、改进建议", 1)
    for i, s in enumerate(result.suggestions, 1):
        doc.add_paragraph(f"{i}. {s}", style="List Number")
    doc.add_paragraph()

    # 审核总结
    doc.add_heading("八、审核总结", 1)
    doc.add_paragraph(result.summary)

    output_path = out_dir / f"{result.doc_name}_审核报告.docx"
    doc.save(str(output_path))
    return str(output_path)


def _calc_img_avg(image_audits) -> float:
    route = [ia for ia in image_audits
             if ia.image_type in ("evacuation_route", "entry_route", "area_overview")]
    if not route:
        return 4.0
    return round(sum(ia.completeness_score for ia in route) / len(route), 1)


def _type_label(img_type: str) -> str:
    return {
        "evacuation_route": "紧急疏散路线图",
        "entry_route": "进场路线图",
        "area_overview": "高后果区示意图",
    }.get(img_type, img_type)
