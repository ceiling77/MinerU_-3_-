"""
本地规则审核脚本（无需大模型）
用真实文档验证解析和规则匹配是否正确

用法：
  cd E:\MinerU_context
  python scripts/local_rule_audit.py --type wi       # 审核所有作业指导书
  python scripts/local_rule_audit.py --type rc       # 审核所有风控方案
  python scripts/local_rule_audit.py --file 附件文件/...docx
"""
import sys, re, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── 规则配置（对照真实文档）──────────────────────────────────────
WI_REQUIRED = [
    "单位概况", "QHSE目标", "岗位设置", "职责",
    "重点业务流程", "运行管理", "安全管理",
    "操作", "应急处置", "风险识别", "考核", "附录",
]

RC_REQUIRED = [
    "高后果区基本信息", "风险分析", "风险评价",
    "管道本体管控", "外部环境", "社会依托",
    "前期处置", "现场图片",
]

# 风控方案关键表格字段
RC_TABLE_FIELDS = [
    "管道名称", "管道材质", "管道外径", "管道壁厚",
    "风险评价时间", "主要威胁因素",
]


# ── 解析函数 ─────────────────────────────────────────────────────

def parse_docx(path: str):
    from src.parsers.docx_native_parser import DocxNativeParser
    parser = DocxNativeParser(output_base_dir="data/outputs/local_audit")
    return parser.parse(path, doc_type="auto")


def extract_all_text_from_tables(path: str) -> str:
    """提取文档所有表格中的文字，拼成一段"""
    from docx import Document
    doc = Document(path)
    parts = []
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                t = cell.text.strip()
                if t:
                    parts.append(t)
    return " | ".join(parts)


# ── 作业指导书规则审核 ────────────────────────────────────────────

def audit_work_instruction(path: str) -> dict:
    doc = parse_docx(path)
    text = doc.markdown_text
    all_sections = " ".join(doc.sections.keys())

    missing = []
    found = []
    for req in WI_REQUIRED:
        if req in all_sections or req in text:
            found.append(req)
        else:
            missing.append(req)

    # 章节编号检查
    numbered = [t for t in doc.sections.keys()
                if re.match(r"^\d+[\s　.]", t)]
    numbering_ok = len(numbered) >= 5

    # 附录引用检查（"附录X："模式）
    appendix_refs = re.findall(r"附录\s*\d+", text)

    score = round(10.0 * len(found) / len(WI_REQUIRED), 1)

    return {
        "file": Path(path).name,
        "doc_type": "作业指导书",
        "score": score,
        "found_sections": found,
        "missing_sections": missing,
        "chapter_numbering_ok": numbering_ok,
        "appendix_references": len(appendix_refs),
        "image_count": doc.metadata["image_count"],
        "table_count": doc.metadata["table_count"],
        "para_count": doc.metadata.get("para_count", 0),
    }


# ── 风控方案规则审核 ─────────────────────────────────────────────

def audit_risk_control(path: str) -> dict:
    doc = parse_docx(path)
    text = doc.markdown_text
    table_text = extract_all_text_from_tables(path)
    all_text = text + " " + table_text

    missing_sections = []
    found_sections = []
    for req in RC_REQUIRED:
        if req in all_text:
            found_sections.append(req)
        else:
            missing_sections.append(req)

    # 表格关键字段检查
    missing_fields = []
    found_fields = []
    for field in RC_TABLE_FIELDS:
        if field in table_text:
            found_fields.append(field)
        else:
            missing_fields.append(field)

    # 编号格式检查
    stem = Path(path).stem
    code_match = re.search(r"CPY-\d+", stem) is not None

    # 签章日期检查（在文本中找年月日）
    dates = re.findall(r"20\d{2}年\d{1,2}月", all_text)

    # 电话号码检查（应急联系）
    phones = re.findall(r"1[3-9]\d{9}|0\d{2,3}-\d{7,8}", all_text)

    sec_score = round(10.0 * len(found_sections) / len(RC_REQUIRED), 1)
    field_score = round(10.0 * len(found_fields) / len(RC_TABLE_FIELDS), 1)
    score = round(sec_score * 0.6 + field_score * 0.4, 1)

    return {
        "file": Path(path).name,
        "doc_type": "高后果区风控方案",
        "score": score,
        "section_score": sec_score,
        "field_score": field_score,
        "found_sections": found_sections,
        "missing_sections": missing_sections,
        "found_table_fields": found_fields,
        "missing_table_fields": missing_fields,
        "code_format_ok": code_match,
        "date_mentions": list(set(dates))[:5],
        "emergency_phones": len(set(phones)),
        "image_count": doc.metadata["image_count"],
        "table_count": doc.metadata["table_count"],
    }


# ── 批量运行 ─────────────────────────────────────────────────────

def run_batch(file_list: list[str], audit_fn) -> list[dict]:
    results = []
    for i, f in enumerate(file_list, 1):
        print(f"  [{i}/{len(file_list)}] {Path(f).name}", end=" ... ", flush=True)
        try:
            r = audit_fn(f)
            results.append(r)
            print(f"分数: {r['score']}/10")
        except Exception as e:
            print(f"错误: {e}")
            results.append({"file": Path(f).name, "error": str(e), "score": 0})
    return results


def print_summary(results: list[dict]):
    success = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]
    if not success:
        print("没有成功的结果")
        return

    scores = [r["score"] for r in success]
    print(f"\n{'='*60}")
    print(f"总计: {len(results)} 份  成功: {len(success)}  失败: {len(failed)}")
    print(f"平均分: {sum(scores)/len(scores):.1f}/10")
    print(f"最高分: {max(scores)}/10  最低分: {min(scores)}/10")
    print(f"\n--- 各文档得分 ---")
    for r in sorted(success, key=lambda x: x["score"]):
        missing = r.get("missing_sections", [])
        miss_str = f"缺失: {','.join(missing[:3])}" if missing else "结构完整"
        print(f"  {r['score']:4.1f}  {r['file'][:50]}  ({miss_str})")
    if failed:
        print(f"\n失败文件:")
        for r in failed:
            print(f"  {r['file']}: {r.get('error','')[:60]}")


def main():
    parser = argparse.ArgumentParser(description="本地规则审核（无需大模型）")
    parser.add_argument("--type", choices=["wi", "rc", "all"], default="all",
                        help="wi=作业指导书, rc=一区一案风控方案, all=全部")
    parser.add_argument("--file", help="指定单个文件路径")
    parser.add_argument("--out", default="data/outputs/local_audit_results.json",
                        help="结果输出路径")
    args = parser.parse_args()

    data_root = Path("附件文件/提交训练集")
    all_results = []

    if args.file:
        path = args.file
        if "一区一案" in path or "风控" in path or "CPY" in path:
            r = audit_risk_control(path)
        else:
            r = audit_work_instruction(path)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return

    if args.type in ("wi", "all"):
        wi_dir = data_root / "作业指导书"
        wi_files = (list(wi_dir.glob("*.docx")) + list(wi_dir.glob("*.doc"))
                    + list(wi_dir.glob("*.pdf")))
        print(f"\n=== 作业指导书审核 ({len(wi_files)} 份) ===")
        results = run_batch([str(f) for f in wi_files], audit_work_instruction)
        all_results.extend(results)
        print_summary(results)

    if args.type in ("rc", "all"):
        rc_dir = data_root / "一区一案"
        rc_files = list(rc_dir.glob("*.docx"))
        print(f"\n=== 高后果区风控方案审核 ({len(rc_files)} 份) ===")
        results = run_batch([str(f) for f in rc_files], audit_risk_control)
        all_results.extend(results)
        print_summary(results)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {args.out}")


if __name__ == "__main__":
    main()
