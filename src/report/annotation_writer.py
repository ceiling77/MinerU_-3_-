"""
DOCX 批注写入
将审核意见以批注形式插入原始文档中对应段落
"""
from pathlib import Path
from datetime import datetime
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


_AUTHOR = "MinerU智能审核系统"


def _next_comment_id(doc: Document) -> str:
    """获取下一个可用批注 ID"""
    body = doc.element.body
    comments_el = body.getroottree().getroot().find(
        ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}comments"
    )
    if comments_el is None:
        return "1"
    existing = comments_el.findall(qn("w:comment"))
    return str(len(existing) + 1)


def _make_comment_element(comment_id: str, text: str) -> OxmlElement:
    """创建 w:comment XML 元素"""
    comment = OxmlElement("w:comment")
    comment.set(qn("w:id"), comment_id)
    comment.set(qn("w:author"), _AUTHOR)
    comment.set(qn("w:date"), datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"))

    para = OxmlElement("w:p")
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    lang = OxmlElement("w:lang")
    lang.set(qn("w:val"), "zh-CN")
    rpr.append(lang)
    run.append(rpr)

    t = OxmlElement("w:t")
    t.text = text
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    run.append(t)
    para.append(run)
    comment.append(para)
    return comment


def _ensure_comments_part(doc: Document) -> OxmlElement:
    """确保文档根节点下有 w:comments 元素"""
    root = doc.element.body.getroottree().getroot()
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    comments_el = root.find(f"{{{ns}}}comments")
    if comments_el is None:
        comments_el = OxmlElement("w:comments")
        root.append(comments_el)
    return comments_el


def _add_comment_to_run(run, comment_id: str):
    """在 run 前后插入批注起止标记"""
    start = OxmlElement("w:commentRangeStart")
    start.set(qn("w:id"), comment_id)
    end = OxmlElement("w:commentRangeEnd")
    end.set(qn("w:id"), comment_id)
    ref = OxmlElement("w:r")
    ref_inner = OxmlElement("w:commentReference")
    ref_inner.set(qn("w:id"), comment_id)
    ref.append(ref_inner)

    para = run._r.getparent()
    idx = list(para).index(run._r)
    para.insert(idx, start)
    para.insert(idx + 2, end)
    para.insert(idx + 3, ref)


def write_annotated_docx(source_docx: str,
                          annotation_comments: list[dict],
                          output_path: str) -> str:
    """
    将审核批注写入 DOCX。

    annotation_comments 格式：
      [{"type": "...", "keyword": "匹配关键词", "comment": "批注文字"}, ...]

    匹配逻辑：在每个段落中查找 keyword，找到则在该段落第一个 run 上添加批注。
    """
    if not Path(source_docx).exists():
        raise FileNotFoundError(f"源文件不存在: {source_docx}")

    doc = Document(source_docx)
    comments_el = _ensure_comments_part(doc)
    annotated_count = 0

    for ann in annotation_comments:
        keyword = ann.get("keyword", "").strip()
        comment_text = ann.get("comment", "")
        if not keyword or not comment_text:
            continue

        for para in doc.paragraphs:
            if keyword in para.text and para.runs:
                comment_id = _next_comment_id(doc)
                comments_el.append(_make_comment_element(comment_id, comment_text))
                _add_comment_to_run(para.runs[0], comment_id)
                annotated_count += 1
                break   # 每个 keyword 只标注第一处

    doc.save(output_path)
    return output_path
