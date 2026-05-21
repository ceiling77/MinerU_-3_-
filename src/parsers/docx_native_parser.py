"""
DOCX 原生解析器（不依赖 MinerU）
直接用 python-docx + zipfile 提取文本、表格、图片
适合本地开发调试，竞赛平台上用 MinerUParser 替换
"""
import zipfile
import re
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ParsedDocument:
    source_path: str
    doc_type: str
    markdown_text: str
    content_blocks: list[dict]
    image_paths: list[str]
    tables: list[dict]
    sections: dict[str, str]
    metadata: dict = field(default_factory=dict)


class DocxNativeParser:
    """
    直接解析 DOCX，输出与 MinerUParser 相同接口的 ParsedDocument。
    图片从 word/media/ 目录提取。
    """

    def __init__(self, output_base_dir: str = "data/outputs/parsed"):
        self.output_base = Path(output_base_dir)
        self.output_base.mkdir(parents=True, exist_ok=True)

    def parse(self, file_path: str, doc_type: str = "auto") -> ParsedDocument:
        src = Path(file_path)
        if not src.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        suffix = src.suffix.lower()
        if suffix == ".pdf":
            return self._parse_pdf(src, doc_type)
        if suffix == ".doc":
            return self._parse_doc_win32(src, doc_type)
        if suffix not in (".docx",):
            raise ValueError(f"不支持的格式: {suffix}")

        out_dir = self.output_base / src.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        # 提取图片
        image_paths = self._extract_images(src, out_dir)

        # 解析文本和表格
        from docx import Document
        doc = Document(str(src))

        paragraphs_text = []
        content_blocks = []
        for i, para in enumerate(doc.paragraphs):
            text = para.text.strip()
            if not text:
                continue
            style = para.style.name
            is_heading = "Heading" in style or "标题" in style
            content_blocks.append({
                "type": "title" if is_heading else "text",
                "text": text,
                "style": style,
                "idx": i,
            })
            # 转 Markdown
            level = self._heading_level(style)
            if level:
                paragraphs_text.append(f"{'#' * level} {text}")
            else:
                paragraphs_text.append(text)

        # 提取表格
        tables = []
        for ti, table in enumerate(doc.tables):
            rows = []
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                rows.append(cells)
            tables.append({"table_idx": ti, "rows": rows})
            # 把表格转为 Markdown 风格文本
            if rows:
                tmd = []
                for row in rows[:20]:
                    tmd.append("| " + " | ".join(c[:30] for c in row) + " |")
                paragraphs_text.append("\n".join(tmd))

        markdown_text = "\n\n".join(paragraphs_text)
        sections = self._extract_sections(markdown_text)

        return ParsedDocument(
            source_path=str(src),
            doc_type=doc_type,
            markdown_text=markdown_text,
            content_blocks=content_blocks,
            image_paths=image_paths,
            tables=tables,
            sections=sections,
            metadata={
                "stem": src.stem,
                "out_dir": str(out_dir),
                "page_count": 0,            # DOCX 无法直接获取页数
                "image_count": len(image_paths),
                "table_count": len(tables),
                "para_count": len(doc.paragraphs),
            },
        )

    # ── PDF 解析 ─────────────────────────────────────────────────

    def _parse_pdf(self, src: Path, doc_type: str) -> ParsedDocument:
        """用 pdfplumber 提取 PDF 文本（扫描件为空则标注）"""
        import pdfplumber
        out_dir = self.output_base / src.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        paragraphs_text = []
        page_count = 0
        with pdfplumber.open(str(src)) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                text = page.extract_text() or ""
                if text.strip():
                    paragraphs_text.append(text)

        markdown_text = "\n\n".join(paragraphs_text)
        if not markdown_text.strip():
            markdown_text = "（扫描件PDF，需要OCR处理，建议使用MinerU GPU镜像解析）"

        sections = self._extract_sections(markdown_text)
        return ParsedDocument(
            source_path=str(src), doc_type=doc_type,
            markdown_text=markdown_text, content_blocks=[],
            image_paths=[], tables=[], sections=sections,
            metadata={"stem": src.stem, "out_dir": str(out_dir),
                      "page_count": page_count, "image_count": 0,
                      "table_count": 0, "format": "pdf"},
        )

    # ── DOC (旧格式) 解析 ────────────────────────────────────────

    def _parse_doc_win32(self, src: Path, doc_type: str) -> ParsedDocument:
        """
        .doc 旧格式解析：
        - Windows：用 win32com（需要已安装 Word）
        - Linux/macOS：用 LibreOffice 转换为 .docx 后解析
        """
        import sys, shutil
        out_dir = self.output_base / src.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        if sys.platform == "win32":
            return self._parse_doc_via_win32com(src, doc_type, out_dir)
        else:
            return self._parse_doc_via_libreoffice(src, doc_type, out_dir)

    def _parse_doc_via_win32com(self, src: Path, doc_type: str,
                                 out_dir: Path) -> ParsedDocument:
        import win32com.client
        # Word 段落样式中，标题级别对应 wdStyleHeading1~9 = 1~9
        HEADING_STYLES = {
            "标题 1": 1, "标题 2": 2, "标题 3": 3, "标题 4": 4,
            "Heading 1": 1, "Heading 2": 2, "Heading 3": 3, "Heading 4": 4,
        }
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        paragraphs_text, tables = [], []
        try:
            doc = word.Documents.Open(str(src.resolve()))
            for para in doc.Paragraphs:
                text = para.Range.Text.strip().rstrip("\r\x07")
                if not text:
                    continue
                # 获取段落样式名，转为 Markdown 标题
                try:
                    style_name = para.Style.NameLocal
                except Exception:
                    style_name = ""
                level = HEADING_STYLES.get(style_name, 0)
                if level:
                    paragraphs_text.append(f"{'#' * level} {text}")
                else:
                    paragraphs_text.append(text)
            for ti in range(doc.Tables.Count):
                table = doc.Tables(ti + 1)
                rows = []
                for ri in range(1, table.Rows.Count + 1):
                    row = []
                    for ci in range(1, table.Columns.Count + 1):
                        try:
                            row.append(table.Cell(ri, ci).Range.Text.strip().rstrip("\r\x07"))
                        except Exception:
                            row.append("")
                    rows.append(row)
                tables.append({"table_idx": ti, "rows": rows})
            doc.Close(False)
        finally:
            word.Quit()
        markdown_text = "\n\n".join(paragraphs_text)
        sections = self._extract_sections(markdown_text)
        return ParsedDocument(
            source_path=str(src), doc_type=doc_type,
            markdown_text=markdown_text, content_blocks=[],
            image_paths=[], tables=tables, sections=sections,
            metadata={"stem": src.stem, "out_dir": str(out_dir),
                      "page_count": 0, "image_count": 0,
                      "table_count": len(tables), "format": "doc"},
        )

    def _parse_doc_via_libreoffice(self, src: Path, doc_type: str,
                                    out_dir: Path) -> ParsedDocument:
        """Linux/macOS：LibreOffice 将 .doc 转为 .docx，再用 python-docx 解析"""
        import subprocess, shutil
        soffice = shutil.which("libreoffice") or shutil.which("soffice")
        if not soffice:
            raise RuntimeError(
                "未找到 LibreOffice，请安装：apt-get install -y libreoffice"
            )
        result = subprocess.run(
            [soffice, "--headless", "--convert-to", "docx",
             "--outdir", str(out_dir), str(src.resolve())],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError(f"LibreOffice 转换失败: {result.stderr[:300]}")

        converted = out_dir / (src.stem + ".docx")
        if not converted.exists():
            raise RuntimeError(f"转换后文件未找到: {converted}")

        # 复用 DOCX 解析逻辑
        doc_parsed = self.parse(str(converted), doc_type)
        doc_parsed.source_path = str(src)   # 保留原始路径
        doc_parsed.metadata["format"] = "doc→docx"
        return doc_parsed

    def _extract_images(self, docx_path: Path, out_dir: Path) -> list[str]:
        """从 DOCX zip 包中提取 word/media/ 下的图片"""
        image_paths = []
        try:
            with zipfile.ZipFile(str(docx_path)) as z:
                media_files = [
                    n for n in z.namelist()
                    if n.startswith("word/media/") and n != "word/media/"
                       and Path(n).suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp")
                ]
                for media_file in sorted(media_files):
                    fname = Path(media_file).name
                    out_path = out_dir / fname
                    with z.open(media_file) as src_f:
                        out_path.write_bytes(src_f.read())
                    image_paths.append(str(out_path))
        except Exception as e:
            print(f"  [警告] 图片提取失败: {e}")
        return image_paths

    def _heading_level(self, style_name: str) -> int:
        """从样式名推断标题级别"""
        m = re.search(r"(\d+)", style_name)
        if m and ("Heading" in style_name or "标题" in style_name):
            return min(int(m.group(1)), 4)
        return 0

    def _extract_sections(self, markdown: str) -> dict[str, str]:
        sections: dict[str, str] = {}
        current_title = "__前言__"
        current_lines: list[str] = []
        for line in markdown.splitlines():
            m = re.match(r"^(#{1,4})\s+(.+)", line)
            if m:
                if current_lines:
                    sections[current_title] = "\n".join(current_lines).strip()
                current_title = m.group(2).strip()
                current_lines = []
            else:
                current_lines.append(line)
        if current_lines:
            sections[current_title] = "\n".join(current_lines).strip()
        return sections


def get_parser(file_path: str, output_base_dir: str = "data/outputs/parsed"):
    """
    自动选择解析器：
    - 本地开发：DocxNativeParser（无需 MinerU）
    - 竞赛平台：MinerUParser（更完整的图文解析）
    """
    try:
        import subprocess
        result = subprocess.run(
            ["magic-pdf", "--version"], capture_output=True, timeout=5
        )
        if result.returncode == 0:
            from src.parsers.mineru_parser import MinerUParser
            return MinerUParser(output_base_dir)
    except Exception:
        pass
    return DocxNativeParser(output_base_dir)
