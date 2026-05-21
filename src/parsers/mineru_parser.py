"""
MinerU 文档解析封装
将 PDF/DOCX 转换为结构化内容块 + 提取图片
"""
import subprocess
import json
import shutil
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ParsedDocument:
    source_path: str
    doc_type: str                       # "work_instruction" | "risk_control" | "auto"
    markdown_text: str                  # 完整结构化文本（Markdown 格式）
    content_blocks: list[dict]          # 原始内容块（含位置、类型）
    image_paths: list[str]              # 提取出的图片绝对路径列表
    tables: list[dict]                  # 表格内容块
    sections: dict[str, str]            # {章节标题: 章节内容}，便于结构检查
    metadata: dict = field(default_factory=dict)


class MinerUParser:
    """
    封装 MinerU CLI (magic-pdf)，支持 PDF 和 DOCX 输入。
    DOCX 先用 LibreOffice 转 PDF，再交给 MinerU。
    """

    def __init__(self, output_base_dir: str = "data/outputs/parsed"):
        self.output_base = Path(output_base_dir)
        self.output_base.mkdir(parents=True, exist_ok=True)

    # ── 主入口 ────────────────────────────────────────────────────
    def parse(self, file_path: str, doc_type: str = "auto") -> ParsedDocument:
        src = Path(file_path)
        if not src.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        suffix = src.suffix.lower()
        if suffix in (".docx", ".doc"):
            pdf_path = self._convert_docx_to_pdf(src)
        elif suffix == ".pdf":
            pdf_path = src
        else:
            raise ValueError(f"不支持的格式: {suffix}，仅支持 PDF/DOCX")

        out_dir = self.output_base / src.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        self._run_mineru(pdf_path, out_dir)
        return self._load_results(src, out_dir, doc_type)

    # ── DOCX → PDF ───────────────────────────────────────────────
    def _convert_docx_to_pdf(self, docx_path: Path) -> Path:
        pdf_path = docx_path.with_suffix(".pdf")
        if pdf_path.exists():
            return pdf_path
        result = subprocess.run(
            ["libreoffice", "--headless", "--convert-to", "pdf",
             "--outdir", str(docx_path.parent), str(docx_path)],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError(f"LibreOffice 转换失败: {result.stderr}")
        return pdf_path

    # ── 调用 MinerU ───────────────────────────────────────────────
    def _run_mineru(self, pdf_path: Path, out_dir: Path):
        result = subprocess.run(
            ["magic-pdf", "-p", str(pdf_path), "-o", str(out_dir), "--method", "auto"],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            raise RuntimeError(f"MinerU 解析失败: {result.stderr[:500]}")

    # ── 加载解析结果 ──────────────────────────────────────────────
    def _load_results(self, src: Path, out_dir: Path, doc_type: str) -> ParsedDocument:
        """
        MinerU 输出结构：
          out_dir/<stem>/auto/<stem>.md
          out_dir/<stem>/auto/images/
          out_dir/<stem>/auto/<stem>_content_list.json
        """
        auto_dir = out_dir / src.stem / "auto"
        md_file = auto_dir / f"{src.stem}.md"
        content_json = auto_dir / f"{src.stem}_content_list.json"
        images_dir = auto_dir / "images"

        # 读取 Markdown
        markdown_text = ""
        if md_file.exists():
            markdown_text = md_file.read_text(encoding="utf-8")
        else:
            # 降级：拼接所有文本块
            markdown_text = self._fallback_text(content_json)

        # 读取内容块
        content_blocks = []
        if content_json.exists():
            with open(content_json, encoding="utf-8") as f:
                content_blocks = json.load(f)

        # 图片列表
        image_paths = []
        if images_dir.exists():
            image_paths = sorted(
                str(p) for p in images_dir.iterdir()
                if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
            )

        # 表格
        tables = [b for b in content_blocks if b.get("type") == "table"]

        # 解析章节结构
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
                "out_dir": str(auto_dir),
                "page_count": self._count_pages(content_blocks),
                "image_count": len(image_paths),
                "table_count": len(tables),
            },
        )

    # ── 工具方法 ──────────────────────────────────────────────────
    def _fallback_text(self, content_json: Path) -> str:
        if not content_json.exists():
            return ""
        try:
            with open(content_json, encoding="utf-8") as f:
                blocks = json.load(f)
            return "\n".join(b.get("text", "") for b in blocks if b.get("text"))
        except Exception:
            return ""

    def _extract_sections(self, markdown: str) -> dict[str, str]:
        """
        将 Markdown 按标题切分为 {标题: 内容} 字典。
        支持 # ## ### 风格标题。
        """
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

    def _count_pages(self, content_blocks: list[dict]) -> int:
        pages = {b.get("page_idx", 0) for b in content_blocks}
        return max(pages) + 1 if pages else 0
