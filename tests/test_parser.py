"""
MinerU 解析层测试
运行：python -m pytest tests/test_parser.py -v
或直接：python tests/test_parser.py <文件路径>
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_parse_sections():
    """单元测试：章节提取逻辑（无需 MinerU）"""
    from src.parsers.mineru_parser import MinerUParser
    parser = MinerUParser.__new__(MinerUParser)

    md = """# 1 目的
本作业指导书规定了管道焊接的操作规程。

## 1.1 适用范围
适用于直径 DN100 以上的管道焊接作业。

# 2 引用标准
- GB/T 50251-2015
- SY/T 4125-2013

# 3 作业步骤
## 3.1 准备工作
检查工具和材料。
"""
    sections = parser._extract_sections(md)
    print("章节提取结果:")
    for title, content in sections.items():
        print(f"  [{title}]: {content[:50]}...")

    assert "1 目的" in sections
    assert "2 引用标准" in sections
    assert "3 作业步骤" in sections
    print("✓ 章节提取测试通过")


def test_parse_real_file(file_path: str):
    """集成测试：解析真实文件（需要 MinerU 环境）"""
    from src.parsers.mineru_parser import MinerUParser

    parser = MinerUParser(output_base_dir="data/outputs/test_parse")
    print(f"\n[解析] {file_path}")
    doc = parser.parse(file_path, doc_type="work_instruction")

    print(f"  文档名: {doc.metadata['stem']}")
    print(f"  页数: {doc.metadata['page_count']}")
    print(f"  图片数: {doc.metadata['image_count']}")
    print(f"  表格数: {doc.metadata['table_count']}")
    print(f"  章节数: {len(doc.sections)}")
    print(f"  Markdown 长度: {len(doc.markdown_text)} 字符")
    print(f"  检测到的章节:")
    for title in list(doc.sections.keys())[:10]:
        print(f"    - {title}")
    if doc.image_paths:
        print(f"  图片列表 (前3张):")
        for p in doc.image_paths[:3]:
            print(f"    {p}")

    # 保存解析结果预览
    out = Path("data/outputs/test_parse") / f"{doc.metadata['stem']}_preview.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": doc.metadata,
            "sections": {k: v[:200] for k, v in doc.sections.items()},
            "image_paths": doc.image_paths,
            "table_count": len(doc.tables),
        }, f, ensure_ascii=False, indent=2)
    print(f"\n  解析预览已保存: {out}")
    return doc


if __name__ == "__main__":
    # 先跑单元测试
    test_parse_sections()

    # 如果提供了文件路径，跑集成测试
    if len(sys.argv) > 1:
        test_parse_real_file(sys.argv[1])
    else:
        print("\n提示：传入文件路径可测试真实解析")
        print("用法：python tests/test_parser.py /path/to/doc.pdf")
