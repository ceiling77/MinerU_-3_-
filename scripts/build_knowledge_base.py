"""
构建 RAG 标准规范知识库
将 data/standards/ 下的文档向量化并存入 ChromaDB

用法：
  python scripts/build_knowledge_base.py
  python scripts/build_knowledge_base.py --standards_dir /mnt/data/standards
  python scripts/build_knowledge_base.py --text_only  # 跳过 MinerU（纯文本 txt 文件）
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if len(chunk) > 30:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def parse_with_mineru(file_path: str) -> str:
    import tempfile
    from src.parsers.mineru_parser import MinerUParser
    tmp_dir = str(Path(tempfile.gettempdir()) / "kb_parse")
    parser = MinerUParser(output_base_dir=tmp_dir)
    doc = parser.parse(file_path)
    return doc.markdown_text


def parse_plain(file_path: str) -> str:
    """简单文本读取，用于 txt 文件或 MinerU 不可用时"""
    p = Path(file_path)
    if p.suffix.lower() == ".txt":
        return p.read_text(encoding="utf-8", errors="ignore")
    # 用 python-docx 读 DOCX
    if p.suffix.lower() in (".docx", ".doc"):
        try:
            from docx import Document
            doc = Document(str(p))
            return "\n".join(para.text for para in doc.paragraphs)
        except Exception:
            pass
    return ""


def build_collection(standards_dir: str, vectordb_path: str, collection_name: str,
                     embed_model_path: str, use_mineru: bool = True):
    import chromadb
    from sentence_transformers import SentenceTransformer

    std_dir = Path(standards_dir)
    if not std_dir.exists():
        print(f"  [跳过] 目录不存在: {standards_dir}")
        return

    files = (list(std_dir.glob("**/*.pdf")) + list(std_dir.glob("**/*.docx"))
             + list(std_dir.glob("**/*.txt")))
    if not files:
        print(f"  [跳过] {standards_dir} 下没有文件")
        return

    print(f"\n[知识库] 构建集合: {collection_name}，共 {len(files)} 个文件")

    client = chromadb.PersistentClient(path=vectordb_path)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    col = client.create_collection(collection_name)

    embedder = SentenceTransformer(embed_model_path, device="auto", trust_remote_code=True)

    all_chunks, all_ids, all_metas = [], [], []

    for i, f in enumerate(files):
        print(f"  [{i+1}/{len(files)}] {f.name}")
        try:
            if use_mineru and f.suffix.lower() in (".pdf", ".docx"):
                text = parse_with_mineru(str(f))
            else:
                text = parse_plain(str(f))

            if not text.strip():
                print(f"    [警告] 空内容，跳过")
                continue

            chunks = chunk_text(text)
            print(f"    → {len(chunks)} 个文本块")
            for j, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_ids.append(f"{f.stem}_{j}")
                all_metas.append({"source": f.name, "chunk_idx": j})
        except Exception as e:
            print(f"    [错误] {e}")

    if not all_chunks:
        print("  [警告] 没有有效文本块，知识库为空")
        return

    # 分批向量化
    batch_size = 32
    all_embeddings = []
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]
        emb = embedder.encode(batch, normalize_embeddings=True).tolist()
        all_embeddings.extend(emb)
        print(f"  向量化: {min(i + batch_size, len(all_chunks))}/{len(all_chunks)}")

    col.add(documents=all_chunks, embeddings=all_embeddings,
            ids=all_ids, metadatas=all_metas)
    print(f"[知识库] {collection_name} 完成 → {len(all_chunks)} 个文本块")


def main():
    parser = argparse.ArgumentParser(description="构建 RAG 标准规范知识库")
    parser.add_argument("--standards_dir", default="data/standards")
    parser.add_argument("--vectordb_path", default="data/vectordb")
    parser.add_argument("--embed_model", default=None,
                        help="嵌入模型路径，默认从 configs/model_config.yaml 读取")
    parser.add_argument("--text_only", action="store_true",
                        help="跳过 MinerU，用简单文本读取（适合 txt 文件）")
    args = parser.parse_args()

    from src.config import find_model, get_model_config
    embed_path = args.embed_model or find_model(["bge-m3", "BAAI/bge-m3"])
    print(f"嵌入模型: {embed_path}")

    use_mineru = not args.text_only
    std_base = Path(args.standards_dir)

    # 作业指导书标准
    build_collection(
        str(std_base / "work_instruction_standards"),
        args.vectordb_path,
        "work_instruction_standards",
        embed_path,
        use_mineru,
    )

    # 高后果区风控方案标准
    build_collection(
        str(std_base / "risk_control_standards"),
        args.vectordb_path,
        "risk_control_standards",
        embed_path,
        use_mineru,
    )

    print("\n知识库构建完成！")


if __name__ == "__main__":
    main()
