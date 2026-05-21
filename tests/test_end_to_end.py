"""
端到端集成测试
在竞赛平台上运行，验证完整审核流程

用法：
  # 测试作业指导书
  python tests/test_end_to_end.py --file /path/to/作业指导书.docx --type work_instruction

  # 测试风控方案
  python tests/test_end_to_end.py --file /path/to/风控方案.pdf --type risk_control

  # 仅测试无模型的部分（解析 + 结构检查）
  python tests/test_end_to_end.py --file /path/to/doc.pdf --no_llm
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def run_work_instruction_test(file_path: str, use_llm: bool = True):
    from src.parsers.mineru_parser import MinerUParser
    from src.knowledge_base.retriever import KnowledgeRetriever

    print("\n===== 作业指导书端到端测试 =====")

    # Step 1: 解析
    print("\n[1/4] MinerU 解析...")
    t0 = time.time()
    parser = MinerUParser()
    doc = parser.parse(file_path, "work_instruction")
    print(f"  耗时: {time.time()-t0:.1f}s")
    print(f"  页数: {doc.metadata['page_count']}")
    print(f"  章节数: {len(doc.sections)}")
    print(f"  图片数: {doc.metadata['image_count']}")
    print(f"  章节列表: {list(doc.sections.keys())[:8]}")

    # Step 2: RAG
    print("\n[2/4] RAG 知识库检索...")
    retriever = KnowledgeRetriever()
    if retriever.collection_exists("work_instruction_standards"):
        ctx = retriever.retrieve("管道焊接 技术参数 标准", "work_instruction_standards")
        print(f"  检索到 {len(ctx)} 字符的标准条文")
    else:
        print("  知识库未建立，跳过（不影响审核，降级为规则模式）")

    if not use_llm:
        print("\n[跳过] LLM/VLM 推理（--no_llm 模式）")
        return doc

    # Step 3: 审核
    print("\n[3/4] LLM 审核中（约1-3分钟）...")
    from src.models.transformers_llm_client import create_llm_client
    from src.agents.work_instruction_agent import WorkInstructionAgent

    llm = create_llm_client()
    agent = WorkInstructionAgent(llm, retriever)
    t0 = time.time()
    result = agent.audit(doc)
    elapsed = time.time() - t0
    print(f"  耗时: {elapsed:.1f}s")
    print(f"  综合评分: {result.overall_score}/10 [{result.grade}]")
    print(f"  结构: {result.structure.score}  参数: {result.tech_params.score}  合规: {result.compliance.score}")
    print(f"  缺失章节: {result.structure.missing_sections}")
    print(f"  高风险项: {len(result.high_risk_items)}")
    for item in result.high_risk_items[:3]:
        print(f"    - {item}")

    # Step 4: 报告生成
    print("\n[4/4] 生成审核报告...")
    from src.report.report_generator import generate_work_instruction_report
    out_dir = f"data/outputs/test_{Path(file_path).stem}"
    report = generate_work_instruction_report(result, out_dir)
    print(f"  报告路径: {report}")

    if file_path.endswith(".docx"):
        from src.report.annotation_writer import write_annotated_docx
        ann_path = Path(out_dir) / f"{Path(file_path).stem}_带批注.docx"
        write_annotated_docx(file_path, result.annotation_comments, str(ann_path))
        print(f"  批注文档: {ann_path}")

    print(f"\n审核总结:\n{result.summary}")
    return result


def run_risk_control_test(file_path: str, use_llm: bool = True):
    from src.parsers.mineru_parser import MinerUParser
    from src.knowledge_base.retriever import KnowledgeRetriever

    print("\n===== 风控方案端到端测试 =====")

    print("\n[1/5] MinerU 解析...")
    t0 = time.time()
    parser = MinerUParser()
    doc = parser.parse(file_path, "risk_control")
    print(f"  耗时: {time.time()-t0:.1f}s | 页数: {doc.metadata['page_count']} | 图片: {doc.metadata['image_count']}")

    if not use_llm:
        print("[跳过] LLM/VLM 推理")
        return doc

    print("\n[2/5] VLM 图像分类...")
    from src.models.metax_vlm_client import MetaXVLMClient
    vlm = MetaXVLMClient()
    img_types = {}
    for img in doc.image_paths[:5]:  # 限制前5张
        img_type = vlm.classify_image(img)
        img_types[Path(img).name] = img_type
        print(f"  {Path(img).name}: {img_type}")

    print("\n[3/5] 签章识别...")
    from src.knowledge_base.retriever import KnowledgeRetriever
    retriever = KnowledgeRetriever()
    from src.models.transformers_llm_client import create_llm_client
    llm = create_llm_client()
    from src.agents.risk_control_agent import RiskControlAgent
    agent = RiskControlAgent(llm, vlm, retriever)

    print("\n[4/5] 多模态审核中（约3-5分钟）...")
    t0 = time.time()
    result = agent.audit(doc)
    print(f"  耗时: {time.time()-t0:.1f}s")
    print(f"  综合评分: {result.overall_score}/10 [{result.grade}]")
    print(f"  签章: {'有效' if result.signature.is_valid else '无效'} | 日期: {result.signature.signature_date}")
    print(f"  图像审核: {len(result.image_audits)} 张")
    print(f"  高风险项: {len(result.high_risk_items)}")

    print("\n[5/5] 生成审核报告...")
    from src.report.report_generator import generate_risk_control_report
    out_dir = f"data/outputs/test_{Path(file_path).stem}"
    report = generate_risk_control_report(result, out_dir)
    print(f"  报告路径: {report}")

    print(f"\n审核总结:\n{result.summary}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    parser.add_argument("--type", default="auto",
                        choices=["auto", "work_instruction", "risk_control"])
    parser.add_argument("--no_llm", action="store_true",
                        help="仅测试解析，跳过模型推理")
    args = parser.parse_args()

    doc_type = args.type
    if doc_type == "auto":
        name = Path(args.file).stem.lower()
        doc_type = "risk_control" if any(k in name for k in ("风控", "风险", "高后果")) \
                   else "work_instruction"
        print(f"自动判断文档类型: {doc_type}")

    if doc_type == "work_instruction":
        run_work_instruction_test(args.file, use_llm=not args.no_llm)
    else:
        run_risk_control_test(args.file, use_llm=not args.no_llm)


if __name__ == "__main__":
    main()
