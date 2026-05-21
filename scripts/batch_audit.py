"""
命令行批处理工具
支持在竞赛平台上直接批量审核文档，无需启动 Web 服务

使用方法（在大语言模型基础镜像中）：
  python scripts/batch_audit.py \
      --input /mnt/data/docs/ \
      --doc_type work_instruction \
      --output /mnt/data/outputs/ \
      --workers 2
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="MinerU 批量文档审核")
    parser.add_argument("--input", required=True, help="输入文档目录或单个文件")
    parser.add_argument("--doc_type", default="auto",
                        choices=["auto", "work_instruction", "risk_control"])
    parser.add_argument("--output", default="data/outputs", help="输出目录")
    parser.add_argument("--workers", type=int, default=1, help="并发数（受显存限制）")
    parser.add_argument("--model_root", default="/mnt/models")
    parser.add_argument("--vectordb", default="data/vectordb")
    args = parser.parse_args()

    import os
    os.environ.setdefault("MODEL_ROOT", args.model_root)

    # 延迟导入（避免启动时 OOM）
    print("[初始化] 加载模型与组件...")
    from src.parsers.mineru_parser import MinerUParser
    from src.models.transformers_llm_client import create_llm_client
    from src.models.metax_vlm_client import MetaXVLMClient
    from src.knowledge_base.retriever import KnowledgeRetriever
    from src.agents.work_instruction_agent import WorkInstructionAgent
    from src.agents.risk_control_agent import RiskControlAgent
    from src.agents.batch_scheduler import BatchScheduler

    parser_obj = MinerUParser()
    llm = create_llm_client(backend="auto")
    vlm = MetaXVLMClient()
    retriever = KnowledgeRetriever(vectordb_path=args.vectordb)
    wi_agent = WorkInstructionAgent(llm, retriever)
    rc_agent = RiskControlAgent(llm, vlm, retriever)
    scheduler = BatchScheduler(parser_obj, wi_agent, rc_agent,
                               output_dir=args.output,
                               max_workers=args.workers)

    # 收集输入文件
    input_path = Path(args.input)
    if input_path.is_file():
        files = [str(input_path)]
    else:
        files = [str(f) for f in input_path.glob("**/*")
                 if f.suffix.lower() in (".pdf", ".docx")]

    if not files:
        print(f"[错误] 在 {args.input} 下没有找到 PDF/DOCX 文件")
        sys.exit(1)

    print(f"[任务] 共 {len(files)} 份文档，类型={args.doc_type}，并发={args.workers}")
    start = time.time()

    def progress_cb(i, total, fp, result, error):
        status = "✓" if not error else "✗"
        score = result.get("overall_score", "—") if result else "—"
        print(f"  [{status}] {i}/{total}  {Path(fp).name}  综合评分: {score}")
        if error:
            print(f"       错误: {error}")

    results = scheduler.run(files, args.doc_type, progress_callback=progress_cb)

    elapsed = time.time() - start
    success = [r for r in results if r.get("status") == "success"]
    failed = [r for r in results if r.get("status") != "success"]

    print("\n========== 批量审核完成 ==========")
    print(f"总计: {len(results)}  成功: {len(success)}  失败: {len(failed)}")
    print(f"耗时: {elapsed/60:.1f} 分钟")
    if success:
        avg = sum(r.get("overall_score", 0) for r in success) / len(success)
        print(f"平均综合评分: {avg:.1f} / 10")

    # 保存汇总 JSON
    summary_path = Path(args.output) / "batch_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"汇总结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
