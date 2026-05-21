"""
批处理调度器
线程池并发处理多份文档，带进度回调
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

from src.parsers.mineru_parser import MinerUParser
from src.agents.work_instruction_agent import WorkInstructionAgent
from src.agents.risk_control_agent import RiskControlAgent
from src.report.annotation_writer import write_annotated_docx
from src.report.report_generator import (
    generate_work_instruction_report,
    generate_risk_control_report,
)


def _infer_doc_type(file_path: str, explicit_type: str) -> str:
    """根据文件名关键词推断文档类型"""
    if explicit_type != "auto":
        return explicit_type
    name = Path(file_path).stem.lower()
    if any(kw in name for kw in ("风控", "风险", "高后果", "risk")):
        return "risk_control"
    return "work_instruction"   # 默认视为作业指导书


class BatchScheduler:

    def __init__(self, parser: MinerUParser,
                 wi_agent: WorkInstructionAgent,
                 rc_agent: RiskControlAgent,
                 output_dir: str = "data/outputs",
                 max_workers: int = 2):
        self.parser = parser
        self.wi_agent = wi_agent
        self.rc_agent = rc_agent
        self.default_output_dir = output_dir
        self.max_workers = max_workers

    def run(self, file_paths: list[str], doc_type: str = "auto",
            progress_callback: Optional[Callable] = None,
            output_dir: str = None) -> list[dict]:
        """
        并发审核文档列表，返回每份文档的结果摘要。
        progress_callback(i, total, file_path, result, error)
        """
        out_base = output_dir or self.default_output_dir
        total = len(file_paths)
        results = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {
                executor.submit(self._process_one, fp, doc_type, out_base): fp
                for fp in file_paths
            }
            for i, future in enumerate(as_completed(future_map), 1):
                fp = future_map[future]
                try:
                    result = future.result()
                    results.append(result)
                    if progress_callback:
                        progress_callback(i, total, fp, result, error=None)
                except Exception as e:
                    err = {"file": fp, "status": "failed", "error": str(e)}
                    results.append(err)
                    if progress_callback:
                        progress_callback(i, total, fp, None, error=str(e))

        return results

    def _process_one(self, file_path: str, doc_type: str,
                     output_dir: str = None) -> dict:
        out_base = Path(output_dir or self.default_output_dir)
        actual_type = _infer_doc_type(file_path, doc_type)
        stem = Path(file_path).stem

        # 解析文档
        doc = self.parser.parse(file_path, doc_type=actual_type)
        out_dir = out_base / stem
        out_dir.mkdir(parents=True, exist_ok=True)

        if actual_type == "work_instruction":
            audit_result = self.wi_agent.audit(doc)
            report_path = generate_work_instruction_report(audit_result, str(out_dir))
            annotated_path = self._write_annotation(
                file_path, audit_result.annotation_comments, out_dir, stem
            )
            return {
                "file": file_path,
                "doc_type": actual_type,
                "doc_name": audit_result.doc_name,
                "overall_score": audit_result.overall_score,
                "grade": audit_result.grade,
                "high_risk_count": len(audit_result.high_risk_items),
                "structure_score": audit_result.structure.score,
                "tech_param_score": audit_result.tech_params.score,
                "compliance_score": audit_result.compliance.score,
                "summary": audit_result.summary,
                "report_path": report_path,
                "annotated_path": annotated_path,
                "status": "success",
            }
        else:  # risk_control
            audit_result = self.rc_agent.audit(doc)
            report_path = generate_risk_control_report(audit_result, str(out_dir))
            annotated_path = self._write_annotation(
                file_path, audit_result.annotation_comments, out_dir, stem
            )
            return {
                "file": file_path,
                "doc_type": actual_type,
                "doc_name": audit_result.doc_name,
                "overall_score": audit_result.overall_score,
                "grade": audit_result.grade,
                "high_risk_count": len(audit_result.high_risk_items),
                "compliance_score": audit_result.compliance_score,
                "accuracy_score": audit_result.accuracy_score,
                "completeness_score": audit_result.completeness_score,
                "signature_valid": audit_result.signature.is_valid,
                "signature_date": audit_result.signature.signature_date,
                "image_count": len(audit_result.image_audits),
                "summary": audit_result.summary,
                "report_path": report_path,
                "annotated_path": annotated_path,
                "status": "success",
            }

    def _write_annotation(self, source: str, annotations: list[dict],
                           out_dir: Path, stem: str) -> Optional[str]:
        """仅对 DOCX 文件写批注"""
        if not source.lower().endswith(".docx"):
            return None
        try:
            out_path = str(out_dir / f"{stem}_带批注.docx")
            write_annotated_docx(source, annotations, out_path)
            return out_path
        except Exception as e:
            return None
