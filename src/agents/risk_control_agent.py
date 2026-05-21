"""
高后果区风险管控方案审核 Agent（多模态）
文本审核 + 签章OCR + 路线图/影像深度分析
"""
from dataclasses import dataclass, field
from pathlib import Path
from src.parsers.mineru_parser import ParsedDocument
from src.models.transformers_llm_client import BaseLLMClient
from src.models.metax_vlm_client import MetaXVLMClient
from src.knowledge_base.retriever import KnowledgeRetriever
from src.config import get_audit_rules


# ── 数据结构 ──────────────────────────────────────────────────────

@dataclass
class SignatureResult:
    has_signature: bool
    has_stamp: bool
    signature_date: str
    approver_name: str
    is_valid: bool
    source_image: str = ""


@dataclass
class ImageAuditItem:
    image_path: str
    image_type: str             # evacuation_route | entry_route | area_overview | other
    route_crosses_river: bool
    route_crosses_mountain: bool
    escape_routes_count: int
    escape_routes_compliant: bool
    influence_radius_marked: bool
    assembly_point_marked: bool
    completeness_score: float
    issues: list[str]
    suggestions: list[str]


@dataclass
class RiskControlAuditResult:
    doc_name: str
    compliance_score: float
    accuracy_score: float
    completeness_score: float
    signature: SignatureResult
    risk_points: list[dict]         # [{location, description, level, suggestion}]
    image_audits: list[ImageAuditItem]
    overall_score: float
    grade: str
    summary: str
    high_risk_items: list[str]
    suggestions: list[str]
    annotation_comments: list[dict] = field(default_factory=list)


# ── Prompts ───────────────────────────────────────────────────────

_TEXT_AUDIT_PROMPT = """\
你是一名油气高后果区风险管控方案审核专家，请全面审核以下方案文档。

【参考标准条文】：
{standards_context}

【文档内容】（节选，最多6000字）：
{text_snippet}

请从三个维度评分，并识别风险点，只输出以下JSON（不要其他文字）：
{{
  "compliance_score": 0到10（合规性：是否符合行业标准要求）,
  "accuracy_score": 0到10（准确性：技术参数、地理信息的准确性）,
  "completeness_score": 0到10（完整性：必要章节是否齐全）,
  "missing_elements": ["缺失要素列表"],
  "risk_points": [
    {{
      "location": "问题所在章节/段落（尽量精确）",
      "description": "风险点描述（50字以内）",
      "level": "高或中或低",
      "suggestion": "改进建议（50字以内）"
    }}
  ],
  "improvement_suggestions": ["整体改进建议，每条不超过50字"]
}}"""

_SUMMARY_PROMPT = """\
请为以下高后果区风险管控方案审核结果生成简洁总结（150字以内，中文）。

文档名称：{doc_name}
综合评分：{score}/10（{grade}）
合规性：{c1}/10  准确性：{c2}/10  完整性：{c3}/10
签章状态：{sig_status}（日期：{sig_date}）
图像审核：{img_count}张，逃生路线不规范{bad_route}张，未标影响半径{no_radius}张
高风险点：{high_risk_count}个

直接输出总结文字。"""


# ── Agent ─────────────────────────────────────────────────────────

class RiskControlAgent:

    def __init__(self, llm: BaseLLMClient, vlm: MetaXVLMClient,
                 retriever: KnowledgeRetriever):
        self.llm = llm
        self.vlm = vlm
        self.retriever = retriever
        self._rules = get_audit_rules().get("risk_control", {})
        self._weights = self._rules.get("weights", {
            "compliance": 0.25, "accuracy": 0.25,
            "completeness": 0.20, "image_audit": 0.30,
        })
        self._deductions = self._rules.get("deductions", {
            "no_valid_signature": -2.0,
            "missing_evacuation_diagram": -1.5,
            "high_risk_no_suggestion": -1.0,
        })
        self._img_rules = self._rules.get("image_rules", {
            "min_escape_routes": 2,
            "require_influence_radius": True,
        })

    def audit(self, doc: ParsedDocument) -> RiskControlAuditResult:
        text = doc.markdown_text
        snippet = text[:8000]

        # RAG 检索
        standards = self.retriever.retrieve(
            query=f"高后果区 风险管控 标准规范 管道 {text[:300]}",
            collection="risk_control_standards",
        ) if self.retriever.collection_exists("risk_control_standards") else "（知识库暂未建立）"

        # 文本审核
        text_result = self._audit_text(snippet, standards)

        # 图像分类与审核（并行处理）
        image_audits = self._audit_all_images(doc.image_paths)

        # 签章识别
        signature = self._find_signature(doc.image_paths, image_audits)

        # 评分计算
        img_score = self._calc_image_score(image_audits)
        raw_score = (
            float(text_result.get("compliance_score", 5.0)) * self._weights["compliance"]
            + float(text_result.get("accuracy_score", 5.0)) * self._weights["accuracy"]
            + float(text_result.get("completeness_score", 5.0)) * self._weights["completeness"]
            + img_score * self._weights["image_audit"]
        )
        # 特殊扣分
        deductions = self._calc_deductions(signature, image_audits,
                                           text_result.get("risk_points", []))
        overall_score = round(max(0.0, min(10.0, raw_score + deductions)), 1)
        grade = self._get_grade(overall_score)

        high_risk = self._collect_high_risk(text_result, image_audits, signature)
        suggestions = text_result.get("improvement_suggestions", [])
        summary = self._gen_summary(doc, text_result, signature, image_audits,
                                     overall_score, grade, high_risk)
        annotations = self._build_annotations(text_result, image_audits, signature)

        return RiskControlAuditResult(
            doc_name=doc.metadata.get("stem", "unknown"),
            compliance_score=float(text_result.get("compliance_score", 5.0)),
            accuracy_score=float(text_result.get("accuracy_score", 5.0)),
            completeness_score=float(text_result.get("completeness_score", 5.0)),
            signature=signature,
            risk_points=text_result.get("risk_points", []),
            image_audits=image_audits,
            overall_score=overall_score,
            grade=grade,
            summary=summary,
            high_risk_items=high_risk,
            suggestions=suggestions,
            annotation_comments=annotations,
        )

    # ── 文本审核 ─────────────────────────────────────────────────

    def _audit_text(self, text: str, standards: str) -> dict:
        prompt = _TEXT_AUDIT_PROMPT.format(
            standards_context=standards[:3000],
            text_snippet=text,
        )
        try:
            return self.llm.structured_chat([{"role": "user", "content": prompt}])
        except Exception as e:
            return {
                "compliance_score": 5.0, "accuracy_score": 5.0,
                "completeness_score": 5.0, "risk_points": [],
                "improvement_suggestions": [f"文本审核异常: {e}"],
                "missing_elements": [],
            }

    # ── 图像审核 ─────────────────────────────────────────────────

    def _audit_all_images(self, image_paths: list[str]) -> list[ImageAuditItem]:
        results = []
        for img_path in image_paths:
            try:
                img_type = self.vlm.classify_image(img_path)
                if img_type in ("evacuation_route", "entry_route", "area_overview"):
                    analysis = self.vlm.analyze_route_diagram(img_path)
                    results.append(ImageAuditItem(
                        image_path=img_path,
                        image_type=img_type,
                        route_crosses_river=analysis.get("route_crosses_river", False),
                        route_crosses_mountain=analysis.get("route_crosses_mountain", False),
                        escape_routes_count=int(analysis.get("escape_routes_count", 0)),
                        escape_routes_compliant=analysis.get("escape_routes_compliant", False),
                        influence_radius_marked=analysis.get("influence_radius_marked", False),
                        assembly_point_marked=analysis.get("assembly_point_marked", False),
                        completeness_score=float(analysis.get("diagram_completeness_score", 5.0)),
                        issues=analysis.get("issues", []),
                        suggestions=analysis.get("suggestions", []),
                    ))
            except Exception as e:
                results.append(ImageAuditItem(
                    image_path=img_path, image_type="error",
                    route_crosses_river=False, route_crosses_mountain=False,
                    escape_routes_count=0, escape_routes_compliant=False,
                    influence_radius_marked=False, assembly_point_marked=False,
                    completeness_score=0.0,
                    issues=[f"图像分析失败: {e}"], suggestions=[],
                ))
        return results

    def _find_signature(self, image_paths: list[str],
                        classified: list[ImageAuditItem]) -> SignatureResult:
        """先用文件名规则过滤，再用 VLM 识别签章页"""
        # 优先找分类为 signature_page 或文件名含关键词的图片
        candidates = [img for img in image_paths
                      if any(kw in Path(img).stem.lower()
                             for kw in ("sign", "章", "批", "审", "approve"))]
        if not candidates:
            # 对每张图片做签章检测（限制最多5张）
            candidates = image_paths[-5:]  # 通常签章在文档末尾

        for img_path in candidates:
            try:
                result = self.vlm.analyze_signature_page(img_path)
                if result.get("has_signature") or result.get("has_stamp"):
                    return SignatureResult(
                        has_signature=result.get("has_signature", False),
                        has_stamp=result.get("has_stamp", False),
                        signature_date=result.get("signature_date", "未识别"),
                        approver_name=result.get("approver_name", "未识别"),
                        is_valid=result.get("is_valid", False),
                        source_image=img_path,
                    )
            except Exception:
                continue
        return SignatureResult(False, False, "未找到", "未找到", False)

    # ── 评分计算 ─────────────────────────────────────────────────

    def _calc_image_score(self, image_audits: list[ImageAuditItem]) -> float:
        route_imgs = [ia for ia in image_audits
                      if ia.image_type in ("evacuation_route", "entry_route", "area_overview")]
        if not route_imgs:
            return 4.0      # 无路线图，基础扣分
        return round(sum(ia.completeness_score for ia in route_imgs) / len(route_imgs), 1)

    def _calc_deductions(self, sig: SignatureResult,
                         images: list[ImageAuditItem],
                         risk_points: list[dict]) -> float:
        d = 0.0
        if not sig.is_valid:
            d += self._deductions.get("no_valid_signature", -2.0)
        has_evacuation = any(ia.image_type == "evacuation_route" for ia in images)
        if not has_evacuation:
            d += self._deductions.get("missing_evacuation_diagram", -1.5)
        high_no_sug = sum(1 for rp in risk_points
                          if rp.get("level") == "高" and not rp.get("suggestion"))
        d += min(high_no_sug * self._deductions.get("high_risk_no_suggestion", -1.0), -3.0)
        return d

    def _get_grade(self, score: float) -> str:
        if score >= 8.5:
            return "优秀"
        if score >= 7.0:
            return "良好"
        if score >= 5.0:
            return "一般"
        return "不合格"

    # ── 高风险项汇总 ─────────────────────────────────────────────

    def _collect_high_risk(self, text_result: dict,
                            images: list[ImageAuditItem],
                            sig: SignatureResult) -> list[str]:
        items = []
        if not sig.is_valid:
            items.append(f"[签章] 无有效审批签章（日期：{sig.signature_date}）")
        for rp in text_result.get("risk_points", []):
            if rp.get("level") == "高":
                items.append(f"[高风险] {rp.get('description', '')}")
        for ia in images:
            min_routes = self._img_rules.get("min_escape_routes", 2)
            if ia.image_type == "evacuation_route":
                if not ia.escape_routes_compliant:
                    items.append(f"[路线图] 逃生路线不规范：{Path(ia.image_path).name}")
                if ia.escape_routes_count < min_routes:
                    items.append(f"[路线图] 逃生出口数量不足（{ia.escape_routes_count} < {min_routes}）")
            if self._img_rules.get("require_influence_radius") and not ia.influence_radius_marked:
                items.append(f"[路线图] 未标注潜在影响半径：{Path(ia.image_path).name}")
        return items

    def _gen_summary(self, doc, text_result, sig, images, score, grade, high_risk) -> str:
        bad_route = sum(1 for ia in images if not ia.escape_routes_compliant)
        no_radius = sum(1 for ia in images if not ia.influence_radius_marked)
        prompt = _SUMMARY_PROMPT.format(
            doc_name=doc.metadata.get("stem", ""),
            score=score, grade=grade,
            c1=text_result.get("compliance_score", "?"),
            c2=text_result.get("accuracy_score", "?"),
            c3=text_result.get("completeness_score", "?"),
            sig_status="有效" if sig.is_valid else "无效/未找到",
            sig_date=sig.signature_date,
            img_count=len(images), bad_route=bad_route, no_radius=no_radius,
            high_risk_count=len([r for r in high_risk if "[高风险]" in r]),
        )
        try:
            return self.llm.chat([{"role": "user", "content": prompt}], max_tokens=300)
        except Exception:
            return f"综合评分 {score}/10（{grade}），共 {len(high_risk)} 个高风险项。"

    def _build_annotations(self, text_result: dict,
                            images: list[ImageAuditItem],
                            sig: SignatureResult) -> list[dict]:
        anns = []
        if not sig.is_valid:
            anns.append({"type": "signature", "keyword": "审批",
                         "comment": f"审核意见：签章无效或未找到有效审批签章（日期：{sig.signature_date}）"})
        for rp in text_result.get("risk_points", []):
            anns.append({
                "type": "risk_point",
                "keyword": rp.get("location", "")[:15],
                "comment": f"[{rp.get('level','中')}风险] {rp.get('description','')} → {rp.get('suggestion','')}",
            })
        return anns
