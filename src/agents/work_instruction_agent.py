"""
作业指导书审核 Agent
三个串行审核维度：结构完整性 → 技术参数 → 合规性
"""
import re
from dataclasses import dataclass, field
from src.parsers.mineru_parser import ParsedDocument
from src.models.transformers_llm_client import BaseLLMClient
from src.knowledge_base.retriever import KnowledgeRetriever
from src.config import get_audit_rules


# ── 数据结构 ──────────────────────────────────────────────────────

@dataclass
class StructureResult:
    catalog_complete: bool
    chapter_numbering_valid: bool
    appendix_matches_main: bool
    missing_sections: list[str]
    found_sections: list[str]
    score: float
    details: str = ""


@dataclass
class TechParamResult:
    params_found: list[dict]        # [{name, value, standard_value, compliant, source}]
    outdated_standards: list[str]
    critical_errors: list[str]
    score: float


@dataclass
class ComplianceResult:
    language_fluency_score: float
    personnel_allocation_valid: bool
    logic_consistency_score: float
    issues: list[str]
    score: float


@dataclass
class WorkInstructionAuditResult:
    doc_name: str
    structure: StructureResult
    tech_params: TechParamResult
    compliance: ComplianceResult
    overall_score: float
    grade: str                          # 优秀/良好/一般/不合格
    summary: str
    high_risk_items: list[str]
    suggestions: list[str]
    annotation_comments: list[dict] = field(default_factory=list)


# ── Prompts ───────────────────────────────────────────────────────

_STRUCTURE_PROMPT = """\
你是一名油气行业作业指导书审核专家，请对以下内容进行【文档结构完整性】审核。

必须包含的章节（关键词匹配即可，不要求完全相同）：
{required_sections}

文档已检测到的章节标题列表：
{found_sections}

文档正文片段（前4000字）：
{text_snippet}

审核要求：
1. 对比必须章节与已检测章节，判断哪些缺失
2. 检查章节编号是否规范（如 1、1.1、1.2、2、2.1）
3. 检查附录是否与正文引用对应

请只输出以下JSON（不要其他文字）：
{{
  "catalog_complete": true或false,
  "chapter_numbering_valid": true或false,
  "appendix_matches_main": true或false,
  "missing_sections": ["缺失章节关键词列表"],
  "found_sections": ["已找到的必要章节列表"],
  "score": 评分0到10,
  "details": "一句话说明主要问题"
}}"""

_TECH_PARAM_PROMPT = """\
你是一名油气行业技术标准审核专家，请核查作业指导书中的技术参数是否符合标准。

【参考标准条文】（从知识库检索）：
{standards_context}

【文档内容】（节选，最多5000字）：
{text_snippet}

请识别文档中出现的技术参数，并与参考标准对比验证。重点关注：
- 压力等级、温度范围、壁厚要求
- 焊接工艺参数
- 检验频率/周期
- 人员资质要求
- 标准版本号引用

请只输出以下JSON：
{{
  "params_found": [
    {{
      "name": "参数名称",
      "value": "文档中的值",
      "standard_value": "标准规定值（若能从参考标准中找到）",
      "compliant": true或false,
      "source": "参考标准来源（若有）"
    }}
  ],
  "outdated_standards": ["过时标准引用，如GB/T xxxx-2005（已有更新版）"],
  "critical_errors": ["严重错误描述"],
  "score": 评分0到10
}}"""

_COMPLIANCE_PROMPT = """\
你是一名安全生产合规审核专家，请对作业指导书进行【语言逻辑与合规性】审核。

【文档内容】（节选）：
{text_snippet}

审核维度：
1. 语句是否通顺、无歧义（关注"严禁/禁止/不得"等否定表述）
2. 人员配备：岗位、资质、人数是否明确合理
3. 安全措施与作业步骤是否逻辑对应
4. 应急处置流程是否完整、可操作

请只输出以下JSON：
{{
  "language_fluency_score": 0到10,
  "personnel_allocation_valid": true或false,
  "logic_consistency_score": 0到10,
  "issues": ["问题描述列表，每条不超过50字"],
  "score": 综合评分0到10
}}"""

_SUMMARY_PROMPT = """\
请为以下作业指导书审核结果生成简洁的审核总结（150字以内，中文）。

文档名称：{doc_name}
综合评分：{overall_score}/10（{grade}）
结构评分：{structure_score}/10，缺失章节：{missing}
技术参数评分：{tech_score}/10，不合规参数：{bad_params}个
合规性评分：{compliance_score}/10
高风险项：{high_risk_count}个

直接输出总结文字，不要JSON格式。"""


# ── Agent ─────────────────────────────────────────────────────────

class WorkInstructionAgent:

    def __init__(self, llm: BaseLLMClient, retriever: KnowledgeRetriever):
        self.llm = llm
        self.retriever = retriever
        self._rules = get_audit_rules().get("work_instruction", {})
        self._required = self._rules.get("required_sections", [
            "目的", "适用范围", "引用标准", "术语", "职责",
            "作业步骤", "安全措施", "应急", "附录",
        ])
        self._weights = self._rules.get("weights", {
            "structure": 0.35, "tech_params": 0.40, "compliance": 0.25
        })
        self._thresholds = self._rules.get("grade_thresholds", {
            "excellent": 8.5, "good": 7.0, "pass_": 5.0
        })

    def audit(self, doc: ParsedDocument) -> WorkInstructionAuditResult:
        # 截取合适长度的文本（避免超 context）
        text = doc.markdown_text
        snippet_full = text[:8000]
        snippet_mid = text[:5000]

        # 从 RAG 知识库检索相关标准
        standards = self.retriever.retrieve(
            query=f"作业指导书 技术参数 安全规范 {text[:300]}",
            collection="work_instruction_standards",
        ) if self.retriever.collection_exists("work_instruction_standards") else "（知识库暂未建立）"

        structure = self._check_structure(doc.sections, snippet_full)
        tech_params = self._check_tech_params(snippet_mid, standards)
        compliance = self._check_compliance(snippet_full)

        overall_score = round(
            structure.score * self._weights["structure"]
            + tech_params.score * self._weights["tech_params"]
            + compliance.score * self._weights["compliance"],
            1
        )
        grade = self._get_grade(overall_score)
        high_risk = self._collect_high_risk(structure, tech_params, compliance)
        suggestions = self._collect_suggestions(structure, tech_params, compliance)
        summary = self._gen_summary(doc, structure, tech_params, compliance,
                                    overall_score, grade, high_risk)
        annotations = self._build_annotations(structure, tech_params, compliance)

        return WorkInstructionAuditResult(
            doc_name=doc.metadata.get("stem", "unknown"),
            structure=structure,
            tech_params=tech_params,
            compliance=compliance,
            overall_score=overall_score,
            grade=grade,
            summary=summary,
            high_risk_items=high_risk,
            suggestions=suggestions,
            annotation_comments=annotations,
        )

    # ── 结构完整性审核 ────────────────────────────────────────────

    def _check_structure(self, sections: dict[str, str], text: str) -> StructureResult:
        found_titles = list(sections.keys())

        # 先用规则快速判断（减少 LLM 调用成本）
        found_required = []
        missing = []
        for req in self._required:
            if any(req in t for t in found_titles) or req in text:
                found_required.append(req)
            else:
                missing.append(req)

        # 用 LLM 做更精细的判断
        prompt = _STRUCTURE_PROMPT.format(
            required_sections="\n".join(f"- {s}" for s in self._required),
            found_sections="\n".join(f"- {t}" for t in found_titles[:50]),
            text_snippet=text[:4000],
        )
        try:
            result = self.llm.structured_chat([{"role": "user", "content": prompt}])
            # 合并规则结果与 LLM 结果
            llm_missing = result.get("missing_sections", missing)
            llm_found = result.get("found_sections", found_required)
            score = float(result.get("score", self._calc_structure_score(missing)))
            return StructureResult(
                catalog_complete=result.get("catalog_complete", len(missing) == 0),
                chapter_numbering_valid=result.get("chapter_numbering_valid", True),
                appendix_matches_main=result.get("appendix_matches_main", True),
                missing_sections=llm_missing,
                found_sections=llm_found,
                score=score,
                details=result.get("details", ""),
            )
        except Exception as e:
            # LLM 失败时降级为规则结果
            score = self._calc_structure_score(missing)
            return StructureResult(
                catalog_complete=len(missing) == 0,
                chapter_numbering_valid=self._check_numbering(found_titles),
                appendix_matches_main=True,
                missing_sections=missing,
                found_sections=found_required,
                score=score,
                details=f"规则检查（LLM 不可用: {e}）",
            )

    def _calc_structure_score(self, missing: list[str]) -> float:
        total = len(self._required)
        found = total - len(missing)
        return round(10.0 * found / max(total, 1), 1)

    def _check_numbering(self, titles: list[str]) -> bool:
        pattern = re.compile(r"^\d+(\.\d+)*[\s　]")
        numbered = [t for t in titles if pattern.match(t)]
        return len(numbered) >= len(titles) * 0.6

    # ── 技术参数审核 ───────────────────────────────────────────────

    def _check_tech_params(self, text: str, standards: str) -> TechParamResult:
        prompt = _TECH_PARAM_PROMPT.format(
            standards_context=standards[:3000],
            text_snippet=text,
        )
        try:
            result = self.llm.structured_chat([{"role": "user", "content": prompt}])
            return TechParamResult(
                params_found=result.get("params_found", []),
                outdated_standards=result.get("outdated_standards", []),
                critical_errors=result.get("critical_errors", []),
                score=float(result.get("score", 7.0)),
            )
        except Exception as e:
            return TechParamResult([], [], [f"审核异常: {e}"], score=5.0)

    # ── 合规性审核 ────────────────────────────────────────────────

    def _check_compliance(self, text: str) -> ComplianceResult:
        prompt = _COMPLIANCE_PROMPT.format(text_snippet=text[:6000])
        try:
            result = self.llm.structured_chat([{"role": "user", "content": prompt}])
            return ComplianceResult(
                language_fluency_score=float(result.get("language_fluency_score", 7.0)),
                personnel_allocation_valid=result.get("personnel_allocation_valid", True),
                logic_consistency_score=float(result.get("logic_consistency_score", 7.0)),
                issues=result.get("issues", []),
                score=float(result.get("score", 7.0)),
            )
        except Exception as e:
            return ComplianceResult(7.0, True, 7.0, [f"审核异常: {e}"], score=7.0)

    # ── 辅助方法 ──────────────────────────────────────────────────

    def _get_grade(self, score: float) -> str:
        t = self._thresholds
        if score >= t.get("excellent", 8.5):
            return "优秀"
        if score >= t.get("good", 7.0):
            return "良好"
        if score >= t.get("pass_", 5.0):
            return "一般"
        return "不合格"

    def _collect_high_risk(self, s: StructureResult, t: TechParamResult,
                           c: ComplianceResult) -> list[str]:
        items = []
        for sec in s.missing_sections:
            if any(kw in sec for kw in ["安全", "应急", "职责", "步骤"]):
                items.append(f"[结构] 缺少关键章节：{sec}")
        for p in t.params_found:
            if not p.get("compliant", True):
                items.append(
                    f"[参数] {p['name']}：文档值 {p.get('value','?')} ≠ 标准值 {p.get('standard_value','?')}"
                )
        for err in t.critical_errors:
            items.append(f"[严重] {err}")
        if not c.personnel_allocation_valid:
            items.append("[合规] 人员配备不满足要求")
        return items

    def _collect_suggestions(self, s: StructureResult, t: TechParamResult,
                              c: ComplianceResult) -> list[str]:
        sug = []
        if s.missing_sections:
            sug.append(f"补充缺失章节：{'、'.join(s.missing_sections)}")
        if t.outdated_standards:
            sug.append(f"更新过时标准引用：{'、'.join(t.outdated_standards)}")
        sug.extend(c.issues[:5])
        return sug

    def _gen_summary(self, doc, s, t, c, score, grade, high_risk) -> str:
        bad_params = sum(1 for p in t.params_found if not p.get("compliant", True))
        prompt = _SUMMARY_PROMPT.format(
            doc_name=doc.metadata.get("stem", ""),
            overall_score=score, grade=grade,
            structure_score=s.score, missing="、".join(s.missing_sections) or "无",
            tech_score=t.score, bad_params=bad_params,
            compliance_score=c.score, high_risk_count=len(high_risk),
        )
        try:
            return self.llm.chat([{"role": "user", "content": prompt}], max_tokens=300)
        except Exception:
            return f"综合评分 {score}/10（{grade}），共 {len(high_risk)} 个高风险项。"

    def _build_annotations(self, s: StructureResult, t: TechParamResult,
                            c: ComplianceResult) -> list[dict]:
        anns = []
        for sec in s.missing_sections:
            anns.append({"type": "missing_section", "keyword": sec,
                         "comment": f"审核意见：缺少必要章节【{sec}】，请补充"})
        for p in t.params_found:
            if not p.get("compliant", True):
                anns.append({"type": "tech_param", "keyword": str(p.get("value", "")),
                             "comment": (f"参数不合规：【{p['name']}】"
                                         f"当前值 {p.get('value')} → 应为 {p.get('standard_value')}")})
        for issue in c.issues[:5]:
            # 取 issue 前10字作为关键词匹配锚点
            anns.append({"type": "compliance", "keyword": issue[:10],
                         "comment": f"合规问题：{issue}"})
        return anns
