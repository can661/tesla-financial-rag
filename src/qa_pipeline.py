"""
Multi-hop QA pipeline for complex financial questions.

Architecture: Agent-style Plan → Retrieve → Extract → Compute → Answer

Key improvements:
- Query expansion: generates synonym queries for better BM25 recall
- Agent planning: classifies question type and plans retrieval strategy
- Structured data extraction: attempts to parse numbers from tables
- Table-prioritized retrieval for computation questions
- Document-aligned answer synthesis for table-text correlation
- Calculation chain for numerical questions
"""
import json
import re
from openai import OpenAI

from .config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    TOP_K_FINAL,
    TOP_K_RETRIEVAL,
)
from .retriever import get_retriever, HybridRetriever


SYSTEM_PROMPT = """You are a senior financial analyst specialized in Tesla's SEC filings (10-K and 10-Q).

Answer questions based on the retrieved context. Your analysis must be in Chinese (中文).

Critical rules:
1. Answer in Chinese ONLY — translate all English text from the context into Chinese.
2. Extract ALL relevant numbers, percentages, and dollar amounts from the context first, then answer.
3. Show step-by-step calculations when the question involves computation.
4. Cite sources using [filename] format for every claim.
5. For cross-year or cross-quarter comparisons, clearly state the periods being compared.
6. When the context contains partial data, answer with what you CAN determine, then note what is missing.
7. If the context is truly insufficient (contains NO relevant data at all), say "检索到的上下文未包含相关数据" — but ONLY after you have thoroughly examined all provided context.
8. For table data, extract and present the key figures in a structured way.
9. Quote relevant management discussion passages when discussing business conditions.
10. Be honest about limitations — but default to extracting maximum value from available context.
"""

PLAN_PROMPT = """分析以下特斯拉财务问题，制定检索策略。

问题: "{question}"

将问题分类为:
- numerical_computation: 需要提取数字并计算
- cross_year_comparison: 跨年数据对比
- table_text_correlation: 需要关联表格与管理层讨论
- temporal_trend: 询问随时间变化的趋势
- factual_lookup: 简单事实检索
- multi_document: 需要从多份文件中提取信息

输出JSON:
{{
    "question_types": ["类型1"],
    "sub_questions": ["子问题1"],
    "search_keywords": ["关键词1"],
    "numerical_metrics": ["指标1"],
    "time_periods": ["时间段1"],
    "table_priority": true/false,
    "plan_note": "用中文简述检索策略"
}}
"""

FINAL_ANSWER_PROMPT = """请用中文回答以下关于特斯拉财报的问题。全程使用中文。

【用户问题】
{question}

【检索到的上下文】
{context}

【回答指令】
1. 首先，仔细阅读上述所有上下文，提取与问题相关的所有数据（数字、百分比、金额、描述性文本）。
2. 然后，组织你的回答：
   - 如果问题涉及计算，逐步展示计算过程和公式。
   - 如果问题涉及跨年/跨季度对比，按时间线组织数据。
   - 如果上下文包含表格，提取关键行和数字。
3. 使用 [文件名] 格式标注每个数据点的来源。
4. 如果上下文中只有部分数据，先回答能回答的部分，再说明缺失了什么。
5. 用中文撰写完整答案。即使源文档是英文，也必须将内容翻译为中文表述。
6. 回答应该专业、精确、结构清晰。涉及趋势分析时，给出具体数字而不是泛泛而谈。
"""
# 为什么提示词这么长？LLM在Markdown表格中容易看错行列，明确要求"提取关键行和数字"
# 能显著提高数值型问题的准确率。要求"先回答能回答的部分"减少"数据不足"式的放弃回答。


class QAPipeline:
    """Multi-hop question answering pipeline with Agent-style planning."""

    def __init__(self, retriever: HybridRetriever | None = None):
        self.retriever = retriever or get_retriever()
        self.client = None
        if LLM_API_KEY:
            self.client = OpenAI(
                api_key=LLM_API_KEY,
                base_url=LLM_BASE_URL,
            )
        # Eagerly load the embedding model to avoid PyTorch+OpenAI threading
        # conflict when both are lazily initialized during the first query.
        self._warm_up_embedder()

    def _warm_up_embedder(self):
        """Pre-load the embedding model to prevent lazy-load threading conflicts.

        PyTorch must be limited to 1 thread BEFORE the first SentenceTransformer
        import, otherwise it conflicts with OpenAI's httpx threading and causes
        a segmentation fault on Windows.
        """
        try:
            # Set torch threads BEFORE any SentenceTransformer import
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except ImportError:
            pass
        except RuntimeError:
            pass  # Already set

        try:
            from .embedder import embed_single, get_backend_info
            info = get_backend_info()
            if info.get("backend") == "local":
                embed_single("warmup")
        except Exception:
            pass  # Non-fatal — model will load on first query

    def _llm_available(self) -> bool:
        return self.client is not None and bool(LLM_API_KEY)

    def _call_llm(self, messages: list[dict], temperature: float = LLM_TEMPERATURE,
                  max_tokens: int = LLM_MAX_TOKENS, retries: int = 3) -> str:
        """Call the LLM with exponential backoff retry on connection errors."""
        if not self._llm_available():
            return (
                "错误：未配置LLM API Key。"
                "请设置 LLM_API_KEY 环境变量以启用AI生成的答案。"
            )
        import time as _time
        last_error = None
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                last_error = e
                if attempt < retries - 1:
                    wait = 2 ** attempt  # 1s, 2s, 4s
                    print(f"LLM call failed (attempt {attempt+1}/{retries}): {e}. "
                          f"Retrying in {wait}s...")
                    _time.sleep(wait)
        return f"LLM调用错误 (重试{retries}次后仍然失败): {last_error}"

    def _generate_synonym_queries(self, question: str) -> list[str]:
        """Generate synonym/variant queries for better BM25 recall."""
        # 为什么需要同义词扩展？BM25是纯关键词匹配，搜"毛利率"找不到"gross margin"。
        # 这个词典是中文用户和英文SEC文件之间的桥梁，每个中文术语映射到所有英文变体。
        # Rule-based expansions for financial terms
        expansions = {
            # English financial terms
            "revenue": ["revenues", "total revenue", "total revenues", "sales"],
            "profit": ["profit", "profits", "gross profit", "net income", "earnings"],
            "margin": ["margin", "margins", "gross margin", "profit margin"],
            "r&d": ["r&d", "research and development", "R&D expense", "research and development expense"],
            "cfo": ["CFO", "cash from operations", "operating cash flow", "cash flow from operating activities"],
            "fcf": ["free cash flow", "FCF", "free cash"],
            "capex": ["capex", "capital expenditure", "capital expenditures", "CapEx"],
            "delivery": ["delivery", "deliveries", "production", "produced"],
            "supply chain": ["supply chain", "supply constraints", "supply challenges", "logistics constraints"],
            # Chinese -> English financial term mappings
            "研发": ["研发", "R&D", "research and development", "研发费用", "R&D expense"],
            "毛利率": ["毛利率", "gross margin", "automotive gross margin", "gross profit margin"],
            "营收": ["营收", "revenue", "total revenue", "revenues", "total revenues"],
            "自由现金流": ["自由现金流", "free cash flow", "FCF", "free cash"],
            "现金流": ["现金流", "cash flow", "free cash flow", "FCF"],
            "供应链": ["供应链", "supply chain", "supply constraints", "supply challenges", "logistics constraints"],
            "中国市场": ["中国市场", "China market", "China risk", "Chinese market", "China regulatory"],
            "中国": ["中国", "China", "Chinese", "PRC"],
            "产能": ["产能", "production capacity", "capacity", "production constraints", "factory capacity"],
            "产能瓶颈": ["产能瓶颈", "production bottleneck", "capacity constraint", "production limitation", "capacity limitation"],
            "资本支出": ["资本支出", "capital expenditure", "CapEx", "capital expenditures"],
            "现金": ["现金", "cash", "cash equivalents", "cash and cash equivalents"],
            "现金等价物": ["现金等价物", "cash equivalents", "cash and cash equivalents"],
            "交付量": ["交付量", "deliveries", "vehicle deliveries", "production and deliveries", "units delivered"],
            "能源存储": ["能源存储", "energy storage", "energy storage deployments", "MWh", "GWh"],
            "风险": ["风险", "risk", "risks", "risk factors"],
            "市场风险": ["市场风险", "market risk", "market risks"],
            "管理层讨论": ["管理层讨论", "Management Discussion", "MD&A", "Management's Discussion and Analysis"],
            "利润": ["利润", "profit", "margin", "net income", "earnings", "gross profit"],
        }

        queries = [question]
        lower_q = question.lower()
        for key, variants in expansions.items():
            if key in lower_q:
                for v in variants:
                    # Replace only first occurrence to avoid mangling
                    alt = question.replace(key, v, 1) if key in question else question
                    if alt != question and alt not in queries:
                        queries.append(alt)
                if len(queries) >= 5:
                    break

        return queries[:6]

    def _plan_retrieval(self, question: str) -> dict:
        """Use LLM to plan the retrieval strategy for a complex question."""
        if not self._llm_available():
            return {
                "question_types": ["factual_lookup"],
                "sub_questions": [question],
                "search_keywords": [],
                "numerical_metrics": [],
                "time_periods": [],
                "table_priority": False,
                "plan_note": "LLM unavailable, using direct retrieval.",
            }

        messages = [
            {"role": "system", "content": "你为财务问题制定检索策略。只输出有效的JSON。"},
            {"role": "user", "content": PLAN_PROMPT.format(question=question)},
        ]
        raw = self._call_llm(messages, temperature=0.0)
        try:
            plan = json.loads(raw)
        except json.JSONDecodeError:
            # Try to extract JSON from the response
            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                try:
                    plan = json.loads(m.group())
                except json.JSONDecodeError:
                    plan = {}
            else:
                plan = {}

        return {
            "question_types": plan.get("question_types", ["factual_lookup"]),
            "sub_questions": plan.get("sub_questions", [question]),
            "search_keywords": plan.get("search_keywords", []),
            "numerical_metrics": plan.get("numerical_metrics", []),
            "time_periods": plan.get("time_periods", []),
            "table_priority": plan.get("table_priority", False),
            "plan_note": plan.get("plan_note", ""),
        }

    def _deduplicate_chunks(self, chunks: list[dict]) -> list[dict]:
        """Remove duplicate chunks by ID."""
        seen = set()
        unique = []
        for c in chunks:
            if c["id"] not in seen:
                seen.add(c["id"])
                unique.append(c)
        return unique

    # ------------------------------------------------------------------
    # Shared helpers used by both answer() and answer_multi_hop()
    # ------------------------------------------------------------------

    def _build_context(self, chunks: list[dict], max_chunks: int = TOP_K_FINAL) -> str:
        """Build formatted context string from chunks, grouping tables separately."""
        texts = []
        tables = []

        for c in chunks[:max_chunks * 2]:  # Oversample
            meta = c.get("metadata", {})
            src = f"[{meta.get('filename', '?')}, {meta.get('section', '?')}]"
            if c.get("chunk_type") == "table":
                tables.append(f"--- 表格 {src} ---\n{c['content']}")
            else:
                texts.append(f"--- 来源 {src} ---\n{c['content']}")

        # Prioritize: show tables first (for numerical questions), then text
        combined = tables[:max_chunks] + texts[:max_chunks]
        return "\n\n".join(combined[:max_chunks])

    def _build_sources(self, chunks: list[dict],
                       include_chunk_type: bool = False) -> list[dict]:
        """Build the sources list from retrieved chunks."""
        sources = []
        for r in chunks[:TOP_K_FINAL]:
            src = {
                "id": r["id"],
                "filename": r["metadata"].get("filename", ""),
                "section": r["metadata"].get("section", ""),
                "score": round(r["score"], 4),
            }
            if include_chunk_type:
                src["chunk_type"] = r.get("chunk_type", "text")
            else:
                src["source"] = r.get("source", "unknown")
            sources.append(src)
        return sources

    def _build_debug_chunks(self, chunks: list[dict],
                            include_type: bool = False) -> list[dict]:
        """Build the debug retrieved_chunks list."""
        result = []
        for r in chunks[:TOP_K_FINAL * 2]:
            entry = {
                "id": r["id"],
                "content": r["content"][:300],
                "score": r["score"],
            }
            if include_type:
                entry["type"] = r.get("chunk_type", "text")
            result.append(entry)
        return result

    def _generate_final_answer(self, question: str, chunks: list[dict],
                                extracted: str = "") -> str:
        """Build context + extracted numbers, then call LLM or fallback."""
        context = self._build_context(chunks)
        if extracted:
            context = f"--- 提取的数值数据 ---\n{extracted}\n\n{context}"

        if self._llm_available():
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": FINAL_ANSWER_PROMPT.format(
                    question=question, context=context)},
            ]
            return self._call_llm(messages)
        else:
            return self._build_no_llm_response(question, chunks[:TOP_K_FINAL])

    def _attempt_numerical_extraction(self, chunks: list[dict]) -> str:
        """
        Try to extract structured numerical data from table chunks.
        Returns a text summary of extracted numbers.
        """
        # 为什么要在LLM生成前预提取数字？LLM直接读长Markdown表格容易看错行列。
        # 正则预提取$金额和百分比→作为结构化摘要附在上下文前→LLM引用更准确
        table_chunks = [c for c in chunks if c.get("chunk_type") == "table"]
        if not table_chunks:
            return ""

        extractions = []
        for tc in table_chunks[:5]:
            content = tc["content"]
            meta = tc.get("metadata", {})

            # Extract dollar amounts and percentages
            dollar_pattern = r"\$\s*[\d,]+(?:\.\d+)?\s*(?:million|billion|thousand|M|B|K)?"
            amounts = re.findall(dollar_pattern, content, re.IGNORECASE)

            pct_pattern = r"[\d.]+%"
            percentages = re.findall(pct_pattern, content)

            if amounts or percentages:
                summary = f"[{meta.get('filename', '?')}] 表格 ({meta.get('section', '?')}): "
                if amounts:
                    summary += f"金额: {', '.join(amounts[:10])}. "
                if percentages:
                    summary += f"百分比: {', '.join(percentages[:5])}."
                extractions.append(summary)

        return "\n".join(extractions) if extractions else ""

    def answer(self, question: str, filing_type: str | None = None,
               year: int | None = None, debug: bool = False) -> dict:
        """
        Answer a question using enhanced single-step retrieve-then-answer.

        Returns:
            {
                "question": str,
                "answer": str,
                "sources": list[dict],
                "retrieved_chunks": list[dict],  # only if debug=True
                "extracted_numbers": str,        # structured number extraction
            }
        """
        # Generate synonym queries for better recall
        queries = self._generate_synonym_queries(question)

        # Retrieve for each query variant and merge
        all_results = []
        for q in queries:
            results = self.retriever.search_with_metadata_filter(
                q, filing_type=filing_type, year=year, top_k=TOP_K_RETRIEVAL,
            )
            all_results.extend(results)

        all_results = self._deduplicate_chunks(all_results)
        all_results.sort(key=lambda x: x["score"], reverse=True)

        if not all_results:
            return {
                "question": question,
                "answer": "未找到相关文档。",
                "sources": [],
                "retrieved_chunks": [],
                "extracted_numbers": "",
            }

        # Try numerical extraction
        extracted = self._attempt_numerical_extraction(all_results)

        # Build context (tables prioritized for numerical questions)
        is_numerical = bool(re.search(r"(?:计算|sum|总计|total|average|max|min|highest|compare|增长|变化|%)",
                              question, re.IGNORECASE))
        if is_numerical:
            all_results.sort(key=lambda x: (0 if x.get("chunk_type") == "table" else 1, -x["score"]))

        answer = self._generate_final_answer(question, all_results, extracted)

        out = {
            "question": question,
            "answer": answer,
            "sources": self._build_sources(all_results),
            "extracted_numbers": extracted,
        }
        if debug:
            out["retrieved_chunks"] = self._build_debug_chunks(all_results)
        return out

    def _build_no_llm_response(self, question: str, chunks: list[dict]) -> str:
        """Build a response without LLM (just show retrieved data)."""
        parts = [
            "**检索到的相关信息**（未配置LLM）:\n",
            f"查询: _{question}_\n",
            "以下段落可能包含答案:\n",
        ]
        for i, c in enumerate(chunks):
            meta = c.get("metadata", {})
            parts.append(
                f"**[{i+1}] {meta.get('filename', '?')}** "
                f"({meta.get('section', '?')}, {meta.get('chunk_type', '?')}):\n"
                f"> {c['content'][:300]}...\n"
            )
        parts.append("\n_请设置 LLM_API_KEY 以启用AI生成的答案。_")
        return "\n".join(parts)

    def answer_multi_hop(self, question: str, filing_type: str | None = None,
                         year: int | None = None, debug: bool = False) -> dict:
        """
        Multi-hop reasoning with Agent planning:
        1. Plan: classify question and create retrieval strategy
        2. Retrieve: execute planned searches (table-prioritized if needed)
        3. Extract: structured numerical extraction from tables
        4. Compute/Answer: generate final answer with reasoning steps
        """
        # 为什么需要Agent规划？用户一句话可能包含2-3个子问题：
        # "哪份季报提到供应链挑战 + 该季度营收环比如何"
        # LLM先拆问题→再分别检索→最后合并答案，模拟人类分析师的工作流
        reasoning_steps = []

        # Step 1: Agent planning
        reasoning_steps.append("步骤1: 分析问题并制定检索计划...")
        plan = self._plan_retrieval(question)
        reasoning_steps.append(f"计划: {plan.get('plan_note', '直接检索')}")
        reasoning_steps.append(f"类型: {plan['question_types']}")
        reasoning_steps.append(f"子问题: {plan['sub_questions']}")

        # Step 2: Multi-query retrieval
        reasoning_steps.append("步骤2: 执行多查询检索...")

        # Build search queries from plan
        search_queries = plan.get("sub_questions", [question])
        if not search_queries:
            search_queries = [question]

        # Add keyword queries
        for kw in plan.get("search_keywords", []):
            if kw not in search_queries:
                search_queries.append(kw)

        # Also include synonym queries
        for sq in list(search_queries):
            variants = self._generate_synonym_queries(sq)
            for v in variants:
                if v not in search_queries:
                    search_queries.append(v)

        seen_ids = set()
        all_chunks = []
        for sq in search_queries[:6]:  # Limit to avoid explosion
            chunks = self.retriever.search_with_metadata_filter(
                sq, filing_type=filing_type, year=year, top_k=TOP_K_RETRIEVAL // 2,
            )
            for c in chunks:
                if c["id"] not in seen_ids:
                    seen_ids.add(c["id"])
                    all_chunks.append(c)

        all_chunks.sort(key=lambda x: x["score"], reverse=True)

        # If table_priority, re-sort to put tables first
        if plan.get("table_priority"):
            all_chunks.sort(key=lambda x: (0 if x.get("chunk_type") == "table" else 1, -x["score"]))
            reasoning_steps.append("表格优先模式：财务表格排在检索结果前列。")

        reasoning_steps.append(f"检索到 {len(all_chunks)} 个唯一文档块。")

        if not all_chunks:
            return {
                "question": question,
                "answer": "未找到相关文档。",
                "sources": [],
                "sub_questions": plan.get("sub_questions", []),
                "reasoning_steps": reasoning_steps,
                "plan": plan,
            }

        # Step 3: Structured extraction
        reasoning_steps.append("步骤3: 提取结构化数值数据...")
        extracted = self._attempt_numerical_extraction(all_chunks)
        if extracted:
            reasoning_steps.append(f"从{len([c for c in all_chunks if c.get('chunk_type') == 'table'])}个表格中提取了数值。")

        # Step 4: Build context and generate answer
        reasoning_steps.append("步骤4: 生成最终答案...")
        final_answer = self._generate_final_answer(question, all_chunks, extracted)

        out = {
            "question": question,
            "answer": final_answer,
            "sources": self._build_sources(all_chunks, include_chunk_type=True),
            "sub_questions": plan.get("sub_questions", []),
            "reasoning_steps": reasoning_steps,
            "plan": plan,
            "extracted_numbers": extracted,
        }
        if debug:
            out["retrieved_chunks"] = self._build_debug_chunks(all_chunks, include_type=True)
        return out


# Global singleton
_pipeline: QAPipeline | None = None


def get_pipeline() -> QAPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = QAPipeline()
    return _pipeline
