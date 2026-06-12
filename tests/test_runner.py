"""
Comprehensive test runner for evaluating the Tesla Financial QA system.

Tests cover 5 capability dimensions:
1. Cross-year text comparison
2. Multi-quarter numerical aggregation
3. Table-text association
4. Temporal trend analysis
5. Specific term cross-year analysis

Runs all test questions and produces a detailed evaluation report.
"""
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.qa_pipeline import get_pipeline
from src.vector_store import get_collection_stats
from src.embedder import get_backend_info

# Test questions — 5+ truly complex questions spanning multiple capabilities
TEST_QUESTIONS = [
    # === 1. Cross-year text comparison ===
    {
        "id": "Q1",
        "question": "对比2021年10-K和2023年10-K中关于'中国市场风险'的描述，主要变化是什么？",
        "capability": "cross_year_text_comparison",
        "expected_elements": ["China", "中国", "risk", "regulatory", "market"],
        "difficulty": "hard",
        "filing_filter": "10-K",
    },
    # === 2. Multi-quarter aggregation + cross-year computation ===
    {
        "id": "Q2",
        "question": "计算2022年四个季度研发费用（R&D expense）的总和，并与2021年全年研发费用对比，变化百分比是多少？",
        "capability": "multi_quarter_aggregation",
        "expected_elements": ["R&D", "research", "development", "2022", "2021"],
        "difficulty": "hard",
    },
    # === 3. Table-text correlation ===
    {
        "id": "Q3",
        "question": "找到汽车毛利率（Automotive Gross Margin）最低的季度，并提取该季度'管理层讨论与分析'部分中对利润率下降原因的关键描述。",
        "capability": "table_text_correlation",
        "expected_elements": ["gross margin", "automotive", "Management", "MD&A"],
        "difficulty": "hard",
    },
    # === 4. Temporal trend + event location ===
    {
        "id": "Q4",
        "question": "描述从2021年到2023年，特斯拉的自由现金流（Free Cash Flow）在每个季度是如何波动的？哪份文件首次提到了某个特定工厂的产能瓶颈？",
        "capability": "temporal_trend_with_event",
        "expected_elements": ["free cash flow", "FCF", "capacity", "production", "factory"],
        "difficulty": "hard",
    },
    # === 5. Text-to-table linking ===
    {
        "id": "Q5",
        "question": "2022年哪份季报提到了'供应链挑战'（supply chain challenges），该季度的营收（Revenue）环比变化如何？",
        "capability": "text_to_table_linking",
        "expected_elements": ["supply chain", "revenue", "2022"],
        "difficulty": "hard",
    },
    # === 6. Long-range growth computation ===
    {
        "id": "Q6",
        "question": "2021年Q1到2023年Q4期间，特斯拉的能源存储部署（Energy Storage deployments）增长了多少倍？请给出具体的MWh或GWh数据。",
        "capability": "long_range_growth",
        "expected_elements": ["energy storage", "MWh", "GWh", "deployment"],
        "difficulty": "medium",
    },
    # === 7. Latest value + historical comparison ===
    {
        "id": "Q7",
        "question": "截至最新可用财报，特斯拉的现金及现金等价物（Cash and Cash Equivalents）余额是多少？与2021年末相比变化百分比如何？",
        "capability": "latest_value_with_historical",
        "expected_elements": ["cash", "cash equivalents", "balance sheet", "2021"],
        "difficulty": "medium",
    },
    # === 8. Specific term cross-year analysis ===
    {
        "id": "Q8",
        "question": "2022年和2023年，特斯拉的资本支出（Capital Expenditures）主要用于哪些方面？请按年份和用途分类列出，并给出具体金额。",
        "capability": "specific_term_cross_year",
        "expected_elements": ["capital expenditure", "CapEx", "2022", "2023"],
        "difficulty": "medium",
    },
]


def evaluate_answer(answer: str, question: dict) -> dict:
    """
    Evaluate the quality of an answer against expected elements.
    
    Returns:
        {
            "status": "success" | "partial" | "failure",
            "score": 0.0-1.0,
            "matched_elements": [...],
            "missing_elements": [...],
            "notes": str,
        }
    """
    answer_lower = answer.lower()
    expected = question.get("expected_elements", [])
    
    matched = []
    missing = []
    for elem in expected:
        if elem.lower() in answer_lower:
            matched.append(elem)
        else:
            missing.append(elem)
    
    match_ratio = len(matched) / len(expected) if expected else 1.0
    
    # Check for common failure patterns
    no_data_phrases = [
        "does not contain enough information",
        "no relevant documents",
        "no relevant information",
        "insufficient",
        "无法",
        "没有找到",
        "未能",
        "error",
    ]
    
    has_no_data = any(p in answer_lower for p in no_data_phrases)
    
    # Determine status
    if match_ratio >= 0.8 and not has_no_data:
        status = "success"
    elif match_ratio >= 0.4 and not has_no_data:
        status = "partial"
    elif match_ratio >= 0.8 and has_no_data:
        status = "partial"  # Matched keywords but system said no data
    else:
        status = "failure"
    
    notes = ""
    if has_no_data:
        notes += "Insufficient data in retrieval. "
    if missing:
        notes += f"Missing elements: {missing}. "
    if len(answer) < 100:
        notes += "Answer is very short (possibly incomplete). "
    
    return {
        "status": status,
        "score": round(match_ratio, 2),
        "matched_elements": matched,
        "missing_elements": missing,
        "notes": notes.strip(),
    }


def run_all_tests(use_multi_hop: bool = True, debug: bool = False) -> list[dict]:
    """
    Run all test questions through the QA pipeline and return results.
    """
    print("=" * 70)
    print("TESLA FINANCIAL QA — COMPREHENSIVE TEST RUN")
    print("=" * 70)
    
    # System info
    stats = get_collection_stats()
    backend = get_backend_info()
    print(f"\nSystem Status:")
    print(f"  Vector DB: {stats.get('total_chunks', 'N/A')} chunks")
    print(f"  Embedding: {backend.get('backend', 'N/A')} ({backend.get('model', 'N/A')})")
    print(f"  Multi-hop: {'Enabled' if use_multi_hop else 'Disabled'}")
    
    pipeline = get_pipeline()
    
    results = []
    for i, q in enumerate(TEST_QUESTIONS):
        print(f"\n{'='*70}")
        print(f"[{q['id']}] {q['capability']} (difficulty: {q['difficulty']})")
        print(f"Q: {q['question']}")
        
        filing_filter = q.get("filing_filter")
        
        start = time.time()
        if use_multi_hop:
            result = pipeline.answer_multi_hop(
                q["question"], filing_type=filing_filter, debug=debug,
            )
        else:
            result = pipeline.answer(
                q["question"], filing_type=filing_filter, debug=debug,
            )
        elapsed = time.time() - start
        
        answer = result.get("answer", "No answer generated.")
        sources = result.get("sources", [])
        
        # Evaluate
        evaluation = evaluate_answer(answer, q)
        
        print(f"Status: {evaluation['status'].upper()}")
        print(f"Score: {evaluation['score']}")
        print(f"Sources: {len(sources)} retrieved")
        print(f"Time: {elapsed:.1f}s")
        print(f"Answer preview: {answer[:200].encode('utf-8', errors='replace').decode('utf-8')}...")
        if evaluation["notes"]:
            print(f"Notes: {evaluation['notes']}")
        
        results.append({
            "test_id": q["id"],
            "capability": q["capability"],
            "difficulty": q["difficulty"],
            "question": q["question"],
            "answer": answer,
            "evaluation": evaluation,
            "sources": sources[:5],
            "elapsed_seconds": round(elapsed, 2),
            "sub_questions": result.get("sub_questions", []),
            "extracted_numbers": result.get("extracted_numbers", ""),
        })
    
    return results


def generate_summary_table(results: list[dict]) -> str:
    """Generate a markdown summary table of test results."""
    lines = [
        "| ID | 问题摘要 | 能力维度 | 状态 | 得分 | 来源数 | 耗时 |",
        "|----|---------|---------|------|------|--------|------|",
    ]
    
    status_map = {
        "success": "[OK] Success",
        "partial": "[~] Partial",
        "failure": "[X] Failure",
    }
    
    for r in results:
        q_short = r["question"][:40] + "..." if len(r["question"]) > 40 else r["question"]
        status = status_map.get(r["evaluation"]["status"], r["evaluation"]["status"])
        lines.append(
            f"| {r['test_id']} | {q_short} | {r['capability']} | "
            f"{status} | {r['evaluation']['score']} | {len(r['sources'])} | "
            f"{r['elapsed_seconds']}s |"
        )
    
    return "\n".join(lines)


def save_results(results: list[dict], filepath: str | Path):
    """Save test results to JSON."""
    filepath = Path(filepath)
    filepath.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nResults saved to {filepath}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Tesla QA test suite")
    parser.add_argument("--no-multi-hop", action="store_true", help="Disable multi-hop reasoning")
    parser.add_argument("--debug", action="store_true", help="Show debug info")
    parser.add_argument("--save", type=str, default="test_results.json", help="Save results to file")
    args = parser.parse_args()
    
    results = run_all_tests(
        use_multi_hop=not args.no_multi_hop,
        debug=args.debug,
    )
    
    # Print summary
    print("\n" + "=" * 70)
    print("TEST RESULTS SUMMARY")
    print("=" * 70)
    print(generate_summary_table(results))
    
    # Stats
    success = sum(1 for r in results if r["evaluation"]["status"] == "success")
    partial = sum(1 for r in results if r["evaluation"]["status"] == "partial")
    failure = sum(1 for r in results if r["evaluation"]["status"] == "failure")
    print(f"\nSuccess: {success}, Partial: {partial}, Failure: {failure}")
    print(f"Success rate: {success/len(results)*100:.0f}%")
    
    save_results(results, args.save)
