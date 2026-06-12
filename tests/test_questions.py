"""
Complex test question set for evaluating the Tesla Financial QA system.

Each question is designed to test specific capabilities:
- Multi-document retrieval
- Numerical computation
- Text-table association
- Temporal reasoning
- Cross-filing comparison
"""

TEST_QUESTIONS = [
    # === Multi-document / Cross-year ===
    {
        "id": "T1",
        "question": "对比2021年10-K和2023年10-K中关于'中国市场风险'的描述，主要变化是什么？",
        "capability": "cross_year_text_comparison",
        "expected_hits": ["China", "market risk", "regulatory"],
        "difficulty": "hard",
    },
    {
        "id": "T2",
        "question": "比较2021年到2023年，特斯拉每年的总营收增长趋势如何？请给出具体的同比增速。",
        "capability": "cross_year_numerical",
        "expected_hits": ["total revenue", "2021", "2022", "2023"],
        "difficulty": "hard",
    },

    # === Numerical computation ===
    {
        "id": "T3",
        "question": "计算2022年四个季度研发费用（R&D expense）的总和，并与2021年全年研发费用对比，变化百分比是多少？",
        "capability": "multi_quarter_aggregation",
        "expected_hits": ["R&D", "research and development", "2022 Q", "2021"],
        "difficulty": "hard",
    },
    {
        "id": "T4",
        "question": "2023年哪个季度的自由现金流（Free Cash Flow）最高？该季度的汽车交付量是多少？",
        "capability": "numerical_comparison_with_text",
        "expected_hits": ["free cash flow", "deliveries", "2023 Q"],
        "difficulty": "medium",
    },

    # === Text-table association ===
    {
        "id": "T5",
        "question": "找到汽车毛利率（Automotive Gross Margin）最低的季度，并提取该季度'管理层讨论与分析'部分中对利润率下降原因的关键描述。",
        "capability": "table_text_correlation",
        "expected_hits": ["automotive gross margin", "gross profit", "Management's Discussion"],
        "difficulty": "hard",
    },
    {
        "id": "T6",
        "question": "2022年哪份季报提到了'供应链挑战'（supply chain challenges），该季度的营收环比变化如何？",
        "capability": "text_to_table_linking",
        "expected_hits": ["supply chain", "revenue", "2022 Q"],
        "difficulty": "medium",
    },

    # === Temporal / implicit ordering ===
    {
        "id": "T7",
        "question": "描述从2021年到2023年，特斯拉的自由现金流在每个季度是如何波动的？哪份文件首次提到了某个特定工厂的产能瓶颈？",
        "capability": "temporal_trend_with_event",
        "expected_hits": ["free cash flow", "production capacity", "factory", "bottleneck"],
        "difficulty": "hard",
    },
    {
        "id": "T8",
        "question": "2021年Q1到2023年Q4期间，特斯拉的能源存储部署（Energy Storage deployments）增长了多少倍？",
        "capability": "long_range_growth",
        "expected_hits": ["energy storage", "deployments", "MWh", "GWh"],
        "difficulty": "medium",
    },

    # === 2024-2025 filings (if available) ===
    {
        "id": "T9",
        "question": "截至最新的可用财报，特斯拉的现金及现金等价物（Cash and Cash Equivalents）余额是多少？与2021年末相比变化如何？",
        "capability": "latest_value_with_historical_comparison",
        "expected_hits": ["cash and cash equivalents", "balance sheet"],
        "difficulty": "medium",
    },

    # === Specific financial term precision ===
    {
        "id": "T10",
        "question": "2022年和2023年，特斯拉的资本支出（Capital Expenditures）主要用于哪些方面？请按年份和用途分类列出。",
        "capability": "specific_term_cross_year",
        "expected_hits": ["capital expenditure", "CapEx", "2022", "2023"],
        "difficulty": "medium",
    },
]


def get_test_questions() -> list[dict]:
    """Return all test questions."""
    return TEST_QUESTIONS


def get_questions_by_capability(capability: str) -> list[dict]:
    """Filter test questions by capability."""
    return [q for q in TEST_QUESTIONS if q["capability"] == capability]


def print_test_summary():
    """Print a summary of the test set."""
    print(f"Test Set Summary: {len(TEST_QUESTIONS)} questions")
    capabilities = {}
    for q in TEST_QUESTIONS:
        cap = q["capability"]
        capabilities[cap] = capabilities.get(cap, 0) + 1
    for cap, count in capabilities.items():
        print(f"  {cap}: {count} questions")


if __name__ == "__main__":
    print_test_summary()
