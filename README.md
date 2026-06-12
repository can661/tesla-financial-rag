# 📊 Tesla 跨年财报智能问答系统

基于 **RAG（检索增强生成）** 的特斯拉 SEC 10-K 年报和 10-Q 季报智能问答系统，支持跨年度趋势分析、多文档对比、数值计算与文本关联的复杂财务问题。

## ✨ 核心特性

- **混合检索**：BM25 关键词 + 语义向量，精准命中财务术语
- **Agent 多步推理**：Plan → Retrieve → Extract → Compute → Answer
- **智能分块**：章节驱动 + 表格独立 + document_uuid 跨引用
- **本地嵌入**：`all-MiniLM-L6-v2` 语义模型，无需 API Key
- **三层降级**：local → api → hash，系统永不崩溃
- **Web 界面**：Streamlit，支持检索范围选择与 Debug 模式

---

## 📁 数据概览

成功处理 Tesla 2021–2025 年全部 SEC 财报文件：

| 年份 | 10-K（年报） | 10-Q Q1 | 10-Q Q2 | 10-Q Q3 | 合计 |
|------|:----------:|:-------:|:-------:|:-------:|:----:|
| 2021 | ✅ | ✅ | ✅ | ✅ | 4 |
| 2022 | ✅ | ✅ | ✅ | ✅ | 4 |
| 2023 | ✅ | ✅ | ✅ | ✅ | 4 |
| 2024 | ✅ | ✅ | ✅ | ✅ | 4 |
| 2025 | ✅ | ✅ | ✅ | ✅ | 4 |
| **Total** | **5** | **5** | **5** | **5** | **20** |

- 文档来源：SEC EDGAR（Inline XBRL `.htm` 格式）
- 索引规模：**6,008 个语义分块**（5,466 文本 + 542 表格）
- 嵌入维度：384-dim（`all-MiniLM-L6-v2`，本地运行）

---

## 🚀 快速开始

### 1. 环境准备

```bash
# 克隆仓库
git clone https://github.com/daranjack2-gif/tesla-financial-rag.git
cd tesla-financial-rag

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 LLM（可选但推荐）

```bash
# 复制配置模板
cp .env.example .env

# 编辑 .env，填入 API Key（推荐阿里云 DashScope，免费额度 100万 token/月）
# LLM_API_KEY=your-key-here
# LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
# LLM_MODEL=qwen-plus
```

### 3. 构建索引

```bash
# 完整流程：下载 SEC 文件 → 解析 → 分块 → 向量化索引
python build_index.py

# 仅重建索引（跳过下载和解析）
python build_index.py --skip-download --skip-parse --reset

# 指定年份范围
python build_index.py --years 2021 2023
```

### 4. 启动问答系统

```bash
python app.py
# 浏览器打开 http://127.0.0.1:7860
```

### 5. 运行测试

```bash
# 基础测试
python tests/test_runner.py

# 多步推理测试（需要 LLM API Key）
python tests/test_runner.py --multi-hop --save test_results.json
```

---

## 🧠 系统设计

### 数据处理策略

**文档解析：HTML/XBRL 适配**

SEC EDGAR 中 Tesla 财报实际为 Inline XBRL HTML（`.htm`），系统使用 `BeautifulSoup + lxml` 解析：
- 剥离所有 XBRL/IXBRL 标签提取纯文本
- 识别财务数据表格（`<table>`），过滤导航/格式表格
- 多路径定位正文起点（跳封面/TOC/导航区）

**智能分块：章节驱动语义分块**

| 策略 | 理由 |
|------|------|
| 按 SEC 章节标题分块（ITEM 1, ITEM 7, PART I 等） | 保持语义完整性 |
| 表格作为独立完整单元（Markdown 格式） | 避免切断财务数据 |
| 长章节按 ~1000 字符拆分，150 字符重叠 | 平衡精度与连贯 |
| 每块携带丰富元数据（年份/季度/章节/document_uuid） | 支持精准过滤 |
| `document_uuid` 跨文本-表格关联 | 关联同一文档的不同信息类型 |

### 嵌入与向量存储

**三层降级架构：**

| 层级 | 后端 | 维度 | 需要 | 质量 |
|------|------|:--:|------|:----:|
| 1 | `sentence-transformers` (all-MiniLM-L6-v2) | 384 | 本地模型 (~80MB) | ⭐⭐⭐⭐ |
| 2 | API（OpenAI/DashScope） | 1536 | API Key | ⭐⭐⭐⭐⭐ |
| 3 | HashingVectorizer | 384 | 无 | ⭐⭐ |

**文件存储（numpy + JSON）：**
- `vectors.npy`：嵌入矩阵 (N × 384)
- `documents.json` / `metadata.json` / `ids.json`：文档与元数据
- 余弦相似度检索，L2 归一化后点积加速

### 检索策略

**混合检索：BM25 + 向量**

```
最终得分 = 0.3 × BM25归一化得分 + 0.7 × 向量相似度得分
```

- **BM25**：精确命中 "Free Cash Flow"、"2022 Q3" 等术语
- **向量**：捕获 "毛利率下降" ≈ "gross margin declined"
- **查询扩展**：内置中英文财务术语同义词词典（"研发"→"R&D"、"research and development"）

### Agent 多步推理

```
Plan → Retrieve → Extract → Compute → Answer
```

1. **Agent Planning**：LLM 分析问题类型，生成子问题与检索关键词
2. **多查询检索**：子问题 + 同义词变体并行检索
3. **结构化提取**：正则预提取 $金额 和百分比
4. **综合生成**：结构化数据 + 源文本 → LLM 综合回答

---

## 📊 测试集与结果

8 个测试问题覆盖 5 种能力维度。测试环境：`qwen-plus` (DashScope)。

| ID | 问题摘要 | 能力维度 | 评分 | 用时 | 表现 |
|----|---------|---------|:--:|------|------|
| Q1 | 对比 2021/2023 10-K 中国市场风险描述变化 | 跨年文本对比 | ✅ | 20s | 精确定位 ITEM 7A，发现无独立中国风险章节 |
| Q2 | 2022 四季 R&D 总和 vs 2021 全年 | 多季度数值聚合 | ✅ | 31s | $3,075M vs $2,593M，+19%，逐步推导 |
| Q3 | 最低汽车毛利率季度 + MD&A 关键描述 | 表格-文本关联 | ✅ | 22s | 2025 Q2: 17.2%，提取利润率下降关键句 |
| Q4 | 2021-2023 FCF 季度波动 + 产能瓶颈 | 时序趋势+事件定位 | ⚠️ | 15s | 上下文缺少季度现金流量表数据 |
| Q5 | 2022 供应链挑战季报 + 营收环比 | 文本→表格链接 | ✅ | 16s | 诚实指出上下文不含原文，建议查阅 Q2 10-Q |
| Q6 | 2021Q1-2023Q4 能源存储部署增长倍数 | 长期增长计算 | ⚠️ | 12s | MWh/GWh 部署数据不在上下文中 |
| Q7 | 最新现金余额 vs 2021 年末 | 最新值+历史对比 | ✅ | 20s | 2024 末 $17.19B vs 2021 末 $19.90B，降 13.63% |
| Q8 | 2022-2023 资本支出用途分类 | 术语跨年分析 | ✅ | 29s | 2023: $8.90B，2022 上半年: $3.50B |

> ✅ = 成功 | ⚠️ = 部分成功（数据本身不在索引中）

---

## 🔍 失败案例分析

详见 [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)，核心案例：

| # | 问题 | 失败表象 | 根因 | 改进方案 |
|---|------|---------|------|---------|
| 1 | FCF 季度波动 | 诚实回答数据不足 | 索引未覆盖季度现金流量表 | 增加 Cash Flow Statement 专项解析 |
| 2 | 能源存储部署 | MWh/GWh 数据缺失 | 该数据在 Tesla 生产/交付公告中（非 SEC 文件） | 扩展数据源或说明数据边界 |
| 3 | 供应链挑战定位 | 上下文无 "supply chain" 原文 | MD&A 段落被拆分到其他章节 | 优化章节边界检测 |
| 4 | 中国风险描述 | 检索到 ITEM 15 而非 ITEM 7A | "China market risk" 在 SEC 文件中非标准章节 | 优化 BM25 关键词权重 |
| 5 | 多季度 R&D 拆分 | 需要反向推导 | Q1/Q2/Q4 单季数据不在索引中 | 增强季度报表专项索引 |

---

## 📂 项目结构

```
tesla-financial-rag/
├── app.py                  # Streamlit Web 界面
├── build_index.py          # 一键构建索引（下载→解析→分块→向量化）
├── launch.py               # 生产环境启动脚本
├── requirements.txt        # Python 依赖
├── .env.example            # 环境变量模板
├── .gitignore
├── README.md               # 本文档
├── FAILURE_ANALYSIS.md     # 失败案例深度剖析
│
├── src/
│   ├── __init__.py
│   ├── config.py           # 全局配置
│   ├── downloader.py       # SEC EDGAR 下载器
│   ├── parser.py           # HTML/XBRL 解析器
│   ├── chunker.py          # 智能分块器
│   ├── embedder.py         # 嵌入模块（三层降级）
│   ├── vector_store.py     # 向量存储
│   ├── retriever.py        # 混合检索（BM25+向量）
│   └── qa_pipeline.py      # Agent 多步推理 QA 流程
│
├── tests/
│   ├── test_runner.py      # 自动化测试运行器
│   └── test_questions.py   # 测试问题集
│
└── data/
    ├── parsed/             # 解析后 JSON（20 份，可 git 追踪）
    ├── pdfs/               # 原始 HTML（需下载，gitignore）
    └── vectordb/           # 向量索引（需构建，gitignore）
```

---

## 🛠 技术栈

| 组件 | 技术 |
|------|------|
| 文档解析 | BeautifulSoup4 + lxml |
| 语义嵌入 | sentence-transformers (all-MiniLM-L6-v2) |
| 向量存储 | NumPy + JSON（文件存储） |
| 关键词检索 | BM25 (rank-bm25) |
| 大语言模型 | qwen-plus (DashScope API) |
| Web 界面 | Streamlit |
| 数据源 | SEC EDGAR |

---

## 📝 环境变量说明

```bash
# === LLM（问答生成）===
LLM_API_KEY=           # API Key（必填）
LLM_BASE_URL=          # API 地址，默认 OpenAI
LLM_MODEL=             # 模型名，默认 gpt-3.5-turbo

# === 嵌入（可选）===
EMBEDDING_BACKEND=     # local（默认）/ api / hash
EMBEDDING_API_KEY=     # API Key（仅 api 模式）
EMBEDDING_MODEL=       # 模型名（仅 api 模式）
```

支持平台：OpenAI / 阿里云 DashScope / Ollama / 任意 OpenAI-compatible API。

---

## 📄 License

MIT
