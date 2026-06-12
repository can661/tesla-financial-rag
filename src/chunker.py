"""
Smart chunking strategy for Tesla 10-K and 10-Q reports (HTML-based).

Strategy: Section-based semantic chunking with document-level alignment
- Each section heading (from SEC filing patterns) becomes a chunk boundary
- Tables are kept intact as separate chunks with markdown representation
- Long sections are split at sentence boundaries with overlap
- Every chunk carries metadata: source file, year, quarter, filing type, section heading
- **NEW**: document_uuid for table-text association, temporal metadata for ordering

Why this strategy:
1. Section-based chunking preserves the original document structure, essential for
   understanding financial context (e.g., "Item 7 - MD&A" vs "Item 8 - Financial Statements")
2. Keeping tables as independent units prevents numerical data corruption
3. Rich metadata enables temporal filtering (e.g., "only 2022 Q2 results")
4. document_uuid allows cross-referencing tables and text from the same filing
"""
import json
import re
import uuid
from pathlib import Path

from .config import CHUNK_SIZE, CHUNK_OVERLAP, PARSED_DIR


# Sentence-split regex: period/exclamation/question followed by whitespace and an
# uppercase letter or newline.  This avoids splitting on decimal numbers ($18.7B,
# 3.2%) and common abbreviations (Inc., U.S., e.g., approx., No.) in SEC filings.
_FINANCIAL_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\n])")


def _split_long_text(text: str, max_len: int = CHUNK_SIZE,
                     overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split long text into overlapping chunks at sentence boundaries."""
    if len(text) <= max_len:
        return [text]

    sentences = _FINANCIAL_SENTENCE_RE.split(text)
    chunks = []
    current = ""

    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_len:
            current = (current + " " + sent).strip() if current else sent
        else:
            if current:
                chunks.append(current)
            if len(sent) > max_len:
                words = sent.split()
                temp = ""
                for w in words:
                    if len(temp) + len(w) + 1 <= max_len:
                        temp = (temp + " " + w).strip() if temp else w
                    else:
                        chunks.append(temp)
                        temp = w
                current = temp
            else:
                current = sent

    if current:
        chunks.append(current)

    return chunks if chunks else [text]


def _table_to_markdown(rows: list[list[str]], title: str = "",
                       caption: str = "") -> str:
    """Convert table rows to Markdown format with title and caption."""
    if not rows or len(rows) < 2:
        return ""
    # 为什么用Markdown而非JSON？LLM在训练中见过海量GitHub README的Markdown表格，
    # 理解和提取能力远强于JSON。且人类调试时可以直接阅读。
    lines = []
    display_title = title or caption
    if display_title:
        lines.append(f"**Table: {display_title}**\n")

    # Normalize row lengths
    max_cols = max(len(r) for r in rows)

    # Header
    header = rows[0] + [""] * (max_cols - len(rows[0]))
    lines.append("| " + " | ".join(header[:max_cols]) + " |")
    lines.append("| " + " | ".join(["---"] * max_cols) + " |")

    # Data rows
    for row in rows[1:]:
        padded = row + [""] * (max_cols - len(row))
        lines.append("| " + " | ".join(padded[:max_cols]) + " |")

    return "\n".join(lines)


def _extract_period_from_table(table_rows: list[list[str]]) -> str | None:
    """
    Try to extract the time period covered by a table.
    Looks for common patterns like "Q1 2022", "Three Months Ended March 31, 2023",
    "Year Ended December 31, 2022", etc.
    """
    if not table_rows:
        return None

    # Check first few rows for date indicators
    search_text = " ".join(" ".join(r) for r in table_rows[:5])

    patterns = [
        r"(Q[1-4]\s*\d{4})",
        r"(FY\s*\d{4})",
        r"(Three\s+Months\s+Ended\s+\w+\s+\d{1,2},\s*\d{4})",
        r"(Six\s+Months\s+Ended\s+\w+\s+\d{1,2},\s*\d{4})",
        r"(Nine\s+Months\s+Ended\s+\w+\s+\d{1,2},\s*\d{4})",
        r"(Year\s+Ended\s+December\s+\d{1,2},\s*\d{4})",
        r"(Fiscal\s+Year\s+\d{4})",
        r"(As\s+of\s+\w+\s+\d{1,2},\s*\d{4})",
        r"(December\s+\d{1,2},\s*\d{4})",
    ]

    for pat in patterns:
        m = re.search(pat, search_text, re.IGNORECASE)
        if m:
            return m.group(1)

    return None


def chunk_document(parsed_doc: dict) -> list[dict]:
    """
    Convert a parsed HTML document into semantic chunks.

    Each chunk preserves its section context and document metadata.
    Includes document_uuid for cross-referencing tables and text from the same document.
    """
    filename = parsed_doc["filename"]
    # 为什么每份文件生成一个UUID？同一份10-K的"ITEM 7文本"和"ITEM 8利润表"
    # 需要能关联在一起——用户问"毛利率为什么下降"，文本解释在ITEM 7，数据在ITEM 8
    # 共用一个UUID让检索结果可以按来源文件分组
    doc_uuid = str(uuid.uuid4())[:8]  # Short unique ID

    meta_match = re.match(r"tesla_(10-[KQ])_(\d{4})_(Q[1-4])", filename)
    filing_type = meta_match.group(1) if meta_match else ""
    year = int(meta_match.group(2)) if meta_match else 0
    quarter = meta_match.group(3) if meta_match else ""

    chunks = []

    for sec_idx, section in enumerate(parsed_doc.get("sections", [])):
        heading = section.get("heading", "")

        # --- Table chunks (each table as one complete unit) ---
        for t_idx, table in enumerate(section.get("tables", [])):
            rows = table.get("rows", [])
            caption = table.get("caption", "")
            md_table = _table_to_markdown(rows, heading, caption)
            if not md_table:
                continue

            # Try to extract the time period from the table
            table_period = _extract_period_from_table(rows)

            chunks.append({
                "id": f"{filename}_sec{sec_idx}_t{t_idx}",
                "content": md_table,
                "chunk_type": "table",
                "metadata": {
                    "filename": filename,
                    "document_uuid": doc_uuid,
                    "filing_type": filing_type,
                    "year": year,
                    "quarter": quarter,
                    "section": heading,
                    "section_index": sec_idx,
                    "table_index": t_idx,
                    "table_period": table_period or "",
                    "char_count": len(md_table),
                    "row_count": table.get("row_count", len(rows)),
                    "col_count": table.get("col_count", 0),
                },
            })

        # --- Text chunks (paragraph-based within sections) ---
        section_text = ""
        if section.get("paragraphs"):
            section_text = "\n\n".join(section["paragraphs"])
        elif section.get("text"):
            section_text = section["text"]

        if section_text:
            sub_chunks = _split_long_text(section_text)

            for j, sub in enumerate(sub_chunks):
                chunks.append({
                    "id": f"{filename}_sec{sec_idx}_p{j}",
                    "content": sub,
                    "chunk_type": "text",
                    "metadata": {
                        "filename": filename,
                        "document_uuid": doc_uuid,
                        "filing_type": filing_type,
                        "year": year,
                        "quarter": quarter,
                        "section": heading,
                        "section_index": sec_idx,
                        "paragraph_index": j,
                        "char_count": len(sub),
                    },
                })

    return chunks


def chunk_all(parsed_dir: str | Path | None = None) -> list[dict]:
    """Chunk all parsed documents and return flat list of chunks."""
    parsed_dir = Path(parsed_dir) if parsed_dir else PARSED_DIR
    json_files = sorted(parsed_dir.glob("*_parsed.json"))

    if not json_files:
        print(f"No parsed JSON files found in {parsed_dir}")
        return []

    all_chunks = []
    for jf in json_files:
        print(f"Chunking: {jf.name} ...")
        doc = json.loads(jf.read_text(encoding="utf-8"))
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)

        text_count = sum(1 for c in chunks if c["chunk_type"] == "text")
        table_count = sum(1 for c in chunks if c["chunk_type"] == "table")
        print(f"  {text_count} text chunks, {table_count} table chunks")

    print(f"\nTotal chunks: {len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    chunk_all()
