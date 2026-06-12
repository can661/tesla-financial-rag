"""
HTML/XBRL parser for Tesla 10-K and 10-Q SEC filings.

Strategy:
1. Strip all HTML/IXBRL tags -> clean text
2. Extract all HTML tables -> structured table data with captions
3. Find body text region (skip cover page + TOC + navigation)
4. Split body into sections using content patterns (ITEM X., PART X, etc.)
5. Associate tables with their nearest preceding section heading

Key improvements over v1:
- Richer section boundary detection covering 10-K specific items
- Table caption extraction from surrounding HTML
- Better TOC/body boundary detection
- Table-to-section association using position-based matching
"""
import json
import re
from pathlib import Path

import warnings
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning, NavigableString

from .config import PARSED_DIR

# SEC filings are XHTML — suppress the XML-as-HTML parser warning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Patterns for major section boundaries in 10-K / 10-Q
# Expanded to cover more SEC-specific sections
SECTION_BOUNDARY_PATTERNS = [
    # PART headers
    r"(?:^|\n)\s*PART\s+(I|II|III|IV)\b",
    # ITEM headers (ITEM 1, ITEM 1A, ITEM 7, ITEM 7A, etc.)
    r"(?:^|\n)\s*(?:ITEM|Item)\s+\d+[A-Z]?[\s\.\-]+",
    # Notes to Financial Statements
    r"(?:^|\n)\s*(?:Notes?\s+to\s+(?:the\s+)?(?:Consolidated\s+)?Financial\s+Statements)",
    # Report of Independent Registered Public Accounting Firm
    r"(?:^|\n)\s*(?:Report\s+of\s+Independent)",
    # SIGNATURES
    r"(?:^|\n)\s*(?:SIGNATURES)",
    # Financial Statement titles
    r"(?:^|\n)\s*(?:Consolidated\s+(?:Balance\s+Sheets?|Statements?\s+of\s+(?:Operations|Income|Comprehensive|Cash|Stockholders)))",
    # Management's Discussion
    r"(?:^|\n)\s*(?:Management(?:'s|\s)Discussion\s+(?:and|&)\s+Analysis)",
    # Quantitative and Qualitative Disclosures
    r"(?:^|\n)\s*(?:Quantitative\s+and\s+Qualitative\s+Disclosures)",
    # Controls and Procedures
    r"(?:^|\n)\s*(?:Controls\s+and\s+Procedures)",
    # Risk Factors (often in Item 1A)
    r"(?:^|\n)\s*(?:Risk\s+Factors)",
    # Business (Item 1)
    r"(?:^|\n)\s*(?:^Business\b)",
    # Properties (Item 2)
    r"(?:^|\n)\s*(?:^Properties\b)",
    # Legal Proceedings (Item 3)
    r"(?:^|\n)\s*(?:Legal\s+Proceedings)",
]

# Keywords that indicate we're still in the TOC / navigation area (skip these)
TOC_INDICATORS = [
    r"TABLE\s+OF\s+CONTENTS",
    r"UNITED\s+STATES\s+SECURITIES\s+AND\s+EXCHANGE\s+COMMISSION",
]


def _clean_html_to_text(html_content: str) -> str:
    """Strip all HTML/IXBRL tags, decode entities, return clean text."""
    # 为什么用lxml而非html.parser？SEC文件是XHTML（XML+HTML混合），
    # lxml对XML命名空间（如ix:header/ix:hidden）的解析正确率远高于Python内置解析器
    soup = BeautifulSoup(html_content, "lxml")

    # Remove scripts, styles, links, meta, and ix:header
    for tag in soup.find_all(["script", "style", "link", "meta", "ix:header", "ix:hidden"]):
        tag.decompose()

    text = soup.get_text("\n", strip=True)
    # Collapse multiple spaces
    text = re.sub(r" +", " ", text)
    # Collapse multiple newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip leading/trailing whitespace per line
    text = re.sub(r"^\s+|\s+$", "", text, flags=re.MULTILINE)
    # Replace non-breaking spaces
    text = text.replace("\xa0", " ")
    return text.strip()


def _extract_table_caption(table_elem, soup) -> str:
    """
    Try to find a caption or descriptive text near the table.
    Looks at: preceding siblings, parent text, aria labels.
    """
    # Look for a <caption> tag
    caption = table_elem.find("caption")
    if caption:
        return caption.get_text(" ", strip=True)

    # Look for preceding text that might be a title
    prev = table_elem.find_previous_sibling()
    if prev:
        text = prev.get_text(" ", strip=True)
        if text and 5 < len(text) < 200:
            return text

    # Check parent's preceding siblings for context
    parent = table_elem.parent
    if parent:
        for sib in parent.find_previous_siblings():
            if sib.name in ("div", "p", "span", "font"):
                text = sib.get_text(" ", strip=True)
                if text and 5 < len(text) < 300:
                    return text
                break

    return ""


def _extract_tables_from_html(html_content: str) -> list[dict]:
    """
    Extract financial tables from HTML content, preserving structure and captions.
    Filters out non-data tables (navigation, formatting).
    """
    soup = BeautifulSoup(html_content, "lxml")

    # Remove ix:nonnumeric tags (XBRL annotations that clutter tables)
    for tag in soup.find_all("ix:nonnumeric"):
        tag.decompose()

    tables = []
    for i, table in enumerate(soup.find_all("table")):
        rows = []
        for tr in table.find_all("tr"):
            cells = []
            for td in tr.find_all(["td", "th"]):
                text = td.get_text(" ", strip=True)
                text = re.sub(r"\s+", " ", text)
                text = text.replace("\xa0", " ")
                if text:
                    cells.append(text)
            if cells:
                rows.append(cells)

        # Filter: need at least 2 rows and some numeric content
        if len(rows) >= 2:
            all_text = " ".join(" ".join(r) for r in rows)
            num_count = len(re.findall(r"\d+", all_text))
            # Keep tables with numbers or financial keywords
            has_financial = bool(re.search(
                r"(?:Revenue|Income|Gross|Margin|Cash|Asset|Liabilit|Expense|Cost|Profit|"
                r"Delivery|Production|Storage|Solar|Vehicle|Automotive|Energy|"
                r"Research|Development|Capital|Debt|Share|Stock|Quarter|Year|"
                r"December|March|June|September|Total|Net|Operating)",
                all_text, re.IGNORECASE
            ))
            # 为什么 num_count > len(rows) 能区分数据表和导航表？
            # 导航表: 1行["Home","Search","About"] → 0个数字 → 0>1=False → 丢弃
            # 财务表: 3行["$18.7B","$16.9B",...] → 6个数字 → 6>3=True → 保留
            if num_count > len(rows) or has_financial:
                # Try to get a caption/title
                caption = _extract_table_caption(table, soup)
                tables.append({
                    "table_index": i,
                    "rows": rows,
                    "row_count": len(rows),
                    "col_count": max(len(r) for r in rows),
                    "caption": caption,
                })

    return tables


def _find_body_start(text: str) -> int:
    """
    Find where the document body starts (after cover page + TOC).
    
    Strategy:
    1. Look for the last occurrence of TOC markers (TABLE OF CONTENTS)
    2. Then find the first meaningful "PART I" or "ITEM 1" after that
    3. If TOC not found, look for first major section after ~4000 chars
    """
    # Find TOC region end
    toc_end = 0
    for indicator in TOC_INDICATORS:
        matches = list(re.finditer(indicator, text))
        if matches:
            # 为什么取最后一个匹配+500？"TABLE OF CONTENTS"可能在封面和目录各出现一次，
            # 取最后出现的位置+500字符安全边距=目录末端
            toc_end = max(toc_end, matches[-1].end() + 500)

    # Search for first real body section after TOC
    body_patterns = [
        r"\n\s*PART\s+I\b",
        r"\n\s*ITEM\s+1[\.\s]",
        r"\n\s*Item\s+1[\.\s]",
    ]

    for pattern in body_patterns:
        for m in re.finditer(pattern, text):
            pos = m.start()
            if pos > max(toc_end, 4000):
                return pos

    # Fallback: use first PART I found anywhere
    for pattern in body_patterns:
        m = re.search(pattern, text)
        if m and m.start() > 2000:
            return m.start()

    return 0


def _split_body_by_sections(body_text: str) -> list[tuple[str, str]]:
    """
    Split body text into (heading, content) tuples using section boundary patterns.
    Merges overlapping matches and deduplicates.
    """
    boundaries = []
    for pattern in SECTION_BOUNDARY_PATTERNS:
        for m in re.finditer(pattern, body_text, re.MULTILINE):
            heading = m.group().strip()
            # Clean up the heading
            heading = re.sub(r"\s+", " ", heading)
            boundaries.append((m.start(), heading))

    if not boundaries:
        return [("Full Document", body_text)]

    boundaries.sort(key=lambda x: x[0])

    # Merge boundaries that are very close together (< 10 chars apart)
    merged = []
    for pos, heading in boundaries:
        if merged and abs(pos - merged[-1][0]) < 10:
            # Keep the more specific heading (longer one)
            if len(heading) > len(merged[-1][1]):
                merged[-1] = (pos, heading)
        else:
            merged.append((pos, heading))

    # Create sections
    sections = []
    for i, (pos, heading) in enumerate(merged):
        start = pos
        end = merged[i + 1][0] if i + 1 < len(merged) else len(body_text)
        content = body_text[start:end].strip()
        # Only keep sections with meaningful content (> 100 chars)
        if len(content) > 100:
            sections.append((heading, content))

    return sections


def parse_html(html_path: str | Path) -> dict:
    """
    Parse an SEC HTML/XBRL filing into structured content.

    Returns:
        {
            "filename": str,
            "path": str,
            "full_text": str,
            "sections": [{"heading": str, "text": str, "tables": [...]}],
            "all_tables": [...],
        }
    """
    html_path = Path(html_path)
    raw = html_path.read_text(encoding="utf-8", errors="replace")

    clean_text = _clean_html_to_text(raw)
    tables = _extract_tables_from_html(raw)

    # Find body and split into sections
    body_start = _find_body_start(clean_text)
    body_text = clean_text[body_start:]
    raw_sections = _split_body_by_sections(body_text)

    # Build section data with position ranges for table association
    section_data = []
    pos = 0
    for heading, section_text in raw_sections:
        section_data.append({
            "heading": heading,
            "text": section_text,
            "text_start": body_start + pos,
            "text_end": body_start + pos + len(section_text),
            "tables": [],
        })
        pos += len(section_text)

    # Associate tables with sections using position matching
    # Build a position map for tables from original HTML
    soup = BeautifulSoup(raw, "lxml")
    all_table_elems = soup.find_all("table")

    for table in tables:
        t_idx = table["table_index"]
        assigned = False

        if t_idx < len(all_table_elems):
            table_elem = all_table_elems[t_idx]

            # Find the position of this table in the clean text
            # Strategy: get text before this table in the HTML, count its length
            # in the clean text to estimate position
            prev_text = ""
            for elem in table_elem.find_all_previous(string=True):
                if isinstance(elem, NavigableString):
                    prev_text = elem.strip() + " " + prev_text
                if len(prev_text) > 500:
                    break

            # Try matching by searching for table row content in sections
            if table["rows"]:
                search_str = table["rows"][0][0][:50] if table["rows"][0] else ""
                if search_str:
                    # Clean search string for matching
                    clean_search = re.sub(r"\s+", " ", search_str).strip()
                    for sec in section_data:
                        if clean_search and clean_search in sec["text"]:
                            sec["tables"].append(table)
                            assigned = True
                            break

            # Fallback: try matching by caption
            if not assigned and table.get("caption"):
                clean_cap = re.sub(r"\s+", " ", table["caption"]).strip()
                if clean_cap:
                    for sec in section_data:
                        if clean_cap in sec["text"]:
                            sec["tables"].append(table)
                            assigned = True
                            break

        # If still not assigned, put in last section (usually financial statements)
        if not assigned and section_data:
            # Try to find a section that looks like financial data
            for sec in reversed(section_data):
                if re.search(r"(?:Financial|Balance|Statement|Note\s+\d+)",
                             sec["heading"], re.IGNORECASE):
                    sec["tables"].append(table)
                    assigned = True
                    break
            if not assigned:
                section_data[-1]["tables"].append(table)

    return {
        "filename": html_path.name,
        "path": str(html_path),
        "full_text": clean_text,
        "sections": section_data,
        "all_tables": tables,
    }


def parse_all(html_dir: str | Path | None = None) -> list[dict]:
    """Parse all HTML filings and save JSON output."""
    from .config import PDF_DIR

    html_dir = Path(html_dir) if html_dir else PDF_DIR
    files = sorted(list(html_dir.glob("*.html")) + list(html_dir.glob("*.htm")))

    if not files:
        print(f"No HTML filings found in {html_dir}")
        return []

    results = []
    for fp in files:
        print(f"Parsing: {fp.name} ...")
        try:
            parsed = parse_html(fp)
        except Exception as e:
            print(f"  [error] {fp.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

        out_name = fp.stem + "_parsed.json"
        out_path = PARSED_DIR / out_name
        save_data = {
            "filename": parsed["filename"],
            "path": parsed["path"],
            "sections": [
                {
                    "heading": s["heading"],
                    "text": s["text"],
                    "table_count": len(s["tables"]),
                    "tables": [
                        {
                            "rows": t["rows"],
                            "caption": t.get("caption", ""),
                            "row_count": t["row_count"],
                            "col_count": t.get("col_count", 0),
                        }
                        for t in s["tables"]
                    ],
                }
                for s in parsed["sections"]
            ],
            "total_sections": len(parsed["sections"]),
            "total_tables": len(parsed["all_tables"]),
        }
        out_path.write_text(json.dumps(save_data, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(parsed)
        print(f"  {len(parsed['sections'])} sections, {len(parsed['all_tables'])} tables")

    print(f"\nParsed {len(results)} documents. Saved to {PARSED_DIR}")
    return results


if __name__ == "__main__":
    parse_all()
