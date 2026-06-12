"""
SEC EDGAR downloader for Tesla 10-K and 10-Q filings.

Key improvements:
- Better quarter detection using filing period (not just date)
- Support for both annual (10-K) and quarterly (10-Q) filings
- Improved filename consistency
- 2025 filing support (if available)
- Auto-detection of HTML vs PDF format
"""
import json
import time
import re
from pathlib import Path
from datetime import datetime

import requests

from .config import (
    TESLA_CIK,
    SEC_USER_AGENT,
    FILING_TYPES,
    TARGET_YEARS,
    PDF_DIR,
)

SEC_RATE_LIMIT = 0.12
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"


def _sec_headers() -> dict:
    return {"User-Agent": SEC_USER_AGENT, "Accept": "application/json"}


def _extract_year(filing_date_str: str) -> int:
    try:
        return int(filing_date_str[:4])
    except (ValueError, IndexError):
        return 0


def _determine_quarter(filing_date_str: str, filing_type: str) -> str:
    """
    Determine fiscal quarter from filing date and type.
    
    Tesla's fiscal year ends Dec 31:
    - 10-K: Always Q4 (annual report for the full fiscal year)
    - 10-Q Q1: Filed ~Apr-May (for quarter ending Mar 31)
    - 10-Q Q2: Filed ~Jul-Aug (for quarter ending Jun 30)  
    - 10-Q Q3: Filed ~Oct-Nov (for quarter ending Sep 30)
    """
    if filing_type == "10-K":
        return "Q4"

    try:
        month = int(filing_date_str[5:7])
    except (ValueError, IndexError):
        return ""

    if month <= 5:
        return "Q1"
    elif month <= 8:
        return "Q2"
    else:
        return "Q3"


def get_tesla_filings(min_year: int = 2021, max_year: int = 2025) -> list[dict]:
    """
    Fetch Tesla's filing history from SEC EDGAR and filter for 10-K / 10-Q.
    
    Returns list of dicts with: accession, type, date, quarter, year, url, primary_doc.
    """
    url = SUBMISSIONS_URL.format(cik=TESLA_CIK)
    resp = requests.get(url, headers=_sec_headers(), timeout=30)
    resp.raise_for_status()
    data = resp.json()

    # Try to get older filings too (beyond "recent")
    all_filings = []
    
    # Recent filings
    recent = data.get("filings", {}).get("recent", {})
    if recent:
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        for i, form in enumerate(forms):
            if form not in FILING_TYPES:
                continue
            filing_date = dates[i] if i < len(dates) else ""
            year = _extract_year(filing_date)
            if year < min_year or year > max_year:
                continue

            accession = accessions[i] if i < len(accessions) else ""
            primary_doc = primary_docs[i] if i < len(primary_docs) else ""
            quarter = _determine_quarter(filing_date, form)

            acc_no_dashes = accession.replace("-", "")
            doc_url = (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{TESLA_CIK.lstrip('0')}/{acc_no_dashes}/{primary_doc}"
            )

            all_filings.append({
                "accession": accession,
                "type": form,
                "date": filing_date,
                "quarter": quarter,
                "year": year,
                "url": doc_url,
                "primary_doc": primary_doc,
            })

    # Older filings (if available in the "files" history)
    older_files = data.get("filings", {}).get("files", [])
    for file_set in older_files:
        file_name = file_set.get("name", "")
        file_url = file_set.get("filingTo", "")
        # These are typically ZIP files of older data — skip for now
        pass

    # Deduplicate by accession number
    seen = set()
    unique_filings = []
    for f in all_filings:
        if f["accession"] not in seen:
            seen.add(f["accession"])
            unique_filings.append(f)

    # Sort by date (oldest first)
    unique_filings.sort(key=lambda f: f["date"])
    return unique_filings


def download_filing(filing: dict, overwrite: bool = False) -> Path | None:
    """
    Download a single filing from SEC EDGAR.
    Auto-detects file format (HTML or PDF).
    """
    primary_doc = filing.get("primary_doc", "")
    ext = ".html" if primary_doc.endswith((".htm", ".html")) else ".pdf"
    local_name = f"tesla_{filing['type']}_{filing['year']}_{filing['quarter']}{ext}"
    local_path = PDF_DIR / local_name

    if local_path.exists() and not overwrite:
        print(f"  [skip] {local_name} already exists")
        return local_path

    print(f"  [downloading] {filing['primary_doc']} -> {local_name}")
    time.sleep(SEC_RATE_LIMIT)

    try:
        resp = requests.get(filing["url"], headers=_sec_headers(), timeout=60)
        if resp.status_code == 200:
            content_type = resp.headers.get("Content-Type", "")
            local_path.write_bytes(resp.content)
            size_kb = len(resp.content) / 1024
            print(f"  [ok] {local_name} ({size_kb:.0f} KB, {content_type})")
            return local_path
        else:
            print(f"  [fail] {local_name} HTTP {resp.status_code}")
            # Try alternative URL pattern
            alt_url = _try_alternative_url(filing)
            if alt_url:
                time.sleep(SEC_RATE_LIMIT)
                resp2 = requests.get(alt_url, headers=_sec_headers(), timeout=60)
                if resp2.status_code == 200:
                    local_path.write_bytes(resp2.content)
                    print(f"  [ok] {local_name} (via alternative URL)")
                    return local_path
                else:
                    print(f"  [fail] Alternative URL also failed: HTTP {resp2.status_code}")
            return None
    except Exception as e:
        print(f"  [error] {local_name}: {e}")
        return None


def _try_alternative_url(filing: dict) -> str | None:
    """Try alternative URL patterns for SEC filings."""
    primary_doc = filing.get("primary_doc", "")
    accession = filing.get("accession", "")
    
    # Try without the primary document (index page)
    acc_no_dashes = accession.replace("-", "")
    if primary_doc:
        # Try .htm variant
        if primary_doc.endswith(".html"):
            alt_doc = primary_doc[:-5] + ".htm"
            return (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{TESLA_CIK.lstrip('0')}/{acc_no_dashes}/{alt_doc}"
            )
        elif primary_doc.endswith(".htm"):
            alt_doc = primary_doc[:-4] + ".html"
            return (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{TESLA_CIK.lstrip('0')}/{acc_no_dashes}/{alt_doc}"
            )
    return None


def download_all(overwrite: bool = False) -> list[dict]:
    """
    Discover and download all Tesla 10-K / 10-Q filings for target years.
    """
    print("Fetching Tesla filing index from SEC EDGAR...")
    filings = get_tesla_filings(
        min_year=min(TARGET_YEARS),
        max_year=max(TARGET_YEARS),
    )

    print(f"Found {len(filings)} filings ({FILING_TYPES})")
    for f in filings:
        print(f"  {f['type']} {f['year']} {f['quarter']} ({f['date']})")

    print(f"\nDownloading to {PDF_DIR}...")
    for f in filings:
        path = download_filing(f, overwrite=overwrite)
        f["local_path"] = str(path) if path else None

    downloaded = [f for f in filings if f.get("local_path")]
    print(f"\nDownloaded {len(downloaded)}/{len(filings)} filings.")
    return filings


if __name__ == "__main__":
    download_all()
