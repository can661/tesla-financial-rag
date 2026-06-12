"""
Full pipeline orchestration script.

Usage:
    python build_index.py                     # Run full pipeline
    python build_index.py --skip-download     # Skip download, use existing files
    python build_index.py --reset             # Clear and rebuild everything
    python build_index.py --years 2021 2023   # Specific year range
    python build_index.py --embedding-backend # Show embedding backend info
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.downloader import download_all, get_tesla_filings, download_filing
from src.parser import parse_all
from src.chunker import chunk_all
from src.vector_store import index_chunks, get_collection_stats
from src.embedder import get_backend_info


def main():
    parser = argparse.ArgumentParser(description="Build Tesla Financial QA index")
    parser.add_argument("--skip-download", action="store_true", help="Skip SEC download step")
    parser.add_argument("--skip-parse", action="store_true", help="Skip parsing step")
    parser.add_argument("--skip-chunk", action="store_true", help="Skip chunking step")
    parser.add_argument("--reset", action="store_true", help="Clear existing index and rebuild")
    parser.add_argument("--years", type=int, nargs=2, default=[2021, 2025],
                        help="Year range (default: 2021 2025)")
    parser.add_argument("--max-filings", type=int, default=0,
                        help="Max filings to download (0=all)")
    parser.add_argument("--embedding-backend", action="store_true",
                        help="Show embedding backend info and exit")
    args = parser.parse_args()

    # Show embedding info
    if args.embedding_backend:
        info = get_backend_info()
        print("Embedding Backend Info:")
        for k, v in info.items():
            print(f"  {k}: {v}")
        return

    # Override target years
    if args.years != [2021, 2025]:
        from src import config
        min_y, max_y = args.years
        config.TARGET_YEARS = list(range(min_y, max_y + 1))
        print(f"Target years: {min_y}-{max_y}")

    # Step 1: Download
    if not args.skip_download:
        print("=" * 60)
        print("STEP 1: Downloading filings from SEC EDGAR")
        print("=" * 60)
        filings = get_tesla_filings(
            min_year=min(args.years),
            max_year=max(args.years),
        )

        if args.max_filings > 0:
            filings = filings[:args.max_filings]

        print(f"Downloading {len(filings)} filings...")
        for f in filings:
            download_filing(f, overwrite=False)
    else:
        print("Skipping download step.")

    # Step 2: Parse
    if not args.skip_parse:
        print("\n" + "=" * 60)
        print("STEP 2: Parsing HTML/XBRL filings")
        print("=" * 60)
        parse_all()
    else:
        print("Skipping parse step.")

    # Step 3: Chunk
    if not args.skip_chunk:
        print("\n" + "=" * 60)
        print("STEP 3: Chunking into semantic sections")
        print("=" * 60)
        chunks = chunk_all()
    else:
        print("Skipping chunk step. Loading from existing parsed data...")
        chunks = chunk_all()

    if not chunks:
        print("\nNo chunks generated. Check that files exist in data/pdfs/ and data/parsed/.")
        return

    # Step 4: Index
    print("\n" + "=" * 60)
    print("STEP 4: Embedding and indexing")
    print("=" * 60)
    backend = get_backend_info()
    print(f"Using embedding backend: {backend['backend']} ({backend.get('model', 'N/A')})")
    index_chunks(chunks, reset=args.reset)

    # Stats
    stats = get_collection_stats()
    print("\n" + "=" * 60)
    print("BUILD COMPLETE")
    print("=" * 60)
    print(f"Total chunks indexed: {stats.get('total_chunks', 'N/A')}")
    print(f"Embedding backend: {backend['backend']}")
    print(f"Run: python app.py  to launch the UI")
    print(f"Run: python tests/test_runner.py  to run tests")


if __name__ == "__main__":
    main()
