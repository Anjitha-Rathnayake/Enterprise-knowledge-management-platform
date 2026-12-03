"""Index data/documents into Pinecone.

Run from the project folder:
    python -m scripts.ingest_documents           # add or update documents
    python -m scripts.ingest_documents --reset   # empty the index first, then load everything
"""

import argparse
import asyncio
import sys

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import setup_logging
from app.ingestion.loaders import DocumentLoadError
from app.ingestion.pipeline import run_ingestion
from scripts import use_utf8_output


def main() -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="delete existing records before loading")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level, settings.log_format)

    try:
        report = asyncio.run(run_ingestion(settings, reset=args.reset))
    except DocumentLoadError as exc:
        print(f"\nDocument problems:\n{exc}", file=sys.stderr)
        return 1
    except AppError as exc:
        print(f"\nIngestion failed: {exc.message} {exc.details}", file=sys.stderr)
        return 1

    print("\nIngestion complete")
    print(f"  documents: {report.documents}")
    print(f"  chunks:    {report.chunks}")
    for namespace, count in report.chunks_per_namespace.items():
        print(f"  namespace {namespace:<13} {count} chunks")
    print(f"  index now holds: {report.index_counts_after}")
    print(f"  time: {report.seconds}s")
    print("  (Pinecone may take a few seconds before new records appear in searches.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
