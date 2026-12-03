"""Try hybrid search from the terminal and see why each result ranked where it did.

Examples (run from the project folder):
    python -m scripts.search "payment gateway outage root cause" --role analyst
    python -m scripts.search "INC-2026-014" --role viewer
    python -m scripts.search "recurring causes of payment failures" --role administrator \
        --department payments --type incident_report --from 2026-01-01
    python -m scripts.search "connection pool change" --alpha 0.2      # favour keywords
"""

import argparse
import asyncio
import sys
from datetime import date

from langchain_core.tracers.langchain import wait_for_all_tracers

from app.auth.rbac import Role
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import setup_logging
from app.observability.tracing import configure_tracing
from app.retrieval.filters import SearchFilters
from app.retrieval.hybrid import build_hybrid_retriever
from app.retrieval.models import SearchResult
from app.retrieval.vector_store import create_pinecone_client
from scripts import use_utf8_output


async def run_search(args: argparse.Namespace) -> SearchResult:
    settings = get_settings()
    if args.alpha is not None:
        settings = settings.model_copy(update={"hybrid_alpha": args.alpha})
    filters = SearchFilters(
        departments=[args.department] if args.department else None,
        document_types=[args.type] if args.type else None,
        date_from=args.date_from,
        date_to=args.date_to,
    )
    async with create_pinecone_client(settings) as client:
        retriever = build_hybrid_retriever(settings, client)
        return await retriever.search(args.query, Role(args.role), filters=filters, top_k=args.top_k)


def print_result(result: SearchResult) -> None:
    print(f'\nQuery: "{result.query}"   alpha={result.alpha} (dense weight)')
    print(f"Namespaces searched: {', '.join(result.namespaces_searched)}")
    if result.keyword_weights:
        words = sorted(result.keyword_weights.items(), key=lambda item: -item[1])
        print("Keyword weights: " + ", ".join(f"{word}={weight:.2f}" for word, weight in words))
    if result.is_partial:
        print(f"WARNING: partial results, failed namespaces: {result.failed_namespaces}")
    print()
    print(f"{'#':>2}  {'score':>6}  {'dense':>6}  {'keyword':>7}  {'access':<12}  source")
    for rank, chunk in enumerate(result.chunks, start=1):
        dense = f"{chunk.dense_score:.3f}" if chunk.dense_score is not None else "-"
        sparse = f"{chunk.sparse_score:.3f}" if chunk.sparse_score is not None else "-"
        print(f"{rank:>2}  {chunk.score:6.3f}  {dense:>6}  {sparse:>7}  {chunk.access_level:<12}  {chunk.citation}  {chunk.title}")
    if not result.chunks:
        print("  (no results)")


def main() -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--role", choices=[role.value for role in Role], default=Role.ANALYST.value)
    parser.add_argument("--department")
    parser.add_argument("--type", help="document type, e.g. incident_report")
    parser.add_argument("--from", dest="date_from", type=date.fromisoformat)
    parser.add_argument("--to", dest="date_to", type=date.fromisoformat)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--alpha", type=float, help="0 = keywords only, 1 = meaning only")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging("WARNING", settings.log_format)  # keep the output readable
    configure_tracing(settings)
    try:
        print_result(asyncio.run(run_search(args)))
    except AppError as exc:
        print(f"Search failed: {exc.message}", file=sys.stderr)
        return 1
    except ValueError as exc:  # invalid filter values
        print(f"Invalid search options: {exc}", file=sys.stderr)
        return 1
    finally:
        wait_for_all_tracers()  # send buffered traces before exiting
    return 0


if __name__ == "__main__":
    sys.exit(main())
