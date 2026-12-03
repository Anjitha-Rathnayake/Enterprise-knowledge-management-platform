"""Check the LLM connection, the fallback model and LangSmith tracing.

Run from the project folder:
    python -m scripts.llm_check                       # ask the main model a question
    python -m scripts.llm_check --break-primary       # main model fails -> fallback answers
    python -m scripts.llm_check --with-search         # search the documents, then answer (RAG)

Each run appears in LangSmith under the project in LANGSMITH_PROJECT.
"""

import argparse
import asyncio
import sys
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tracers.langchain import wait_for_all_tracers

from app.auth.rbac import Role
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import setup_logging
from app.llm.client import ainvoke_llm, build_llm, model_used
from app.observability.tracing import configure_tracing, run_config
from app.retrieval.hybrid import build_hybrid_retriever
from app.retrieval.vector_store import create_pinecone_client
from scripts import use_utf8_output

BROKEN_MODEL = "this-model-does-not-exist"  # forces the main model to fail with a 404


async def build_context(question: str) -> str:
    settings = get_settings()
    async with create_pinecone_client(settings) as client:
        result = await build_hybrid_retriever(settings, client).search(question, Role.ANALYST, top_k=4)
    return "\n\n".join(f"{chunk.citation}\n{chunk.text}" for chunk in result.chunks)


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    llm = build_llm(settings, primary_model=BROKEN_MODEL if args.break_primary else None)

    system = "You are the internal knowledge assistant of Northwind Commercial Bank. Answer briefly."
    if args.with_search:
        context = await build_context(args.question)
        system += (
            " Use only the sources below and cite them in square brackets, e.g. [INC-2026-014-RCA: Root Cause]."
            f"\n\nSources:\n{context}"
        )

    started = time.perf_counter()
    reply = await ainvoke_llm(
        llm,
        [SystemMessage(system), HumanMessage(args.question)],
        config=run_config("llm_check", user_id="cli", role="analyst", tags=["cli"]),
    )
    seconds = time.perf_counter() - started

    usage = reply.usage_metadata or {}
    print(f"\nAnswer:\n{reply.content}\n")
    print(f"Model used:   {model_used(reply)}" + ("   (fallback)" if args.break_primary else ""))
    print(f"Time:         {seconds:.1f}s")
    print(f"Tokens:       {usage.get('input_tokens')} in, {usage.get('output_tokens')} out")


def main() -> int:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", default="In two sentences, what does a payment gateway do?")
    parser.add_argument("--break-primary", action="store_true", help="make the main model fail to test the fallback")
    parser.add_argument("--with-search", action="store_true", help="answer from retrieved documents")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging("WARNING", settings.log_format)
    tracing = configure_tracing(settings)
    try:
        asyncio.run(run(args))
    except AppError as exc:
        print(f"Failed: {exc.message}", file=sys.stderr)
        return 1
    finally:
        wait_for_all_tracers()  # send buffered traces before the script exits
    if tracing:
        print(f"Trace:        https://smith.langchain.com  ->  Projects  ->  {settings.langsmith_project}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
