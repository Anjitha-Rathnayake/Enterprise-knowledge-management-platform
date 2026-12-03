"""Recursive Language Model (RLM) research: answers questions that span many documents.

Normal retrieval finds the 8 best passages. That is right for "what caused INC-2026-014?",
but wrong for "summarise all payment outages this year": the answer is spread over many
documents, and the top 8 passages cover only some of them.

RLM idea (Zhang & Khattab, 2025): do not paste everything into one prompt. Treat the
documents as an ENVIRONMENT the model explores, and split the work into recursive sub-calls:

    explorer.py        what is there? A catalog (IDs, titles, types, dates), never the text,
                       limited to what the user's role may read.
    planner.py         one LLM call picks the documents to read and what to extract.
    batching.py        documents become text, and batches are split in half.
    recursive_agent.py reads the documents: a batch too large for one call is split in half
                       and each half is read by its own sub-call, recursively.
    aggregator.py      merges the notes; notes too long for the answer are condensed,
                       recursively.
    sandbox.py         the hard limits everything runs inside (no generated code is run).

The orchestration (events, error handling) is in app/agents/nodes/research.py.
"""
