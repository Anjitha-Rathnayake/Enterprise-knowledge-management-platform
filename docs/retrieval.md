# Retrieval (RAG) Design

## Overview

```
data/documents/*.md
   │  load + validate YAML metadata          app/ingestion/loaders.py
   ▼
section chunks (one per "## " heading)        app/ingestion/chunking.py
   │
   ├─► dense vector   llama-text-embed-v2     app/retrieval/embeddings.py
   └─► sparse vector  BM25                    app/retrieval/sparse.py
   ▼
Pinecone index "enterprise-kb" (dotproduct)   app/retrieval/vector_store.py
   namespaces: internal | confidential | restricted
```

At query time (`app/retrieval/hybrid.py`):

1. The user's **role** decides which namespaces are searched.
2. The question is encoded as a dense vector and a BM25 sparse vector.
3. The vectors are weighted by `alpha` (dense) and `1 - alpha` (keyword).
4. All allowed namespaces are queried **concurrently**, and the results are merged by score.
5. At most 3 chunks are kept per document, then the top `k` are returned with citations
   and a score breakdown.

## Chunking

- **One chunk per `##` section.** This follows the document's own structure, so a result
  is a meaningful unit ("Root Cause", "Corrective Actions") and citations can name the section.
  This also suits the RLM approach: retrieve targeted sections, not whole documents.
- **Title and section heading are prepended** to the text that is embedded and keyword-indexed.
  The sample documents are short (median section about 90 characters), and a section like
  "Rules" means little without "Leave Policy" in front of it.
- Sections longer than `CHUNK_MAX_CHARS` (1500) are split at line breaks.
- **Chunk IDs are stable** (`INC-2026-014-RCA#01`), so re-running ingestion overwrites
  records instead of duplicating them.

## Hybrid search

| | Dense (embeddings) | Sparse (BM25 keywords) |
|---|---|---|
| Good at | Meaning, paraphrases ("money transfer problems" → "fund transfer failures") | Exact terms: incident IDs, product names, error codes |
| Weak at | IDs and rare codes | Synonyms and paraphrases |

**Combining the scores.** Pinecone stores both vectors on each record. Scaling the query
vectors by `alpha` and `1 - alpha` makes Pinecone's dot product equal to:

```
score = alpha × dense_similarity + (1 − alpha) × keyword_score
```

`alpha` defaults to 0.6 (`HYBRID_ALPHA`), a slight preference for meaning because most
questions are in natural language. If no query word is in the collection, alpha becomes 1.0
(meaning only).

**Keeping the two scores comparable.** Embeddings are normalised, so the dense similarity is
a cosine value. BM25 document weights are divided by `k1 + 1` and query weights by their sum,
so the keyword score also stays between 0 and 1. On the sample data, both scores fall in
similar ranges (about 0.2–0.6), so `alpha` behaves as expected.

**Own BM25 instead of a library.** BM25 is about 100 lines in `sparse.py`. It avoids an extra
dependency, and every step can be explained and tested. Collection statistics are learned at
ingestion and saved to `data/index/bm25_params.json`, so query encoding uses the same numbers.
Document IDs are indexed whole, as prefixes and as parts: a search for `INC-2026-014` matches
the summary, RCA and security annex of that incident.

**Explainability.** Each result reports its `dense_score` and `keyword_score`, and each search
reports the weight of every query word. The agent activity panel and traces can show why a
chunk was retrieved.

## Pinecone design

- **One serverless index, metric `dotproduct`.** Pinecone requires this metric for records
  with both dense and sparse values.
- **Namespaces by access level** (`internal`, `confidential`, `restricted`). This is access
  control at the storage layer. A viewer's query is only sent to `internal`, so a bug in a
  metadata filter cannot expose restricted content. Analyst and administrator searches query
  several namespaces in parallel.
- **Metadata filtering** on `department`, `document_type`, `doc_id` and `created_date_int`.
  Dates are stored as integers (`20260915`), because Pinecone range filters need numbers.
  Filters are validated with Pydantic, because the LLM will choose them in later steps.
- **Document attribution.** Every record stores `doc_id`, `title`, `section`, `source_path`
  and the chunk text, so every answer can cite its source.

## Failure handling

- Pinecone's SDK retries temporary errors (429, 5xx, timeouts), with at most 2 retries and a
  4-second backoff cap. Each query also has an overall timeout (`RETRIEVAL_TIMEOUT_SECONDS`).
- **Partial results.** If one namespace fails, results from the others are still returned,
  marked `failed_namespaces`. Only if every namespace fails is a `VectorStoreError` raised.
- A missing index or missing BM25 file gives a clear message: "Run the ingestion script first."

## Trade-offs and known limits

- **No stemming** in BM25 ("cause" and "caused" are different words). Dense search covers
  word forms; a stemmer can be added in `tokenize()` if needed.
- **Eventual consistency.** Pinecone serverless takes a few seconds to make new records
  searchable after ingestion, especially after `--reset`.
- **Keyword statistics are global.** IDF is computed over all chunks, including restricted
  ones. This affects only weights, never which documents a user can see.
- **Stale chunks.** If a document gets shorter, its old chunks stay until the next `--reset`.
- **Reranking** is not done yet. It is planned as a bonus step, using Pinecone's hosted reranker.

## Try it

```powershell
python -m scripts.ingest_documents --reset
python -m scripts.search "What was the root cause of the payment gateway outage?" --role analyst
python -m scripts.search "INC-2026-014" --role viewer          # internal summary only
python -m scripts.search "INC-2026-014" --role administrator   # also the restricted annex
python -m scripts.search "payment failures" --department payments --type incident_report --from 2026-01-01
```
