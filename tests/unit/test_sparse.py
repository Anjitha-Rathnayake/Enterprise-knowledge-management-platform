"""Tests for BM25 tokenising, scoring and persistence."""

import pytest

from app.retrieval.sparse import BM25Encoder, SparseVector, token_index, tokenize

CORPUS = [
    "Payment gateway outage caused by connection pool change",
    "Leave policy: annual leave rules for the bank",
    "ATM network outage after certificate expiry",
    "Payment switch failover runbook",
]


@pytest.fixture
def encoder() -> BM25Encoder:
    return BM25Encoder().fit(CORPUS)


def test_tokenize_removes_stopwords_and_keeps_ids_whole_prefixed_and_in_parts():
    assert tokenize("What is INC-2026-014?") == ["inc-2026", "inc-2026-014", "inc", "2026", "014"]


def test_incident_number_matches_all_reports_of_that_incident():
    encoder = BM25Encoder().fit(["INC-2026-014-RCA root cause", "INC-2026-014-SEC annex", "INC-2026-033-RCA other"])
    query = encoder.encode_query("INC-2026-014")

    rca, sec, other = (encoder.encode_document(text) for text in ("INC-2026-014-RCA", "INC-2026-014-SEC", "INC-2026-033-RCA"))
    assert query.dot(rca) > query.dot(other)
    assert query.dot(sec) > query.dot(other)


def test_token_index_is_stable():
    assert token_index("gateway") == token_index("gateway")
    assert token_index("gateway") != token_index("gate")


def test_query_weights_sum_to_one_and_favour_rare_words(encoder):
    weights = encoder.query_term_weights("payment gateway")

    assert sum(weights.values()) == pytest.approx(1.0)
    # "gateway" is in 1 document, "payment" in 2, so "gateway" is more informative.
    assert weights["gateway"] > weights["payment"]


def test_unknown_words_are_ignored(encoder):
    assert encoder.query_term_weights("zebra unicorn") == {}


def test_document_weights_are_between_zero_and_one(encoder):
    weights = encoder.document_term_weights("outage outage outage payment")
    assert all(0 < weight < 1 for weight in weights.values())


def test_matching_document_scores_higher(encoder):
    query = encoder.encode_query("payment gateway outage")
    relevant = encoder.encode_document(CORPUS[0])
    unrelated = encoder.encode_document(CORPUS[1])

    assert query.dot(relevant) > query.dot(unrelated) == 0
    assert query.dot(relevant) < 1  # stays on the same 0-1 scale as cosine similarity


def test_encoding_before_fit_fails():
    with pytest.raises(RuntimeError):
        BM25Encoder().encode_query("anything")


def test_save_and_load_give_identical_vectors(encoder, tmp_path):
    path = tmp_path / "bm25.json"
    encoder.save(path)
    loaded = BM25Encoder.load(path)

    assert loaded.encode_query("payment outage") == encoder.encode_query("payment outage")


def test_sparse_vector_scaling():
    vector = SparseVector(indices=[1, 2], values=[0.5, 0.25])
    assert vector.scaled(0.4).values == pytest.approx([0.2, 0.1])
