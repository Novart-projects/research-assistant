import numpy as np
import pytest

from scripts.retrieval import (
    bm25_rankings, bootstrap_delta, build_corpus, fingerprint, metric_row,
    query_ranks, ranked_indices, split_passages, tokenize, validate_questions,
)


@pytest.fixture
def corpus():
    return [
        {"passage_id": "a:0", "arxiv_id": "a", "text": "A telescope measures distant galaxies."},
        {"passage_id": "b:0", "arxiv_id": "b", "text": "A neural model translates rare languages."},
        {"passage_id": "c:0", "arxiv_id": "c", "text": "A neural model translates speech."},
    ]


@pytest.fixture
def questions(corpus):
    return [
        {"query_id": "q0", "split": "dev", "arxiv_id": "b", "passage_id": "b:0",
         "passage_sha256": fingerprint(corpus[1]["text"]), "answer": "rare languages",
         "question": "Which model translates rare languages?"},
        {"query_id": "q1", "split": "test", "arxiv_id": "a", "passage_id": "a:0",
         "passage_sha256": fingerprint(corpus[0]["text"]), "answer": "distant galaxies",
         "question": "What does a telescope measure?"},
    ]


def test_metrics_count_misses_without_changing_denominator(corpus, questions):
    ranks = query_ranks(corpus, questions, [[0, 1], [1, 2]])
    assert ranks[0] == 2 and np.isinf(ranks[1])
    assert metric_row(ranks) == {"Top@1": 0, "Top@5": 0.5, "Top@10": 0.5, "MRR@10": 0.25}


def test_bm25_retrieves_from_corpus_without_using_answers(corpus, questions):
    first = bm25_rankings(corpus, questions, k=1)["rankings"]
    assert first[0] == [1]
    changed = [dict(q, answer="unrelated answer", passage_id="a:0") for q in questions]
    assert bm25_rankings(corpus, changed, k=1)["rankings"] == first


def test_same_answer_in_another_article_is_not_labelled_positive(corpus, questions):
    corpus[2]["text"] = corpus[1]["text"]
    ranks = query_ranks(corpus, questions[:1], [[2]])
    assert np.isinf(ranks[0])


def test_invalid_or_repeated_hits_fail(corpus, questions):
    for hits in ([[1, 1]], [[-1]], [[3]]):
        with pytest.raises(AssertionError):
            query_ranks(corpus, questions[:1], hits)


def test_question_validation_rejects_drift_and_split_leakage(corpus, questions):
    validate_questions(corpus, questions)
    changed = [dict(q) for q in questions]
    changed[1]["arxiv_id"] = changed[0]["arxiv_id"]
    with pytest.raises(AssertionError):
        validate_questions(corpus, changed)
    corpus[0]["text"] += " Changed source."
    with pytest.raises(AssertionError):
        validate_questions(corpus, questions)


def test_chunk_offsets_cover_source_once():
    text = " ".join(["A sentence contains several words."] * 51)
    chunks = list(split_passages(text))
    assert all(text[a:b] == chunk and len(chunk.split()) <= 100 for a, b, chunk in chunks)
    assert " ".join(chunk for _, _, chunk in chunks) == text
    assert all(a2 > b1 for (_, b1, _), (a2, _, _) in zip(chunks, chunks[1:]))


def test_withdrawn_articles_are_excluded_and_version_is_preserved():
    base = {"arxiv_id": "a", "versioned_id": "av2", "title": "Title", "abstract": "A short abstract."}
    records = [base, dict(base, arxiv_id="b", comment="arXiv admin note: paper withdrawn")]
    corpus = build_corpus(records)
    assert len(corpus) == 1 and corpus[0]["passage_id"] == "av2:0"


def test_ties_have_stable_corpus_order():
    assert ranked_indices([1, 2, 2, 0], 3) == [1, 2, 0]
    with pytest.raises(AssertionError):
        ranked_indices([1, np.nan], 2)


def test_paired_bootstrap_uses_query_level_differences():
    assert bootstrap_delta([1, 2, np.inf], [1, 2, np.inf]) == (0, 0, 0)
    assert bootstrap_delta([2, 2, 2], [1, 1, 1]) == (1, 1, 1)
    with pytest.raises(AssertionError):
        bootstrap_delta([1, 2], [1])


def test_technical_query_tokens_are_preserved():
    assert tokenize("Does BERT-base improve Top-10 on cs.IR?") == [
        "does", "bert-base", "improve", "top-10", "on", "cs", "ir"]
