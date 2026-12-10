import argparse
import hashlib
import json
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from scripts.collect_arxiv import ROOT, load_dataset

BENCHMARK = ROOT / "benchmarks" / "questions.jsonl"
GENERATOR = "Qwen/Qwen2.5-1.5B-Instruct"
BI_ENCODER = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
CROSS_ENCODERS = (
    "cross-encoder/ms-marco-TinyBERT-L2-v2",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "cross-encoder/ms-marco-MiniLM-L12-v2",
)
REVISIONS = {
    GENERATOR: "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    BI_ENCODER: "b207367332321f8e44f96e224ef15bc607f4dbf0",
    CROSS_ENCODERS[0]: "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc",
    CROSS_ENCODERS[1]: "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    CROSS_ENCODERS[2]: "7b0235231ca2674cb8ca8f022859a6eba2b1c968",
}
POOL_SIZE = 50
MAX_LENGTH = 512
SEED = 42
QUESTION_PROMPT = (
    "Write one self-contained scientific question in English. Its answer must be fully supported "
    "by the supplied answer sentence. Name the method, dataset or research setting so the question "
    "is understandable without the source. Ask about information in the answer, without repeating "
    "the answer itself. Explicitly name the research topic. Do not refer to an unnamed study, "
    "approach, author or experiment. Do not use 'this paper' or 'our approach'. "
    "Return only the question, ending with a question mark."
)


def fingerprint(value):
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def load_questions(path=BENCHMARK):
    return [q for q in read_jsonl(path) if q["review"] == "accepted"]


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.casefold())


def split_passages(text, limit=100):
    assert limit > 0
    spans = list(re.finditer(r"\S+", text))
    start = 0
    while start < len(spans):
        stop = min(start + limit, len(spans))
        if stop < len(spans):
            boundaries = [i + 1 for i in range(start + 39, stop)
                          if re.search(r'[.!?][\)\]"\']?$', spans[i].group())]
            if boundaries:
                stop = boundaries[-1]
        left, right = spans[start].start(), spans[stop - 1].end()
        yield left, right, text[left:right]
        start = stop


def build_corpus(records):
    passages = []
    for row in sorted(records, key=lambda x: x["arxiv_id"]):
        if re.search(r"arxiv admin note.*withdrawn", row.get("comment") or "", re.I):
            continue
        for i, (start, end, text) in enumerate(split_passages(row["abstract"])):
            passages.append({
                "passage_id": f"{row['versioned_id']}:{i}",
                "arxiv_id": row["arxiv_id"], "versioned_id": row["versioned_id"],
                "title": row["title"], "text": text, "start": start, "end": end,
            })
    return passages


def question_candidates(passages, count):
    by_article = {}
    for passage in passages:
        candidates = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", passage["text"])
                      if 12 <= len(s.split()) <= 45 and not re.search(r"https?://|\$|\\", s)]
        if len(passage["text"].split()) >= 40 and candidates:
            by_article.setdefault(passage["arxiv_id"], []).extend(
                (passage, answer) for answer in candidates)
    rng = np.random.default_rng(SEED)
    ids = sorted(by_article)
    rng.shuffle(ids)
    assert 0 < count <= len(ids)
    rows = []
    for i, article_id in enumerate(ids[:count]):
        options = by_article[article_id]
        passage, answer = options[int(rng.integers(len(options)))]
        rows.append({
            "query_id": f"q{i:04d}", "split": "dev" if i % 3 == 0 else "test",
            "arxiv_id": article_id, "passage_id": passage["passage_id"],
            "passage_sha256": fingerprint(passage["text"]), "answer": answer,
        })
    return rows


def validate_questions(passages, questions):
    lookup = {p["passage_id"]: p for p in passages}
    assert len(lookup) == len(passages)
    assert questions and len({q["query_id"] for q in questions}) == len(questions)
    assert len({q["arxiv_id"] for q in questions}) == len(questions)
    assert len({q["question"].casefold() for q in questions}) == len(questions)
    assert {q["split"] for q in questions} == {"dev", "test"}
    for q in questions:
        p = lookup[q["passage_id"]]
        assert q["arxiv_id"] == p["arxiv_id"]
        assert q["passage_sha256"] == fingerprint(p["text"]), q["query_id"]
        assert q["answer"] and q["answer"] in p["text"]
        assert q["question"].endswith("?") and len(tokenize(q["question"])) >= 4


def ranked_indices(scores, k):
    scores = np.asarray(scores)
    assert scores.ndim == 1 and np.isfinite(scores).all()
    return np.argsort(-scores, kind="stable")[:k].tolist()


def bm25_rankings(passages, questions, k=POOL_SIZE):
    index = BM25Okapi([tokenize(p["text"]) for p in passages], k1=1.5, b=0.75)
    rankings, seconds = [], []
    for q in questions:
        start = time.perf_counter()
        rankings.append(ranked_indices(index.get_scores(tokenize(q["question"])), k))
        seconds.append(time.perf_counter() - start)
    return {"rankings": rankings, "seconds": seconds}


def relevant_indices(passages, question):
    return {i for i, p in enumerate(passages)
            if p["arxiv_id"] == question["arxiv_id"] and question["answer"] in p["text"]}


def query_ranks(passages, questions, rankings):
    assert len(questions) == len(rankings)
    ranks = []
    for question, hits in zip(questions, rankings):
        assert len(hits) == len(set(hits)) and all(0 <= i < len(passages) for i in hits)
        relevant = relevant_indices(passages, question)
        assert relevant
        ranks.append(next((i + 1 for i, hit in enumerate(hits) if hit in relevant), np.inf))
    return np.array(ranks)


def metric_row(ranks):
    ranks = np.asarray(ranks)
    assert ranks.ndim == 1 and len(ranks) > 0
    return {**{f"Top@{k}": float(np.mean(ranks <= k)) for k in (1, 5, 10)},
            "MRR@10": float(np.mean(np.where(ranks <= 10, 1 / ranks, 0)))}


def bootstrap_delta(first, second, k=1, repeats=10000):
    first, second = np.asarray(first), np.asarray(second)
    assert first.ndim == 1 and len(first) > 0 and first.shape == second.shape
    difference = (second <= k).astype(float) - (first <= k).astype(float)
    rng = np.random.default_rng(SEED)
    means = difference[rng.integers(len(difference), size=(repeats, len(difference)))].mean(axis=1)
    return float(difference.mean()), *np.quantile(means, [0.025, 0.975]).tolist()


def device_name():
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(name, kind, device):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    cls = {"encoder": AutoModel, "generator": AutoModelForCausalLM,
           "reranker": AutoModelForSequenceClassification}[kind]
    kwargs = {"revision": REVISIONS[name], "cache_dir": ROOT / ".cache" / "models"}
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    options = {"dtype": torch.float32, "attn_implementation": "eager"}
    model = cls.from_pretrained(name, **kwargs, **options).eval()
    if device == "cpu" and any(p.data_ptr() % p.element_size() for p in model.parameters()):
        model.load_state_dict({key: value.clone() for key, value in model.state_dict().items()}, assign=True)
    return tokenizer, model.to(device)


def generate_questions(passages, count, output, batch_size=8):
    import torch

    assert not Path(output).exists(), output
    rows = question_candidates(passages, count)
    lookup = {p["passage_id"]: p for p in passages}
    device = device_name()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    tokenizer, model = load_model(GENERATOR, "generator", device)
    tokenizer.padding_side = "left"
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = []
        for row in batch:
            passage = lookup[row["passage_id"]]
            messages = [
                {"role": "system", "content": QUESTION_PROMPT},
                {"role": "user", "content": f"Title: {passage['title']}\nPassage: {passage['text']}\n"
                 f"Answer sentence: {row['answer']}"},
            ]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        inputs = tokenizer(prompts, padding=True, return_tensors="pt")
        assert inputs.input_ids.shape[1] <= 1024
        with torch.inference_mode():
            outputs = model.generate(**inputs.to(device), max_new_tokens=80, do_sample=False,
                                     temperature=None, top_p=None, top_k=None)
        outputs = outputs[:, inputs.input_ids.shape[1]:]
        for row, question in zip(batch, tokenizer.batch_decode(outputs, skip_special_tokens=True)):
            row["question"] = question.strip()
            row["review"] = "pending"
        assert any(row["question"].endswith("?") for row in batch)
        print(f"Questions: {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    write_jsonl(output, rows)


def encode(texts, tokenizer, model, device, batch_size=32):
    import torch

    vectors = []
    for start in range(0, len(texts), batch_size):
        inputs = tokenizer(texts[start:start + batch_size], padding=True, return_tensors="pt")
        assert inputs.input_ids.shape[1] <= MAX_LENGTH
        with torch.inference_mode():
            inputs = inputs.to(device)
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
    return np.concatenate(vectors)


def dense_rankings(passages, questions, device):
    tokenizer, model = load_model(BI_ENCODER, "encoder", device)
    vectors = encode([p["text"] for p in passages], tokenizer, model, device)
    rankings, seconds = [], []
    for q in questions:
        start = time.perf_counter()
        vector = encode([q["question"]], tokenizer, model, device)[0]
        rankings.append(ranked_indices(vectors @ vector, POOL_SIZE))
        seconds.append(time.perf_counter() - start)
    return {"rankings": rankings, "seconds": seconds}


def rerank(passages, questions, candidates, name, device, batch_size=32):
    import torch

    tokenizer, model = load_model(name, "reranker", device)
    rankings, seconds = [], []
    for number, (q, hits) in enumerate(zip(questions, candidates)):
        start = time.perf_counter()
        scores = []
        for offset in range(0, len(hits), batch_size):
            batch = hits[offset:offset + batch_size]
            inputs = tokenizer([q["question"]] * len(batch), [passages[i]["text"] for i in batch],
                               padding=True, return_tensors="pt")
            assert inputs.input_ids.shape[1] <= MAX_LENGTH
            with torch.inference_mode():
                scores.extend(model(**inputs.to(device)).logits.flatten().cpu().tolist())
        rankings.append([hits[i] for i in ranked_indices(scores, len(hits))])
        seconds.append(time.perf_counter() - start)
        if (number + 1) % 25 == 0:
            print(f"{name}: {number + 1}/{len(questions)}", flush=True)
    return {"rankings": rankings, "seconds": seconds}


def evaluate(passages, questions, output_dir=ROOT / "reports" / "retrieval"):
    import torch

    validate_questions(passages, questions)
    settings = {
        "corpus_sha256": fingerprint(passages), "questions_sha256": fingerprint(questions),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "models": REVISIONS, "pool_size": POOL_SIZE, "max_length": MAX_LENGTH,
        "dtype": "float32", "attention": "eager",
        "packages": {p: version(p) for p in ("torch", "transformers", "numpy", "rank-bm25")},
        "platform": platform.platform(), "device": device_name(),
    }
    directory = Path(output_dir) / fingerprint(settings)
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    results = {}
    for name in ("BM25", BI_ENCODER, *CROSS_ENCODERS):
        path = directory / (name.rsplit("/", 1)[-1] + ".json")
        if path.exists():
            result = json.loads(path.read_text())
        else:
            print(name, flush=True)
            start = time.perf_counter()
            if name == "BM25":
                result = bm25_rankings(passages, questions)
            elif name == BI_ENCODER:
                result = dense_rankings(passages, questions, settings["device"])
            else:
                result = rerank(passages, questions, results["BM25"]["rankings"], name, settings["device"])
            result["total_seconds"] = time.perf_counter() - start
            path.write_text(json.dumps(result))
        assert len(result["seconds"]) == len(questions)
        assert all(len(hits) == min(POOL_SIZE, len(passages)) for hits in result["rankings"])
        query_ranks(passages, questions, result["rankings"])
        if name in CROSS_ENCODERS:
            assert all(set(a) == set(b) for a, b in zip(result["rankings"], results["BM25"]["rankings"]))
        results[name] = result
    return settings, results


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--count", type=int, default=300)
    generate.add_argument("--output", type=Path, required=True)
    commands.add_parser("evaluate")
    args = parser.parse_args()
    records, _ = load_dataset()
    passages = build_corpus(records)
    if args.command == "generate":
        generate_questions(passages, args.count, args.output)
    else:
        questions = load_questions()
        settings, results = evaluate(passages, questions)
        mask = np.array([q["split"] == "test" for q in questions])
        print(json.dumps(settings, indent=2))
        for name, result in results.items():
            ranks = query_ranks(passages, questions, result["rankings"])
            print(name, metric_row(ranks[mask]))


if __name__ == "__main__":
    main()
