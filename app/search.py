import numpy as np
import onnxruntime as ort
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from scripts.collect_arxiv import DATA_DIR, load_snapshot
from scripts.retrieval import CROSS_ENCODERS, MAX_LENGTH, POOL_SIZE, build_corpus, ranked_indices, tokenize

MODEL = CROSS_ENCODERS[1]
MODEL_DIR = DATA_DIR / "minilm-l6"


class PaperSearch:
    def __init__(self, passages, tokenizer, model):
        self.passages = passages
        self.index = BM25Okapi([tokenize(p["text"]) for p in passages], k1=1.5, b=0.75)
        self.tokenizer = tokenizer
        self.model = model

    @classmethod
    def load(cls):
        tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        tokenizer.enable_truncation(max_length=MAX_LENGTH)
        tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        model = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), sess_options=options,
                                     providers=["CPUExecutionProvider"])
        return cls(build_corpus(load_snapshot()), tokenizer, model)

    def search(self, question, top_k):
        candidates = ranked_indices(self.index.get_scores(tokenize(question)), POOL_SIZE)
        scores = []
        for start in range(0, len(candidates), 16):
            batch = candidates[start:start + 16]
            pairs = [(question, self.passages[i]["text"]) for i in batch]
            tokens = self.tokenizer.encode_batch(pairs)
            inputs = {
                "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
                "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64),
            }
            logits, = self.model.run(None, inputs)
            scores.extend(logits.ravel().tolist())

        hits = []
        for i in ranked_indices(scores, top_k):
            passage = self.passages[candidates[i]]
            hits.append({"passage_id": passage["passage_id"], "arxiv_id": passage["arxiv_id"],
                         "title": passage["title"], "text": passage["text"], "score": scores[i],
                         "url": f"https://arxiv.org/abs/{passage['versioned_id']}"})
        return hits
