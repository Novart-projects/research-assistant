import hashlib
from tempfile import NamedTemporaryFile
from pathlib import Path

import requests

from app.search import MODEL, MODEL_DIR
from scripts.collect_arxiv import ArxivClient, DATA_DIR, collect_snapshot
from scripts.retrieval import REVISIONS

FILES = {
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "onnx/model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = MODEL_DIR / Path(name).name
        if target.exists() and checksum(target) == expected:
            continue
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISIONS[MODEL]}/{name}"
        with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as temp:
            path = Path(temp.name)
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with path.open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
            if checksum(path) != expected:
                raise ValueError(f"Unexpected checksum for {name}")
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    collect_snapshot(DATA_DIR, ArxivClient())
    download_model()
