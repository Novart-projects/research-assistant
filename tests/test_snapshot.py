import json
import xml.etree.ElementTree as ET

import pytest

from scripts import collect_arxiv as arxiv


def feed(rows):
    root = ET.Element(f"{{{arxiv.NS['atom']}}}feed")
    ET.SubElement(root, f"{{{arxiv.NS['os']}}}totalResults").text = str(len(rows))
    for row in rows:
        entry = ET.SubElement(root, f"{{{arxiv.NS['atom']}}}entry")
        for key, value in {"id": "https://arxiv.org/abs/" + row["versioned_id"],
                           "title": row["title"], "summary": row["abstract"]}.items():
            ET.SubElement(entry, f"{{{arxiv.NS['atom']}}}{key}").text = value
    return ET.tostring(root, encoding="utf-8")


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(arxiv, "PAGE_SIZE", 2)
    rows = [{"arxiv_id": identifier.split("v")[0], "versioned_id": identifier,
             "title": f"Paper {i}", "abstract": f"An abstract for paper {i}.", "comment": None}
            for i, identifier in enumerate(["2503.08823v2", "2501.00684v1", "2502.00001v3"])]
    path = tmp_path / "versions.json"
    path.write_text(json.dumps({"papers": [row["versioned_id"] for row in rows],
                               "sha256": arxiv.corpus_digest(rows)}), encoding="utf-8")
    return rows, path, tmp_path / "data"


class Client:
    def __init__(self, rows):
        self.rows = {row["versioned_id"]: row for row in rows}
        self.calls = []

    def fetch(self, params):
        self.calls.append(params)
        ids = params["id_list"].split(",")
        return feed([self.rows[identifier] for identifier in reversed(ids)]), "https://example.test"


def test_cold_restore_requests_fixed_versions_and_reorders_api_rows(snapshot):
    rows, path, data_dir = snapshot
    client = Client(rows)
    arxiv.collect_snapshot(data_dir, client, path)
    restored = arxiv.load_snapshot(data_dir, path)
    assert [row["versioned_id"] for row in restored] == [row["versioned_id"] for row in rows]
    assert client.calls == [
        {"id_list": "2503.08823v2,2501.00684v1", "max_results": 2},
        {"id_list": "2502.00001v3", "max_results": 1},
    ]
    assert arxiv.corpus_digest(restored) == arxiv.corpus_digest(rows)


def test_resume_and_offline_loading_do_not_fetch_saved_pages(snapshot):
    rows, path, data_dir = snapshot
    first_path, ids = next(arxiv.snapshot_pages(data_dir, path))
    first_path.parent.mkdir(parents=True)
    first_path.write_bytes(feed(rows[:2]))
    client = Client(rows)
    arxiv.collect_snapshot(data_dir, client, path)
    assert len(client.calls) == 1 and client.calls[0]["id_list"] == rows[2]["versioned_id"]
    arxiv.load_snapshot(data_dir, path)
    client.calls.clear()
    arxiv.collect_snapshot(data_dir, client, path)
    assert not client.calls


def test_latest_version_instead_of_fixed_version_is_rejected(snapshot):
    rows, path, data_dir = snapshot
    wrong = [dict(rows[0], versioned_id="2503.08823v3"), rows[1]]
    first_path, ids = next(arxiv.snapshot_pages(data_dir, path))
    first_path.parent.mkdir(parents=True)
    first_path.write_bytes(feed(wrong))
    with pytest.raises(AssertionError):
        arxiv.load_snapshot(data_dir, path)


def test_content_change_with_same_version_fails_digest(snapshot):
    rows, path, data_dir = snapshot
    arxiv.collect_snapshot(data_dir, Client(rows), path)
    first_path, ids = next(arxiv.snapshot_pages(data_dir, path))
    first_path.write_bytes(feed([dict(rows[0], abstract="Changed abstract."), rows[1]]))
    with pytest.raises(AssertionError, match="Snapshot content differs"):
        arxiv.load_snapshot(data_dir, path)


def test_invalid_response_is_not_saved(snapshot):
    rows, path, data_dir = snapshot
    client = Client(rows)
    client.fetch = lambda params: (feed(rows[:1]), "https://example.test")
    with pytest.raises(AssertionError):
        arxiv.collect_snapshot(data_dir, client, path)
    assert not data_dir.exists()
