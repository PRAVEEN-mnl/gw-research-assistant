"""Tests for gw_rag.latex_source. No network, no waiting: the HTTP call, sleep and clock are faked."""

import urllib.error

from gw_rag.latex_source import (BEGIN, END, ERROR, NOT_OFFERED, PACKAGE, PDF_ONLY, check_all, classify,
                                 render_block, source_url, update_notes)

TARBALL = {"content-type": "application/x-eprint-tar", "content-length": "2500000",
           "content-disposition": 'attachment; filename="arXiv-2111.03606v3.tar.gz"'}
PDF = {"content-type": "application/pdf", "content-length": "935476",
       "content-disposition": 'attachment; filename="arXiv-1602.03837v1.pdf"'}


class FakeWorld:
    def __init__(self, responses=None):
        self.now, self.request_times, self.urls, self.sleeps = 1000.0, [], [], []
        self.responses = responses or {}  # url -> list of (status, headers) returned in turn

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def fetch(self, url):
        self.request_times.append(self.now)
        self.urls.append(url)
        queue = self.responses.get(url)
        return queue.pop(0) if queue else (200, TARBALL)


def run(ids, world, **kwargs):
    return check_all(ids, fetch=world.fetch, sleep=world.sleep, clock=world.clock, **kwargs)


def test_source_url_keeps_old_style_slash():
    assert source_url("1602.03837") == "https://arxiv.org/src/1602.03837"
    assert source_url("gr-qc/0405045") == "https://arxiv.org/src/gr-qc/0405045"


def test_classify_package_pdf_and_missing():
    package = classify(200, TARBALL)
    assert (package["kind"], package["size_bytes"], package["filename"]) == (PACKAGE, 2500000, "arXiv-2111.03606v3.tar.gz")
    assert classify(200, PDF)["kind"] == PDF_ONLY  # arXiv serves the PDF when there is no TeX source
    assert classify(404, {})["kind"] == NOT_OFFERED and classify(403, {})["kind"] == NOT_OFFERED
    assert classify(500, {})["kind"] == ERROR
    assert classify(200, {"content-type": "text/html; charset=utf-8"})["kind"] == ERROR  # an error page
    assert classify(200, {"content-type": "application/gzip"})["size_bytes"] is None  # no length header


def test_every_paper_is_checked_in_order_with_a_head_request_url():
    world = FakeWorld({"https://arxiv.org/src/2.2": [(200, PDF)]})
    results = run(["1.1", "2.2", "3.3"], world)
    assert [(r["arxiv_id"], r["kind"]) for r in results] == [("1.1", PACKAGE), ("2.2", PDF_ONLY), ("3.3", PACKAGE)]
    assert world.urls == ["https://arxiv.org/src/1.1", "https://arxiv.org/src/2.2", "https://arxiv.org/src/3.3"]


def test_at_least_three_seconds_between_requests():
    world = FakeWorld()
    run(["1.1", "2.2", "3.3", "4.4"], world)
    gaps = [b - a for a, b in zip(world.request_times, world.request_times[1:])]
    assert len(gaps) == 3 and all(g >= 3.0 for g in gaps)


def test_rate_limit_is_retried_then_succeeds():
    world = FakeWorld({"https://arxiv.org/src/1.1": [(429, {}), (503, {}), (200, TARBALL)]})
    results = run(["1.1"], world, retry_waits_s=[30, 60])
    assert results[0]["kind"] == PACKAGE and len(world.urls) == 3
    assert 30 in world.sleeps and 60 in world.sleeps


def test_gives_up_after_all_retries_and_continues():
    world = FakeWorld({"https://arxiv.org/src/1.1": [(429, {})] * 5})
    results = run(["1.1", "2.2"], world, retry_waits_s=[30])
    assert results[0]["kind"] == ERROR and "rate-limited" in results[0]["detail"]
    assert results[1]["kind"] == PACKAGE  # one failure does not stop the rest


def test_network_error_is_recorded_not_raised():
    def broken_fetch(url):
        raise urllib.error.URLError("no route")
    results = check_all(["1.1"], fetch=broken_fetch, sleep=lambda s: None, clock=lambda: 0.0)
    assert results[0]["kind"] == ERROR and "no route" in results[0]["detail"]


def test_report_block_counts_and_table():
    results = [{"arxiv_id": "1.1", **classify(200, TARBALL)}, {"arxiv_id": "2.2", **classify(200, PDF)},
               {"arxiv_id": "3.3", **classify(404, {})}]
    block = render_block(results, {"1.1": "Paper-A", "2.2": "Paper-B"}, "2026-01-01")
    assert block.startswith(BEGIN) and block.rstrip().endswith(END)
    assert "1 offer a source package" in block and "1 have no LaTeX source" in block and "1 not offered" in block
    assert "| 1.1 | Paper-A | source package offered | 2.50 | arXiv-2111.03606v3.tar.gz |" in block
    assert "| 3.3 |  | not offered | – | – |" in block


def test_update_notes_appends_then_replaces_in_place(tmp_path):
    notes = tmp_path / "data_notes.md"
    notes.write_text("# Notes\n\nkeep this\n")
    update_notes(notes, f"{BEGIN}\nfirst\n{END}\n")
    update_notes(notes, f"{BEGIN}\nsecond\n{END}\n")
    text = notes.read_text()
    assert text.count(BEGIN) == 1 and "second" in text and "first" not in text
    assert text.startswith("# Notes\n\nkeep this\n")
    update_notes(tmp_path / "new.md", f"{BEGIN}\nx\n{END}\n")  # a missing file is created
    assert (tmp_path / "new.md").read_text().startswith(BEGIN)
