"""Tests for gw_rag.download. No network: `fetch`, `sleep` and `clock` are faked."""

import csv

from gw_rag.download import download_all, local_path, parse_version, pdf_url, read_ids

FAKE_PDF = b"%PDF-1.4\nfake test content"


class FakeWorld:
    """Fake network + clock. Records every request time and every sleep."""

    def __init__(self, responses=None):
        self.now = 1000.0
        self.request_times = []
        self.requested_urls = []
        self.sleeps = []
        self.responses = responses or {}  # url -> list of (body, rate_limited) to return in turn

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def fetch(self, url):
        self.request_times.append(self.now)
        self.requested_urls.append(url)
        queue = self.responses.get(url)
        if queue:
            return queue.pop(0)
        return FAKE_PDF, None, "v2"


def run(ids, tmp_path, world, **kwargs):
    return download_all(ids, tmp_path, fetch=world.fetch, sleep=world.sleep, clock=world.clock, **kwargs)


def test_url_and_path_for_new_and_old_style_ids(tmp_path):
    assert pdf_url("1602.03837") == "https://arxiv.org/pdf/1602.03837"
    assert pdf_url("gr-qc/0405045") == "https://arxiv.org/pdf/gr-qc/0405045"
    assert local_path(tmp_path, "gr-qc/0405045").name == "gr-qc_0405045.pdf"


def test_read_ids(tmp_path):
    csv_path = tmp_path / "papers.csv"
    csv_path.write_text("arxiv_id,short_name,why_included\n1602.03837,A,x\n gr-qc/0405045 ,B,y\n")
    assert read_ids(csv_path) == ["1602.03837", "gr-qc/0405045"]


def test_downloads_files_and_writes_manifest(tmp_path):
    result = run(["1602.03837", "gr-qc/0405045"], tmp_path, FakeWorld())
    assert result["downloaded"] == ["1602.03837", "gr-qc/0405045"]
    assert (tmp_path / "1602.03837.pdf").read_bytes() == FAKE_PDF
    assert (tmp_path / "gr-qc_0405045.pdf").exists()
    rows = list(csv.DictReader((tmp_path / "manifest.csv").open()))
    assert [r["arxiv_id"] for r in rows] == ["1602.03837", "gr-qc/0405045"]
    assert rows[0]["bytes"] == str(len(FAKE_PDF))
    assert rows[0]["version"] == "v2"
    assert not list(tmp_path.glob("*.part"))  # no temporary files left behind


def test_restart_skips_existing_files(tmp_path):
    (tmp_path / "1602.03837.pdf").write_bytes(FAKE_PDF)
    world = FakeWorld()
    result = run(["1602.03837", "1710.05832"], tmp_path, world)
    assert result["skipped"] == ["1602.03837"]
    assert result["downloaded"] == ["1710.05832"]
    assert world.requested_urls == ["https://arxiv.org/pdf/1710.05832"]  # no request for the existing one


def test_empty_leftover_file_is_downloaded_again(tmp_path):
    (tmp_path / "1602.03837.pdf").write_bytes(b"")
    result = run(["1602.03837"], tmp_path, FakeWorld())
    assert result["downloaded"] == ["1602.03837"]


def test_at_least_three_seconds_between_requests(tmp_path):
    world = FakeWorld()
    run(["1.1", "2.2", "3.3"], tmp_path, world)
    gaps = [b - a for a, b in zip(world.request_times, world.request_times[1:])]
    assert len(gaps) == 2 and all(g >= 3.0 for g in gaps)


def test_no_waiting_when_everything_is_skipped(tmp_path):
    (tmp_path / "1.1.pdf").write_bytes(FAKE_PDF)
    (tmp_path / "2.2.pdf").write_bytes(FAKE_PDF)
    world = FakeWorld()
    run(["1.1", "2.2"], tmp_path, world)
    assert world.sleeps == [] and world.requested_urls == []


def test_html_error_page_is_rejected_not_saved(tmp_path):
    world = FakeWorld({"https://arxiv.org/pdf/1.1": [(b"<html>error</html>", None, "unknown")]})
    result = run(["1.1", "2.2"], tmp_path, world)
    assert result["failed"] == ["1.1"]
    assert result["downloaded"] == ["2.2"]  # one failure does not stop the rest
    assert not (tmp_path / "1.1.pdf").exists()


def test_rate_limit_is_retried_then_succeeds(tmp_path):
    world = FakeWorld({"https://arxiv.org/pdf/1.1": [(b"", 0, "unknown"), (b"", 5, "unknown"), (FAKE_PDF, None, "v1")]})
    result = run(["1.1"], tmp_path, world, retry_waits_s=[30, 60])
    assert result["downloaded"] == ["1.1"]
    assert len(world.requested_urls) == 3
    assert 30 in world.sleeps and 60 in world.sleeps


def test_gives_up_after_all_retries(tmp_path):
    world = FakeWorld({"https://arxiv.org/pdf/1.1": [(b"", 0, "unknown")] * 5})
    result = run(["1.1"], tmp_path, world, retry_waits_s=[30])
    assert result["failed"] == ["1.1"]
    assert len(world.requested_urls) == 2  # first try + one retry


def test_parse_version():
    assert parse_version('inline; filename="2403.10439v3.pdf"') == "v3"
    assert parse_version('inline; filename="gr-qc0405045v12.pdf"') == "v12"
    assert parse_version(None) == "unknown"
    assert parse_version("attachment") == "unknown"
