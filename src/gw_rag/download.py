"""Download the paper PDFs listed in data/papers.csv from arXiv.

Design goals:
  * Polite: at least MIN_DELAY_S seconds between requests (arXiv asks for 3 s).
  * Safe to stop and restart: files already on disk are skipped, and each file is
    written to a temporary ".part" file and renamed only when complete, so a
    crash or Ctrl-C never leaves a half-written PDF that looks finished.
  * Checked: a download is accepted only if it looks like a PDF (starts with
    "%PDF"); an HTML error page is rejected, not saved.

Usage (from the project root):
    python -m gw_rag.download
"""

import csv
import hashlib
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

MIN_DELAY_S = 3.0  # arXiv asks for no more than one request every 3 seconds
RETRY_WAITS_S = [30, 60, 120]  # extra waits after HTTP 429 / 503
USER_AGENT = "gw-research-assistant/0.1 (personal research project; PDF download)"

ROOT = Path(__file__).resolve().parents[2]
PAPERS_CSV = ROOT / "data" / "papers.csv"
RAW_DIR = ROOT / "data" / "raw"


class DownloadError(Exception):
    """A paper could not be downloaded (after retries) or was not a valid PDF."""


def pdf_url(arxiv_id: str) -> str:
    """URL of the latest PDF version. Old-style IDs ('gr-qc/0405045') keep their slash."""
    return f"https://arxiv.org/pdf/{arxiv_id}"


def local_path(raw_dir: Path, arxiv_id: str) -> Path:
    """Where the PDF is stored. The slash of old-style IDs becomes '_' so it is one filename."""
    return raw_dir / f"{arxiv_id.replace('/', '_')}.pdf"


def read_ids(papers_csv: Path) -> list[str]:
    """Read the arxiv_id column of the paper list."""
    with papers_csv.open(newline="", encoding="utf-8") as f:
        return [row["arxiv_id"].strip() for row in csv.DictReader(f)]


def parse_version(content_disposition: str | None) -> str:
    """Extract the arXiv version from a header like 'inline; filename="2403.10439v3.pdf"'.

    Returns e.g. 'v3', or 'unknown' if the header is missing or unexpected (we record
    that honestly instead of guessing).
    """
    match = re.search(r'filename="?[^"]*?(v\d+)\.pdf', content_disposition or "")
    return match.group(1) if match else "unknown"


def fetch_pdf_bytes(url: str) -> tuple[bytes, int | None, str]:
    """Fetch one URL. Returns (body, retry_after_seconds_if_rate_limited_else_None, version).

    `version` comes from the server's Content-Disposition header (e.g. 'v3').
    Raises urllib.error.HTTPError for errors other than 429/503.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            version = parse_version(response.headers.get("Content-Disposition"))
            return response.read(), None, version
    except urllib.error.HTTPError as err:
        if err.code in (429, 503):
            retry_after = err.headers.get("Retry-After") if err.headers else None
            return b"", int(retry_after) if retry_after and retry_after.isdigit() else 0, "unknown"
        raise


def download_all(
    arxiv_ids: list[str],
    raw_dir: Path,
    fetch: Callable[[str], tuple[bytes, int | None, str]] = fetch_pdf_bytes,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    min_delay_s: float = MIN_DELAY_S,
    retry_waits_s: list[int] = RETRY_WAITS_S,
) -> dict[str, list[str]]:
    """Download every missing PDF into raw_dir. Returns ids grouped as
    {'downloaded': [...], 'skipped': [...], 'failed': [...]}.

    `fetch`, `sleep` and `clock` are parameters only so tests can run with no network
    and no waiting.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[str]] = {"downloaded": [], "skipped": [], "failed": []}
    last_request_at: float | None = None

    for arxiv_id in arxiv_ids:
        target = local_path(raw_dir, arxiv_id)
        if target.exists() and target.stat().st_size > 0:
            result["skipped"].append(arxiv_id)
            continue

        try:
            for wait in [0] + retry_waits_s:
                # Never start a request less than min_delay_s after the previous one.
                if last_request_at is not None:
                    gap = clock() - last_request_at
                    if gap < min_delay_s:
                        sleep(min_delay_s - gap)
                if wait:
                    sleep(wait)
                last_request_at = clock()
                body, rate_limited, version = fetch(pdf_url(arxiv_id))
                if rate_limited is None:
                    break
                if rate_limited:  # server told us how long to wait
                    sleep(rate_limited)
            else:
                raise DownloadError("still rate-limited after all retries")

            if not body.startswith(b"%PDF"):
                raise DownloadError("response is not a PDF (no %PDF header)")

            # Write to a temporary file, then rename: the final name only ever
            # refers to a complete file.
            partial = target.with_suffix(".pdf.part")
            partial.write_bytes(body)
            partial.replace(target)
            _append_manifest(raw_dir, arxiv_id, version, target.name, body)
            result["downloaded"].append(arxiv_id)
            print(f"downloaded {arxiv_id}{version} ({len(body) / 1e6:.1f} MB)")
        except (DownloadError, urllib.error.URLError, TimeoutError) as err:
            result["failed"].append(arxiv_id)
            print(f"FAILED {arxiv_id}: {err}", file=sys.stderr)

    return result


def _append_manifest(raw_dir: Path, arxiv_id: str, version: str, filename: str, body: bytes) -> None:
    """Record what was downloaded and when (arXiv PDFs can be updated to new versions,
    so the version, hash and date make the corpus reproducible)."""
    manifest = raw_dir / "manifest.csv"
    is_new = not manifest.exists()
    with manifest.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["arxiv_id", "version", "filename", "bytes", "sha256", "downloaded_utc"])
        writer.writerow([
            arxiv_id, version, filename, len(body), hashlib.sha256(body).hexdigest(),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ])


def main() -> int:
    ids = read_ids(PAPERS_CSV)
    print(f"{len(ids)} papers listed; saving PDFs to {RAW_DIR.relative_to(ROOT)}/")
    result = download_all(ids, RAW_DIR)
    print(
        f"done: {len(result['downloaded'])} downloaded, "
        f"{len(result['skipped'])} already present, {len(result['failed'])} failed"
    )
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
