"""Measure whether arXiv offers the LaTeX source of each paper, and how big it is.

MEASURE ONLY: nothing is downloaded or converted. For each paper we send one HTTP HEAD
request to https://arxiv.org/src/<id>, which returns only the response headers (file type,
file name, size), never the file itself. At least MIN_DELAY_S seconds pass between requests.

How the answer is read from the headers:
  * a package (tar/gzip file) is served       -> "source package offered"
  * a PDF is served (file name 'arXiv-<id>vN.pdf') -> arXiv has no LaTeX source for this
    paper (PDF-only submission), so there is nothing to convert
  * HTTP 403/404 or similar                   -> "not offered"
Limits: we do not open the package, so "offered" does not prove that it contains a usable
.tex file, and the size is that of the whole package (figures included), not of the text.

Usage (from the project root):
    python -m gw_rag.latex_source
"""

import csv
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Callable

from gw_rag.download import PAPERS_CSV, ROOT, USER_AGENT, read_ids

MIN_DELAY_S = 3.0
RETRY_WAITS_S = [30, 60, 120]
NOTES = ROOT / "docs" / "data_notes.md"
BEGIN = "<!-- BEGIN LATEX SOURCE (python -m gw_rag.latex_source) -->"
END = "<!-- END LATEX SOURCE -->"

# Result kinds
PACKAGE = "source package offered"
PDF_ONLY = "no LaTeX source (PDF only)"
NOT_OFFERED = "not offered"
ERROR = "error"


def source_url(arxiv_id: str) -> str:
    """Old-style IDs ('gr-qc/0405045') keep their slash in the URL."""
    return f"https://arxiv.org/src/{arxiv_id}"


def fetch_head(url: str) -> tuple[int, dict[str, str]]:
    """Send a HEAD request. Returns (HTTP status, lower-cased response headers).
    HTTP errors (403, 404, 429 ...) are returned as statuses, not raised."""
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, {k.lower(): v for k, v in response.headers.items()}
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in (err.headers or {}).items()}


def classify(status: int, headers: dict[str, str]) -> dict:
    """Turn one response into {'kind', 'filename', 'content_type', 'size_bytes'}."""
    content_type = headers.get("content-type", "").split(";")[0].strip().lower()
    match = re.search(r'filename="?([^";]+)"?', headers.get("content-disposition", ""))
    filename = match.group(1) if match else ""
    size = headers.get("content-length", "")
    result = {"filename": filename, "content_type": content_type,
              "size_bytes": int(size) if size.isdigit() else None}
    if status in (403, 404, 410):
        result["kind"] = NOT_OFFERED
    elif status != 200:
        result["kind"] = ERROR
    elif content_type == "application/pdf" or filename.lower().endswith(".pdf"):
        result["kind"] = PDF_ONLY
    elif content_type.startswith("text/html"):
        result["kind"] = ERROR  # an error page, not a file
    else:
        result["kind"] = PACKAGE
    return result


def check_all(
    arxiv_ids: list[str],
    fetch: Callable[[str], tuple[int, dict[str, str]]] = fetch_head,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    min_delay_s: float = MIN_DELAY_S,
    retry_waits_s: list[int] = RETRY_WAITS_S,
) -> list[dict]:
    """Check every paper, one request at a time, at least `min_delay_s` apart.
    Returns one result dict per paper (with 'arxiv_id' and 'kind'). Rate limits (HTTP 429/503)
    are retried after a wait. `fetch`, `sleep` and `clock` are parameters so tests need no network."""
    results = []
    last_request_at: float | None = None
    for arxiv_id in arxiv_ids:
        outcome = None
        for wait in [0] + retry_waits_s:
            if last_request_at is not None and clock() - last_request_at < min_delay_s:
                sleep(min_delay_s - (clock() - last_request_at))
            if wait:
                sleep(wait)
            last_request_at = clock()
            try:
                status, headers = fetch(source_url(arxiv_id))
            except (urllib.error.URLError, TimeoutError) as err:
                outcome = {"kind": ERROR, "filename": "", "content_type": "", "size_bytes": None,
                           "detail": str(err)}
                break
            if status not in (429, 503):
                outcome = classify(status, headers)
                break
        if outcome is None:
            outcome = {"kind": ERROR, "filename": "", "content_type": "", "size_bytes": None,
                       "detail": "still rate-limited after all retries"}
        results.append({"arxiv_id": arxiv_id, **outcome})
        print(f"{arxiv_id}: {outcome['kind']}" + (f" ({outcome['size_bytes'] / 1e6:.2f} MB)" if outcome["size_bytes"] else ""))
    return results


def render_block(results: list[dict], names: dict[str, str], checked_on: str) -> str:
    """The Markdown section recorded in docs/data_notes.md (between BEGIN and END markers)."""
    counts = {k: sum(1 for r in results if r["kind"] == k) for k in (PACKAGE, PDF_ONLY, NOT_OFFERED, ERROR)}
    pkg_mb = sum(r["size_bytes"] or 0 for r in results if r["kind"] == PACKAGE) / 1e6
    lines = [BEGIN, "", "## LaTeX source availability (measured, nothing downloaded)", "",
             f"Checked on {checked_on} with one HTTP HEAD request per paper to `https://arxiv.org/src/<id>` "
             f"(headers only, at least 3 s apart). {len(results)} papers: "
             f"**{counts[PACKAGE]} offer a source package** ({pkg_mb:.1f} MB in total), "
             f"{counts[PDF_ONLY]} have no LaTeX source (arXiv serves only a PDF), "
             f"{counts[NOT_OFFERED]} not offered, {counts[ERROR]} errors.", "",
             "Limits: the packages were not opened, so \"offered\" does not prove that they contain usable `.tex` "
             "files, and the size is the whole package including figures, not the text alone. "
             "The file name shows the arXiv version the source belongs to.", "",
             "| arXiv ID | short_name | LaTeX source | size (MB) | file served |", "|---|---|---|---|---|"]
    for r in results:
        size = f"{r['size_bytes'] / 1e6:.2f}" if r["size_bytes"] is not None else "–"
        lines.append(f"| {r['arxiv_id']} | {names.get(r['arxiv_id'], '')} | {r['kind']} | {size} | "
                     f"{r['filename'] or r.get('detail', '–')} |")
    lines += ["", END]
    return "\n".join(lines) + "\n"


def update_notes(notes_path: Path, block: str) -> None:
    """Insert the block at the end of the notes file, or replace the previous block in place."""
    text = notes_path.read_text(encoding="utf-8") if notes_path.exists() else ""
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        tail = rest.split(END, 1)[1].lstrip("\n")
        text = head + block + (("\n" + tail) if tail else "")
    else:
        text = text.rstrip("\n") + ("\n\n" if text else "") + block
    notes_path.write_text(text, encoding="utf-8")


def main() -> int:
    ids = read_ids(PAPERS_CSV)
    with PAPERS_CSV.open(newline="", encoding="utf-8") as f:
        names = {r["arxiv_id"].strip(): r["short_name"] for r in csv.DictReader(f)}
    print(f"Checking {len(ids)} papers (HEAD requests, at least {MIN_DELAY_S:.0f} s apart)...")
    results = check_all(ids)
    update_notes(NOTES, render_block(results, names, date.today().isoformat()))
    print(f"Recorded in {NOTES.relative_to(ROOT)}")
    return 1 if any(r["kind"] == ERROR for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
