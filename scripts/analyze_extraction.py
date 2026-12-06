"""Measure the quality of the raw PDF text extraction and write docs/data_notes.md.

MEASURE ONLY: nothing is cleaned or fixed here. For every paper it checks
  * pages with very little text (full-page figures),
  * two-column reading order (do lines from the two columns get mixed?),
  * broken characters / equation fragments,
  * table-like pages and figure/table captions,
  * repeated headers/footers, page numbers, line numbers, arXiv stamp,
  * where the reference list and the long author lists start.

The PDFs are processed one at a time (8 GB RAM). The generated part of
docs/data_notes.md lies between two marker lines; text you write above or below the
markers is kept when this script is re-run.

Usage (from the project root, after `python -m gw_rag.extract`):
    python scripts/analyze_extraction.py
"""

import csv
import re
from collections import Counter
from pathlib import Path

import pymupdf

from gw_rag.download import PAPERS_CSV, RAW_DIR, ROOT, local_path
from gw_rag.extract import PROCESSED_DIR, processed_path, read_jsonl

NOTES = ROOT / "docs" / "data_notes.md"
BEGIN = "<!-- BEGIN GENERATED (scripts/analyze_extraction.py) -->"
END = "<!-- END GENERATED -->"

PROSE_MIN_CHARS = 25         # only lines this long count as running text for the column test
LOW_TEXT_CHARS = 300          # a page with fewer characters is "low text"
MARGIN = 0.07                 # top/bottom 7% of the page height = header/footer zone
LEFT_MARGIN = 0.10            # left 10% of the page width = line-number zone
HEADER_REPEAT_FRACTION = 0.30  # same (digit-normalised) margin line on >=30% of pages
SWITCH_FLAG = 6               # a 2-column page with >= this many left<->right switches is suspect
                              # (1 is normal; 2-5 = captions/figure text placed out of order)

# Author lists: "K. G. Arun,43 H. Asada,44" (name directly followed by an affiliation number)
AUTHOR_AFFNUM_RE = re.compile(r"[A-Z]\.(?: [A-Z]\.)* [A-Z][\w'`´-]+,\s?\d{1,3}(?!\d)")
# ... and affiliation lines like "1LIGO Laboratory, California Institute of Technology ..."
AFFIL_LINE_RE = re.compile(r"^\d{1,3}\s?[A-Z].*(Universit|Institut|Laborator|Observator|Department|Dipartimento|INFN|CNRS|Max-Planck|Cent(?:er|re))")
# Reference-list pages are dense in journal markers; ordinary body pages are not.
REF_MARKER_RE = re.compile(
    r"arXiv:\s?\d|Phys\. ?Rev\.?(?: ?[A-Z][a-z]*\.?)?,? ?\d|ApJ[LS]?\.?,? ?\d|MNRAS,? ?\d|A&A,? ?\d|"
    r"Class\. ?Quantum ?Grav\w*\.?,? ?\d|Rev\. ?Mod\. ?Phys\.?,? ?\d|Living Rev\w*\.?,? ?\d|doi:|JCAP|Gen\. ?Relativ\w*\.? ?Gravit\w*")
REF_HEADING_RE = re.compile(r"^\s*(?:[IVX]+\.\s*)?(REFERENCES|References|Bibliography|BIBLIOGRAPHY)\s*$|^\s*\[1\]\s")
# Second signal for citation styles without journal+number markers: numbered entries "[9] G. S. Davies, ..."
REF_ENTRY_RE = re.compile(r"^\[(\d{1,3})\]\s+[A-Z]")
REF_ENTRIES_PER_PAGE = 5
REF_MARKERS_PER_PAGE = 5
AUTHOR_AFFNUM_PER_PAGE = 15
AFFIL_LINES_PER_PAGE = 8
CAPTION_RE = re.compile(r"^\s*(FIG\.|Fig\.|FIGURE|Figure|TABLE|Table)\s*[IVX\d]+", re.I)
NUMERIC_RE = re.compile(r"^[\d\s.,;:()\[\]+\-–−±×%/<>]*$")
PUA_RE = re.compile("[-]")
DETACHED_ACCENT_RE = re.compile(r"[A-Za-z][´`¨ˆ˜¸][A-Za-z]")  # "Andri´c": accent not combined with letter
GLUED_RE = re.compile(r"(?<![\w/.@-])[A-Za-z]{22,}(?![\w/.@-])")
EQ_LOOKALIKES = "¼ðÞ"  # APS fonts: "=" comes out as ¼, "(" as ð, ")" as Þ
PLUS_LOOKALIKE = "þ"  # U+00FE, appears where the font maps '+' badly (e.g. 410þ160)


def page_lines(page) -> list[dict]:
    """All text lines of a page, in extraction order, with their bounding boxes."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                x0, y0, x1, y1 = line["bbox"]
                lines.append({"text": text, "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    return lines


def column_switches(lines: list[dict], width: float, height: float) -> tuple[bool, int]:
    """(is_two_column, number of left<->right switches in extraction order).

    Full-width lines and the header/footer zones are ignored (PDF producers often emit
    the running header last, which is not a reading-order problem). A correctly ordered
    2-column page reads the whole left column and then the whole right column: 1 switch.
    A figure caption placed after the text adds 1-2 more; real line-by-line mixing of
    the two columns gives many switches.
    """
    mid = width / 2
    sides = []
    for ln in lines:
        if ln["x1"] - ln["x0"] > 0.6 * width:
            continue
        if ln["y1"] < MARGIN * height or ln["y0"] > (1 - MARGIN) * height:
            continue
        if len(ln["text"]) < PROSE_MIN_CHARS:  # skip table cells, figure labels, equation bits
            continue
        if ln["x1"] <= mid + 8:
            sides.append(0)
        elif ln["x0"] >= mid - 8:
            sides.append(1)
    if sides.count(0) < 8 or sides.count(1) < 8:
        return False, 0
    return True, sum(1 for a, b in zip(sides, sides[1:]) if a != b)


def transition_excerpt(lines: list[dict], width: float, height: float, k: int = 6) -> str:
    """Show the lines around the point where extraction moves from the left column to the
    right one, each tagged L/R with its x position, to make the reading order visible."""
    mid = width / 2
    body = [ln for ln in lines
            if len(ln["text"]) >= PROSE_MIN_CHARS and ln["x1"] - ln["x0"] <= 0.6 * width
            and MARGIN * height <= ln["y0"] <= (1 - MARGIN) * height]
    tags = ["L" if ln["x1"] <= mid + 8 else "R" if ln["x0"] >= mid - 8 else "F" for ln in body]
    cut = next((i for i in range(1, len(tags)) if tags[i - 1] == "L" and tags[i] == "R"), len(body) // 2)
    return "\n".join(f"{tags[i]} x={ln['x0']:3.0f} y={ln['y0']:3.0f}  {ln['text'][:70]}"
                     for i, ln in enumerate(body) if cut - k <= i < cut + k) + "\n"

def one_word_line_run(texts: list[str], min_run: int = 6) -> int | None:
    """Index where a run of >= min_run consecutive single-plain-word lines starts
    (typical of justified text extracted one word per line), else None."""
    run = 0
    for i, t in enumerate(texts):
        run = run + 1 if re.fullmatch(r"[A-Za-z][a-z]{2,}[,.;]?", t) else 0
        if run >= min_run:
            return i - run + 1
    return None


def densest_window(flags: list[bool], size: int) -> int:
    """Start index of the window of `size` lines containing the most True flags."""
    best, best_start = -1, 0
    for start in range(max(1, len(flags) - size + 1)):
        score = sum(flags[start:start + size])
        if score > best:
            best, best_start = score, start
    return best_start


def excerpt(texts: list[str], start: int, size: int) -> str:
    return "\n".join(texts[max(0, start): max(0, start) + size])


def analyse_paper(arxiv_id: str) -> tuple[dict, dict]:
    """Return (metrics for the table, candidate example pages)."""
    pages_text = read_jsonl(processed_path(PROCESSED_DIR, arxiv_id))
    n_pages = len(pages_text)
    m = {
        "arxiv_id": arxiv_id, "pages": n_pages,
        "chars": sum(len(p["text"]) for p in pages_text),
        "low_text_pages": [], "two_col_pages": 0, "col_flagged": [], "col_switches": {},
        "fffd": 0, "pua": 0, "plus_lookalike": 0, "eq_lookalike": 0, "glued_words": 0, "detached_accent": 0,
        "short_line_frac": 0.0, "one_word_line_pages": [],
        "table_like_pages": [], "captions": 0, "numeric_lines": 0, "total_lines": 0,
        "repeated_margin": [], "page_number_lines": 0, "line_number_lines": 0, "arxiv_stamp": 0,
        "ref_pages": [], "refs_start": None, "refs_end": None, "author_pages": [], "odd_examples": [],
    }
    ex = {"col_flag": None, "col_ok": None, "equation": None, "table": None, "caption": None,
          "one_word": None}
    margin_counter: Counter = Counter()
    short_lines = 0

    with pymupdf.open(local_path(RAW_DIR, arxiv_id)) as doc:
        for page, rec in zip(doc, pages_text):
            number, text = rec["page"], rec["text"]
            lines = page_lines(page)
            texts = [ln["text"] for ln in lines]
            width, height = page.rect.width, page.rect.height
            m["total_lines"] += len(texts)

            if len(text.strip()) < LOW_TEXT_CHARS:
                m["low_text_pages"].append(number)

            # --- two-column reading order
            two_col, switches = column_switches(lines, width, height)
            if two_col:
                m["two_col_pages"] += 1
                m["col_switches"][number] = switches
                if switches >= SWITCH_FLAG:
                    m["col_flagged"].append(number)
                    if ex["col_flag"] is None or switches > ex["col_flag"][2]:
                        ex["col_flag"] = (arxiv_id, number, switches, "\n".join(texts[:30]))
                elif ex["col_ok"] is None and number > 1 and switches == 1:
                    ex["col_ok"] = (arxiv_id, number, switches, transition_excerpt(lines, width, height))

            # --- broken characters and equation fragments
            for kind, rx in (("replacement/private-use glyph", re.compile("[�-]")),
                             ("'þ' for '+'", re.compile(PLUS_LOOKALIKE)),
                             ("detached accent", DETACHED_ACCENT_RE)):
                hit = rx.search(text)
                if hit and kind not in {k for k, *_ in m["odd_examples"]}:
                    lo, hi = max(0, hit.start() - 35), hit.end() + 35
                    m["odd_examples"].append((kind, number, " ".join(text[lo:hi].split())))
            m["fffd"] += text.count("�")
            m["pua"] += len(PUA_RE.findall(text))
            m["plus_lookalike"] += text.count(PLUS_LOOKALIKE)
            m["detached_accent"] += len(DETACHED_ACCENT_RE.findall(text))
            n_short = sum(1 for t in texts if len(t) <= 2)
            short_lines += n_short
            # Equation symbols that PDF fonts map to the wrong characters: '¼' for '=', 'ð' 'Þ' for '(' ')'
            eq_marks = sum(text.count(ch) for ch in EQ_LOOKALIKES)
            m["eq_lookalike"] += eq_marks
            # Words run together without spaces (22+ letters in a row; real words are shorter)
            m["glued_words"] += len(GLUED_RE.findall(text))
            if eq_marks >= 5 and (ex["equation"] is None or eq_marks > ex["equation"][2]):
                first = next((i for i, x in enumerate(texts) if any(ch in x for ch in EQ_LOOKALIKES)), 0)
                ex["equation"] = (arxiv_id, number, eq_marks, excerpt(texts, first - 4, 18))
            run_start = one_word_line_run(texts)
            if run_start is not None:
                m["one_word_line_pages"].append(number)
                if ex["one_word"] is None:
                    ex["one_word"] = (arxiv_id, number, 0, excerpt(texts, run_start - 4, 20))

            # --- tables and captions
            numeric = sum(1 for t in texts if NUMERIC_RE.fullmatch(t))
            m["numeric_lines"] += numeric
            if len(texts) >= 30 and numeric / len(texts) > 0.5:
                m["table_like_pages"].append(number)
                if ex["table"] is None and any(re.match(r"(TABLE|Table) ?[IVX\d]", x) for x in texts):
                    start = densest_window([bool(NUMERIC_RE.fullmatch(x)) for x in texts], 30)
                    ex["table"] = (arxiv_id, number, 0, excerpt(texts, start - 2, 32))
            captions = [t for t in texts if CAPTION_RE.match(t)]
            m["captions"] += len(captions)
            if captions and ex["caption"] is None and number > 1:
                i = texts.index(captions[0])
                ex["caption"] = (arxiv_id, number, 0, "\n".join(texts[max(0, i - 3): i + 6]))

            # --- headers / footers / page and line numbers
            for ln in lines:
                t = ln["text"]
                if ln["y1"] < MARGIN * height or ln["y0"] > (1 - MARGIN) * height:
                    margin_counter[(re.sub(r"\d+", "#", t))] += 1
                    if re.fullmatch(r"\d{1,4}", t):
                        m["page_number_lines"] += 1
                elif ln["x1"] < LEFT_MARGIN * width and re.fullmatch(r"\d{1,4}", t):
                    m["line_number_lines"] += 1
            m["arxiv_stamp"] += text.count(f"arXiv:{arxiv_id}v")  # the paper's own stamp, not cited IDs

            # --- reference-list pages (dense in journal markers)
            entry_numbers = {mt.group(1) for mt in (REF_ENTRY_RE.match(ln) for ln in texts) if mt}
            if len(REF_MARKER_RE.findall(text)) >= REF_MARKERS_PER_PAGE or len(entry_numbers) >= REF_ENTRIES_PER_PAGE:
                m["ref_pages"].append(number)
            # --- long author/affiliation list pages
            if (len(AUTHOR_AFFNUM_RE.findall(text)) >= AUTHOR_AFFNUM_PER_PAGE
                    or sum(1 for ln in texts if AFFIL_LINE_RE.match(ln)) >= AFFIL_LINES_PER_PAGE):
                m["author_pages"].append(number)

    # The reference list = the longest run of consecutive reference-like pages.
    best, run = [], []
    for number in m["ref_pages"]:
        run = run + [number] if run and number == run[-1] + 1 else [number]
        if len(run) > len(best):
            best = run
    if best:
        m["refs_start"], m["refs_end"] = best[0], best[-1]
        # A list that starts at the bottom of the previous page (heading or "[1]") begins there.
        if best[0] > 1 and any(REF_HEADING_RE.match(ln) for ln in pages_text[best[0] - 2]["text"].splitlines()):
            m["refs_start"] = best[0] - 1

    threshold = max(3, HEADER_REPEAT_FRACTION * n_pages)
    m["repeated_margin"] = [(t, c) for t, c in margin_counter.most_common(5) if c >= threshold and t.strip("# ")]
    m["short_line_frac"] = short_lines / max(1, m["total_lines"])
    return m, ex


def ranges(pages: list[int]) -> str:
    """[1,2,3,7,9,10] -> '1-3, 7, 9-10'"""
    out, start = [], None
    for i, p in enumerate(pages):
        if start is None:
            start = prev = p
        elif p == prev + 1:
            prev = p
        else:
            out.append((start, prev)); start = prev = p
        if i == len(pages) - 1:
            out.append((start, prev))
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out) or "–"


def problems(m: dict) -> str:
    """One short human-readable summary of what looks wrong for this paper."""
    notes = []
    if m["col_flagged"]:
        notes.append(f"column order suspect p.{ranges(m['col_flagged'])}")
    if m["one_word_line_pages"]:
        notes.append(f"one-word-per-line text p.{ranges(m['one_word_line_pages'])}")
    if m["plus_lookalike"]:
        notes.append(f"'þ' for '+' x{m['plus_lookalike']}")
    if m["glued_words"]:
        notes.append(f"glued words x{m['glued_words']}")
    if m["eq_lookalike"]:
        notes.append(f"'¼ðÞ' for '=()' x{m['eq_lookalike']}")
    if m["detached_accent"]:
        notes.append(f"detached accents x{m['detached_accent']}")
    if m["fffd"] or m["pua"]:
        notes.append(f"unknown glyphs x{m['fffd'] + m['pua']}")
    if m["table_like_pages"]:
        notes.append(f"table-like pages {len(m['table_like_pages'])}")
    if m["line_number_lines"] > 50:
        notes.append(f"line numbers in text x{m['line_number_lines']}")
    if m["arxiv_stamp"]:
        notes.append("arXiv stamp in text")
    return "; ".join(notes) or "none detected"


def render(metrics: list[dict], examples: dict) -> str:
    out = [BEGIN, "", "## Per-paper measurements (raw PyMuPDF extraction, nothing fixed)", "",
           "`low` = pages with < %d characters. `col flagged / 2-col` = two-column pages whose line order "
           "switches left/right >= %d times. `refs` = pages of the reference list (longest run of pages dense in journal markers). `author pages` = pages "
           "that look like long author/affiliation lists (affiliation lines or 'Name,12' patterns). `odd chars` = replacement/private-use glyphs, 'þ', '¼ðÞ' "
           "and detached accents. `short lines` = share of lines with <= 2 characters (equation fragments)."
           % (LOW_TEXT_CHARS, SWITCH_FLAG), "",
           "| arXiv ID | pages | chars | low | col flagged / 2-col | reference pages | author pages | odd chars | short lines | problems found |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for m in metrics:
        odd = m["fffd"] + m["pua"] + m["plus_lookalike"] + m["eq_lookalike"] + m["detached_accent"]
        refs = f"p.{m['refs_start']}-{m['refs_end']}" if m["refs_start"] else "not found"
        out.append(
            f"| {m['arxiv_id']} | {m['pages']} | {m['chars']:,} | {len(m['low_text_pages'])} | "
            f"{len(m['col_flagged'])} / {m['two_col_pages']} | {refs} | {ranges(m['author_pages'])} | "
            f"{odd} | {m['short_line_frac']:.0%} | {problems(m)} |")

    tot_pages = sum(m["pages"] for m in metrics)
    out += ["", f"**Corpus totals:** {len(metrics)} papers, {tot_pages:,} pages, "
            f"{sum(m['chars'] for m in metrics):,} characters.", "",
            "## Low-text pages (< %d characters)" % LOW_TEXT_CHARS, ""]
    for m in metrics:
        if m["low_text_pages"]:
            out.append(f"- {m['arxiv_id']}: p.{ranges(m['low_text_pages'])}")
    out += ["", "## Repeated header/footer lines (same text, digits normalised, on >= 30% of pages)", ""]
    any_hf = False
    for m in metrics:
        if m["repeated_margin"]:
            any_hf = True
            out.append(f"- {m['arxiv_id']}: " + "; ".join(f"`{t}` x{c}" for t, c in m["repeated_margin"]))
    if not any_hf:
        out.append("- none found")
    out += ["", "## Page numbers, line numbers, arXiv stamp (counts of such lines in extracted text)", "",
            "| arXiv ID | page-number lines (in margin) | left-margin number lines | arXiv stamp |", "|---|---|---|---|"]
    for m in metrics:
        out.append(f"| {m['arxiv_id']} | {m['page_number_lines']} | {m['line_number_lines']} | {m['arxiv_stamp']} |")

    out += ["", "## Broken-character examples (first occurrence of each kind per paper, up to 3 papers per kind)", ""]
    seen: Counter = Counter()
    for m in metrics:
        for kind, page, snippet in m["odd_examples"]:
            if seen[kind] < 3:
                seen[kind] += 1
                out.append(f"- {kind}: {m['arxiv_id']} p.{page}: `{snippet}`")
    out += ["", "## Examples (where to look; at most two short lines of raw text each)", ""]
    describe = {
        "col_flag": "Page flagged by the column-order test. It is an author list, not running text.",
        "col_ok": "Clean two-column transition: the last line of the left column is followed by the first line of the right column.",
        "equation": "Equation with wrongly mapped symbols ('¼' for '=', 'ð' 'Þ' for brackets).",
        "table": "Table cells come out one per line, so row/column relations are lost.",
        "caption": "Figure caption: the caption text stays together, with the label on its own line.",
        "one_word": "Text next to a table or figure extracted one word per line.",
    }
    for key, text in describe.items():
        ex = examples.get(key)
        if ex is None:
            out.append(f"- **{key}**: no example found.")
            continue
        arxiv_id, page, _, body = ex[0], ex[1], ex[2], ex[3]
        shown = short_example(key, body.splitlines())
        out.append(f"- **{text}** ({arxiv_id}, p.{page}): `{' / '.join(shown)}`")

    out.append(END)
    return "\n".join(out) + "\n"


def short_example(key: str, lines: list[str]) -> list[str]:
    """Pick at most two short lines (each cut to 80 characters) that show the problem."""
    lines = [ln for ln in lines if ln.strip()]
    picks = lines[:2]
    if key == "col_ok":  # last left-column line + first right-column line
        cut = next((i for i, ln in enumerate(lines) if ln.startswith("R ")), None)
        if cut:
            picks = lines[cut - 1: cut + 1]
    elif key == "equation":
        cut = next((i for i, ln in enumerate(lines) if any(ch in ln for ch in EQ_LOOKALIKES)), 0)
        picks = lines[cut: cut + 2]
    elif key == "table":
        cut = next((i for i in range(len(lines) - 1)
                    if re.fullmatch(r"[\d.]+", lines[i]) and re.fullmatch(r"[\d.]+", lines[i + 1]) and "." in lines[i + 1]), 0)
        picks = lines[cut: cut + 2]
    elif key == "caption":
        cut = next((i for i, ln in enumerate(lines) if CAPTION_RE.match(ln)), 0)
        picks = lines[cut: cut + 2]
    elif key == "one_word":
        cut = next((i for i in range(len(lines) - 1)
                    if re.fullmatch(r"[A-Za-z]+", lines[i]) and re.fullmatch(r"[A-Za-z]+", lines[i + 1])), 0)
        picks = lines[cut: cut + 2]
    return [ln[:80] for ln in picks]


def write_structure(metrics: list[dict]) -> None:
    """Save where reference lists and author lists are, for later decisions (git-ignored)."""
    path = PROCESSED_DIR / "structure.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arxiv_id", "pages", "refs_start", "refs_end", "author_list_pages"])
        for m in metrics:
            w.writerow([m["arxiv_id"], m["pages"], m["refs_start"] or "", m["refs_end"] or "", ranges(m["author_pages"])])


def main() -> None:
    with PAPERS_CSV.open(newline="", encoding="utf-8") as f:
        ids = [r["arxiv_id"].strip() for r in csv.DictReader(f)]
    metrics, examples = [], {}
    for arxiv_id in ids:  # one paper at a time
        m, ex = analyse_paper(arxiv_id)
        metrics.append(m)
        for key, value in ex.items():
            if value is not None:
                if key == "col_flag":
                    cur = examples.get(key)
                    if cur is None or value[2] > cur[2]:
                        examples[key] = value
                elif key not in examples:
                    examples[key] = value
        print(f"{arxiv_id}: {m['pages']} pages, {problems(m)}")

    write_structure(metrics)
    generated = render(metrics, examples)
    old = NOTES.read_text(encoding="utf-8") if NOTES.exists() else ""
    if BEGIN in old and END in old:
        head, rest = old.split(BEGIN, 1)
        tail = rest.split(END, 1)[1]
        NOTES.write_text(head + generated.rstrip("\n") + tail, encoding="utf-8")
    else:
        NOTES.write_text("# Data notes: PDF text extraction quality\n\n" + generated, encoding="utf-8")
    print(f"written {NOTES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
