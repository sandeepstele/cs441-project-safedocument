"""Bake a sample into a ready-to-label page, so a labeller never picks a file.

Produces:
    tools/local/label_person_<N>.html    one self-contained page per labeller

    tools/local/ is gitignored. That is the point: the generated page embeds
    the paragraph text, and the real sample's paragraphs are exhibit text
    carrying real employees' names and contact details, which CLAUDE.md keeps
    out of the repository. The committed tools/label.html holds no paragraphs
    and asks for the CSV instead.

Reads:
    data/interim/RELIABILITY_SAMPLE_<slice>.csv   with --real
    tools/PILOT_SAMPLE.csv                        with --pilot (default)

    Both carry `para_id`, `doc_id` and `text`. Any label columns already in
    the file are ignored and not copied into the page, so one labeller can
    never see another's answers even from a part-filled CSV.

Called by: a human, once per labeller, before they start. Nothing imports it.

    python tools/make_label_page.py --pilot --person 1     # practice
    python tools/make_label_page.py --real  --person 1     # the real pass

Decisions baked in:

*   The default is --pilot, not --real.
    # why: the guideline (section 4 step 1) wants a pilot on paragraphs that
    # are NOT in the test set before the independent pass, and the expensive
    # mistake here is burning the real sample on a trial run. Making the safe
    # mode the default means a mistyped command practises rather than spends.

*   --real refuses to run without --i-am-labelling-for-real.
    # why: the reliability sample cannot be redrawn once anyone has seen it
    # alongside a model label, so the irreversible mode asks out loud. This
    # costs one flag and removes a whole class of accident.

*   The page is written as ONE self-contained file with the data inlined,
    rather than an HTML plus a sibling JSON.
    # why: it is opened over file://, where fetch() of a sibling file is
    # blocked by the browser's same-origin rules in Chrome and Safari. A
    # second file would simply fail to load with no visible error.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

#: The committed, data-free page that every generated copy is built from.
TEMPLATE = REPO / "tools" / "label.html"

#: Generated pages land here. Gitignored, because they embed paragraph text.
OUT_DIR = REPO / "tools" / "local"

#: Invented paragraphs for calibration. Safe to read, safe to commit.
PILOT = REPO / "tools" / "PILOT_SAMPLE.csv"

#: The real blind sample, by slice name.
REAL_DIR = REPO / "data" / "interim"

#: The guideline requires the reliability sample to come from the
#: real-internal slice, so that is the default.
DEFAULT_SLICE = "test_real_internal"

#: Markers in the template that this script replaces. Each appears once.
MARKERS = ("/*__SAMPLE_DATA__*/null", '/*__PERSON__*/""', '/*__SOURCE_LABEL__*/""')

#: Columns the page needs. Anything else in the CSV is dropped.
NEEDED = ("para_id", "doc_id", "text")


def load_sample(path: Path) -> list[dict]:
    """Read a sample CSV down to the three columns the page uses.

    Args:
        path: The sample CSV.

    Returns:
        One dict per paragraph, with `para_id`, `doc_id` and `text` as strings.

    Raises:
        SystemExit: if the file is missing or lacks a required column, naming
            what was found so a wrong file fails loudly.
    """
    if not path.is_file():
        raise SystemExit(f"no sample at {path}")
    frame = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in NEEDED if c not in frame.columns]
    if missing:
        raise SystemExit(
            f"{path}: missing column(s) {missing}. Found {list(frame.columns)}."
        )
    frame = frame[frame["para_id"].str.strip() != ""]
    if frame.empty:
        raise SystemExit(f"{path}: no paragraphs found.")
    # why: only these three columns are carried over. Copying a label column
    # would leak one labeller's answers into another's page and destroy the
    # independence the kappa depends on.
    return frame[list(NEEDED)].to_dict("records")


def build(rows: list[dict], person: str, source_label: str) -> str:
    """Substitute the sample into the template.

    Args:
        rows: Paragraphs from `load_sample`.
        person: Labeller number, as a string.
        source_label: Short name of the sample, shown on the start screen.

    Returns:
        The complete HTML document.

    Raises:
        SystemExit: if a marker is absent or appears more than once, which
            means the template changed and this script needs updating rather
            than silently producing a page with no data in it.
    """
    html = TEMPLATE.read_text(encoding="utf-8")
    for marker in MARKERS:
        found = html.count(marker)
        if found != 1:
            raise SystemExit(
                f"expected exactly one {marker!r} in {TEMPLATE}, found {found}. "
                "The template changed; update MARKERS in this script."
            )
    # json.dumps escapes the quotes, backslashes and newlines that OCR'd
    # paragraphs are full of, so the result is valid JavaScript whatever the
    # text contains.
    html = html.replace(MARKERS[0], json.dumps(rows, ensure_ascii=False))
    html = html.replace(MARKERS[1], json.dumps(str(person)))
    html = html.replace(MARKERS[2], json.dumps(source_label))
    return html


def main() -> int:
    """Generate one labeller's page and offer to open it.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pilot", action="store_const", const="pilot",
                        dest="source", help="invented practice paragraphs (default)")
    source.add_argument("--real", action="store_const", const="real",
                        dest="source", help="the blind reliability sample")
    parser.add_argument("--person", required=True,
                        help="labeller number, e.g. 1")
    parser.add_argument("--slice", default=DEFAULT_SLICE,
                        help=f"slice for --real (default {DEFAULT_SLICE})")
    parser.add_argument("--i-am-labelling-for-real", action="store_true",
                        help="required with --real")
    parser.add_argument("--no-open", action="store_true",
                        help="write the file but do not open a browser")
    parser.set_defaults(source="pilot")
    args = parser.parse_args()

    if args.source == "real":
        if not args.i_am_labelling_for_real:
            print("--real needs --i-am-labelling-for-real.")
            print()
            print("The blind reliability sample cannot be redrawn once anyone has")
            print("seen it next to a model label. Practise first:")
            print(f"  python tools/make_label_page.py --pilot --person {args.person}")
            return 2
        path = REAL_DIR / f"RELIABILITY_SAMPLE_{args.slice}.csv"
        label = f"the {args.slice} reliability sample"
    else:
        path = PILOT
        label = "the practice pilot"

    rows = load_sample(path)
    html = build(rows, args.person, label)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"label_person_{args.person}.html"
    out.write_text(html, encoding="utf-8")

    print(f"{len(rows)} paragraphs from {label}")
    print(f"labelling as person {args.person}")
    print(f"-> {out}")
    if args.source == "real":
        print()
        print("This file embeds the paragraph text. tools/local/ is gitignored;")
        print("do not move it elsewhere in the repository and do not share it.")

    if not args.no_open:
        # why: `open` is macOS. A failure here is not worth an error -- the
        # path is printed above and any browser can open it.
        try:
            subprocess.run(["open", str(out)], check=False)
        except OSError:
            print("(could not launch a browser; open the path above yourself)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
