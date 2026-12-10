"""Diagnostics that had tracked tables but no producing script.

Produces:
    results/tables/text_quality_by_source.{csv,md}
    results/tables/synthetic_only_results.{csv,md}
    results/tables/synthetic_only_intervals.{csv,md}
    results/tables/synthetic_separability_ablation.{csv,md}
    data/manifests/synthetic_diagnostics.json          provenance

Reads:
    data/processed/paragraphs_exhibits.parquet
    data/processed/paragraphs_ucsf.parquet
    data/processed/synthetic_train.parquet
    data/processed/synthetic_test.parquet    FROZEN (`test_synthetic`)

Called from the command line; nothing imports it.

Frozen-slice disclosure: `synthetic_test.parquet` holds the `test_synthetic`
slice, which `data/manifests/test_freeze.json` lists as frozen. This script
reads it, scores models on it and reports counts from it. That read is
recorded in the manifest as `read_frozen_test_slice`, per CLAUDE.md, which
sets no size threshold -- counting and aggregating are reading. The read is
disclosed rather than gated because this script IS the reportable scoring pass
over that slice; an opt-in flag would mean a default run silently drops the
three tables R-2 rests on. It never touches `test_real_internal` or
`test_real_public`.

Why this script exists: all four tables above were tracked and cited -- the
synthetic-only pair is quoted in the report -- and no `save_table` call for any
of them existed in `src/` or `scripts/`. They came from ad-hoc runs, so under
rule 6 their numbers were not quotable however correct they were. This is the
same gap `scripts/57_strip_audit.py` closed for the over-stripping audit.

Why the synthetic slice gets its own tables at all, given it is never the
headline: R-2 is a NEGATIVE result that only means something if it can be
re-run. The synthetic classes are separable by the generator's writing style
alone -- average precision stays at 1.000 through masking release channels,
then years and dates, then every number in the corpus -- so a high score there
measures the generator, not the task. The ablation is the evidence for that
claim, and the report leans on it to explain why the real-text numbers are the
only ones that count.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import git_commit  # noqa: E402

from safedoc import schema  # noqa: E402
from safedoc.config import MANIFESTS, PROCESSED, SEED  # noqa: E402
from safedoc.eval import bootstrap as bs  # noqa: E402
from safedoc.eval.bootstrap import N_RESAMPLES  # noqa: E402
from safedoc.eval.metrics import evaluate_slice, results_table  # noqa: E402
from safedoc.eval.report import save_table  # noqa: E402
from safedoc.eval.shortcuts import text_quality_by_slice  # noqa: E402
from safedoc.models.keyword import ANY_MARKER_THRESHOLD, AllPositive, KeywordRule  # noqa: E402
from safedoc.models.tfidf_lr import build_model  # noqa: E402
from safedoc.text.entities import mask_release_channels  # noqa: E402

# why: masking each cue IN TURN and cumulatively, because the question is not
# "does any single cue carry it" but "is there any surface cue left at all".
# R-2's finding is that removing all of them changes nothing.
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_NUMBER = re.compile(r"\d[\d,.]*%?")


def _mask_dates(text: str) -> str:
    """Years and explicit dates to placeholders."""
    return _DATE.sub("[DATE]", _YEAR.sub("[YEAR]", text))


def _mask_numbers(text: str) -> str:
    """Every digit run, which also removes money and percentages."""
    return _NUMBER.sub("[NUM]", text)


def main() -> int:
    """Write the four tables and a provenance record."""
    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")
    ucsf = schema.read(PROCESSED / "paragraphs_ucsf.parquet")
    syn_train = schema.read(PROCESSED / "synthetic_train.parquet")
    syn_test = schema.read(PROCESSED / "synthetic_test.parquet")

    # --- Text quality per source -------------------------------------------
    # why: keyed on `source`, not `slice`, because the question is whether the
    # CORPORA differ in OCR quality; slices cut across sources.
    quality_frame = pd.concat([
        exhibits[["source", "text"]], ucsf[["source", "text"]],
    ], ignore_index=True).rename(columns={"source": "slice"})
    quality = text_quality_by_slice(quality_frame).rename(
        columns={"slice": "source"})
    save_table(quality, "text_quality_by_source",
               caption="OCR-noise proxy per source. Rates are per 100 tokens, "
                       "averaged across paragraphs so each counts equally.")
    print(quality.to_string(index=False))

    # --- Synthetic-only arm on the held-out synthetic slice -----------------
    X = syn_train["text"].astype(str).tolist()
    y = syn_train["label"].astype(int).to_numpy()
    model = build_model(seed=SEED).fit(X, y)

    y_test = syn_test["label"].astype(int).to_numpy()
    docs = syn_test["doc_id"].to_numpy()
    metrics = []
    for name, scores, tau in (
        ("all-positive (trivial floor)",
         AllPositive().fit(X).predict_proba(syn_test["text"].astype(str).tolist())[:, 1],
         0.5),
        ("keyword-rule",
         KeywordRule().fit(X).predict_proba(syn_test["text"].astype(str).tolist())[:, 1],
         ANY_MARKER_THRESHOLD),
        ("tfidf+lr [synthetic-only]",
         model.predict_proba(syn_test["text"].astype(str).tolist())[:, 1],
         0.5),
    ):
        metrics.append(evaluate_slice(y_test, scores, threshold=tau,
                                      slice_name="test_synthetic", model=name,
                                      doc_ids=docs))
    save_table(results_table(metrics), "synthetic_only_results",
               caption="Synthetic-only arm on the held-out synthetic slice. "
                       "Reported to show the slice is uninformative, NOT as a "
                       "result: see the ablation below.")

    rows = []
    for name, scores, tau in (
        ("tfidf+lr [synthetic-only]",
         model.predict_proba(syn_test["text"].astype(str).tolist())[:, 1], 0.5),
    ):
        frame = syn_test.assign(score=scores)
        r = bs.document_bootstrap(frame, bs.make_recall(tau), n_resamples=N_RESAMPLES)
        pr = bs.document_bootstrap(frame, bs.make_precision(tau), n_resamples=N_RESAMPLES)
        ap = bs.document_bootstrap(frame, bs.make_average_precision(),
                                   n_resamples=N_RESAMPLES)
        rows.append({"model": name,
                     "recall": f"{r['point']:.3f} [{r['low']:.3f}, {r['high']:.3f}]",
                     "precision": f"{pr['point']:.3f} [{pr['low']:.3f}, {pr['high']:.3f}]",
                     "average_precision":
                         f"{ap['point']:.3f} [{ap['low']:.3f}, {ap['high']:.3f}]"})
    save_table(pd.DataFrame(rows), "synthetic_only_intervals",
               caption="Document-level bootstrap intervals on the synthetic "
                       "slice. Only 10 documents, so these are wide and the "
                       "slice carries no headline claim.")

    # --- Progressive masking ------------------------------------------------
    arms = {
        "tfidf+lr, raw text": lambda t: t,
        "tfidf+lr, release channels masked": mask_release_channels,
        "tfidf+lr, + years and dates masked":
            lambda t: _mask_dates(mask_release_channels(t)),
        "tfidf+lr, + every number masked":
            lambda t: _mask_numbers(_mask_dates(mask_release_channels(t))),
    }
    abl = [evaluate_slice(
        y_test,
        AllPositive().fit(X).predict_proba(syn_test["text"].astype(str).tolist())[:, 1],
        threshold=0.5, slice_name="test_synthetic",
        model="all-positive (trivial floor)", doc_ids=docs)]
    for label, fn in arms.items():
        tr = [fn(t) for t in X]
        te = [fn(t) for t in syn_test["text"].astype(str).tolist()]
        fitted = build_model(seed=SEED).fit(tr, y)
        abl.append(evaluate_slice(y_test, fitted.predict_proba(te)[:, 1],
                                  threshold=0.5, slice_name="test_synthetic",
                                  model=label, doc_ids=docs))
    abl_table = results_table(abl)
    save_table(abl_table, "synthetic_separability_ablation",
               caption="Progressive masking on the synthetic slice, with the "
                       "trivial all-positive floor. Average precision holding "
                       "at 1.000 throughout is the evidence for R-2: the "
                       "separability is in the generator's writing style, not "
                       "in any strippable token.")
    print()
    print(abl_table[["model", "precision", "recall", "average_precision"]].to_string(index=False))

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / "synthetic_diagnostics.json").write_text(json.dumps({
        "run_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "script": "scripts/59_synthetic_diagnostics.py",
        "seed": SEED,
        "bootstrap_resamples": int(N_RESAMPLES),
        "n_synthetic_train": int(len(syn_train)),
        "n_synthetic_test": int(len(syn_test)),
        "n_synthetic_test_documents": int(syn_test["doc_id"].nunique()),
        # why: CLAUDE.md requires any script that touches a frozen slice to
        # record the fact in its manifest, with no size threshold -- counting
        # and aggregating count as reading. `synthetic_test.parquet` holds the
        # `test_synthetic` slice, which test_freeze.json lists as frozen
        # alongside test_real_internal and test_real_public. This script scores
        # models on it and reports row and document counts from it, so the read
        # is disclosed here rather than gated: making it opt-in would mean a
        # default run silently omits the synthetic tables that R-2 rests on.
        "read_frozen_test_slice": True,
        "read_frozen_test_slice_reason": (
            "this script IS the reportable scoring pass over test_synthetic: "
            "synthetic_only_results, synthetic_only_intervals and "
            "synthetic_separability_ablation are all computed on that slice. "
            "It does not read test_real_internal or test_real_public."),
        "n_quality_paragraphs": int(len(quality_frame)),
        "tables_written": ["text_quality_by_source", "synthetic_only_results",
                           "synthetic_only_intervals",
                           "synthetic_separability_ablation"],
    }, indent=2, default=str) + "\n")
    print(f"\nprovenance -> {MANIFESTS / 'synthetic_diagnostics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
