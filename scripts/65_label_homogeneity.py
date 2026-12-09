#!/usr/bin/env python3
"""How much of the length->label signal is between-document rather than paragraph-level?

Produces `results/tables/label_homogeneity.{csv,md}` and
`data/manifests/label_homogeneity.json` (provenance). Answers one question:
when a paragraph's word count predicts its label, is that a property of
PARAGRAPHS or of the DOCUMENTS they sit in?

Reads `data/processed/paragraphs_exhibits.parquet` (the `val_real` and
`test_real_internal` labelled slices). Reads nothing else and fits no model,
so it is safe to run against the frozen slice: it computes rank statistics on
labels and word counts that are already on disk.

Called from the command line; not imported. Written for DECISIONS.md R-21.

# why: THIS SCRIPT EXISTS BECAUSE A STRIKING NUMBER WAS FRAGILE. Pooling all
# within-document concordant pairs on `val_real` gives AUC 0.354 -- below
# chance, implying longer paragraphs are LESS likely to be confidential once
# the document is held fixed. That figure is 98% driven by two documents
# (n=186 contributing 4,553 pairs, n=211 contributing 2,574). The
# document-weighted version is 0.481 at p=0.62, and the test slice gives
# 0.761. So the within-document component is slice-unstable and this script
# reports BOTH estimators side by side rather than the flattering one. Do not
# reduce this output to a single number.

# why: the robust finding is the homogeneity column, not the AUC columns.
# 85-89% of documents carry a single label throughout, which is what makes
# the marginal length signal largely a between-document effect and is the
# mechanism behind the ICC of 0.5007 that `55_training_mix.py` reports.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))

from safedoc import schema  # noqa: E402
from safedoc.config import MANIFESTS, PROCESSED  # noqa: E402
from safedoc.eval.report import save_table  # noqa: E402


def _provenance() -> dict:
    """Commit, dirty flag and timestamp for the manifest.

    Returns:
        ``{"git_commit": str, "git_dirty": bool | None, "written_at": str}``.
        Commit is ``"unknown"`` and the flag ``None`` when git is
        unavailable, so provenance never fails the run.

    # why: duplicated rather than imported. The equivalent helper is
    # `_provenance` in `safedoc/data/synthetic/factsheets.py`, which is
    # private to that module and reaches for `parents[4]` relative to its own
    # location. Importing a private helper across packages to save nine lines
    # would couple this script to that file's directory depth.
    # why: `git_dirty` is recorded because a commit hash alone is misleading
    # when the tree had uncommitted changes -- the named commit would not
    # reproduce the table.
    """
    import subprocess

    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                    capture_output=True, text=True,
                                    check=True).stdout.strip())
    except Exception:
        rev, dirty = "unknown", None
    return {"git_commit": rev, "git_dirty": dirty,
            "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

#: Slices this runs on. Both are labelled real-exhibit slices; the synthetic
#: slices are excluded because their length carries no label signal at all
#: (AUC 0.495), which is the separate finding that prompted this measurement.
SLICES = ("val_real", "test_real_internal")


def pooled_within_document_auc(frame: pd.DataFrame) -> tuple[float, int, int]:
    """Concordance over positive/negative pairs drawn from the SAME document.

    Equivalent to a stratified Mann-Whitney statistic: every comparison holds
    document identity fixed, so between-document variation cannot contribute.

    Args:
        frame: Must carry `doc_id`, `y` (0/1 int) and `w` (word count).

    Returns:
        (auc, n_pairs, n_mixed_documents). `auc` is nan when no document
        carries both classes.

    # why: pairs are pooled, not averaged per document, so a document with
    # 200 paragraphs dominates one with 5. That is the estimator's weakness
    # and exactly why `mean_per_document_auc` is reported beside it.
    """
    concordant = 0.0
    pairs = 0
    mixed = 0
    for _, group in frame.groupby("doc_id"):
        if group["y"].nunique() < 2:
            continue
        mixed += 1
        pos = group.loc[group["y"] == 1, "w"].to_numpy()
        neg = group.loc[group["y"] == 0, "w"].to_numpy()
        # why: ties score 0.5, matching the trapezoidal AUC convention, so
        # this is comparable with the roc_auc_score figures in the same table.
        concordant += (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
        pairs += pos.size * neg.size
    return (concordant / pairs if pairs else float("nan"), pairs, mixed)


def within_document_rank_auc(frame: pd.DataFrame) -> tuple[float, float, int]:
    """Length as a within-document percentile rank, then AUC against the label.

    Converting word count to its percentile rank inside its own document
    removes document-level scale, and weights documents far more evenly than
    pooling raw pairs does.

    Args:
        frame: Must carry `doc_id`, `y` and `w`.

    Returns:
        (auc, mann_whitney_p, n_paragraphs_in_mixed_documents); auc and p are
        nan when fewer than two mixed-label documents exist.
    """
    mixed_ids = [d for d, g in frame.groupby("doc_id") if g["y"].nunique() > 1]
    sub = frame[frame["doc_id"].isin(mixed_ids)].copy()
    if sub.empty or sub["y"].nunique() < 2:
        return (float("nan"), float("nan"), len(sub))
    sub["rank_w"] = sub.groupby("doc_id")["w"].rank(pct=True)
    auc = roc_auc_score(sub["y"], sub["rank_w"])
    p = stats.mannwhitneyu(
        sub.loc[sub["y"] == 1, "rank_w"], sub.loc[sub["y"] == 0, "rank_w"]
    ).pvalue
    return (auc, p, len(sub))


def describe(frame: pd.DataFrame, slice_name: str) -> dict:
    """Every homogeneity and length statistic for one slice.

    Args:
        frame: The labelled paragraphs of one slice.
        slice_name: Recorded in the output row.

    Returns:
        A flat dict, one row of the output table.
    """
    frame = frame.copy()
    frame["w"] = frame["text"].astype(str).str.split().str.len()
    frame["y"] = frame["label"].astype(int)

    single = frame.groupby("doc_id")["y"].nunique().eq(1)
    pooled, pairs, mixed = pooled_within_document_auc(frame)
    rank_auc, rank_p, n_mixed_paras = within_document_rank_auc(frame)
    per_doc = [
        roc_auc_score(g["y"], g["w"])
        for _, g in frame.groupby("doc_id")
        if g["y"].nunique() > 1
    ]
    by_doc = frame.groupby("doc_id").agg(mean_w=("w", "mean"), prev=("y", "mean"))

    return {
        "slice": slice_name,
        "n_paragraphs": len(frame),
        "n_documents": int(frame["doc_id"].nunique()),
        "n_single_label_documents": int(single.sum()),
        "single_label_document_share": round(float(single.mean()), 4),
        "share_paragraphs_in_single_label_docs": round(
            float(frame["doc_id"].isin(single[single].index).mean()), 4
        ),
        "marginal_auc_length": round(float(roc_auc_score(frame["y"], frame["w"])), 4),
        "pooled_within_doc_auc": round(float(pooled), 4),
        "pooled_within_doc_pairs": pairs,
        "n_mixed_label_documents": mixed,
        "mean_per_document_auc": round(float(np.mean(per_doc)), 4) if per_doc else float("nan"),
        "within_doc_rank_auc": round(float(rank_auc), 4),
        "within_doc_rank_p": round(float(rank_p), 4),
        "n_paragraphs_in_mixed_docs": n_mixed_paras,
        "between_doc_corr_logw_prevalence": round(
            float(np.corrcoef(np.log1p(by_doc["mean_w"]), by_doc["prev"])[0, 1]), 4
        ),
    }


def main() -> int:
    """Write the table and its provenance manifest. Returns a shell exit code."""
    source = PROCESSED / "paragraphs_exhibits.parquet"
    exhibits = schema.read(source)

    rows = []
    for slice_name in SLICES:
        frame = exhibits[(exhibits["slice"] == slice_name) & exhibits["label"].notna()]
        if frame.empty:
            print(f"  no labelled paragraphs in {slice_name}; skipping", file=sys.stderr)
            continue
        rows.append(describe(frame, slice_name))

    if not rows:
        print("no labelled slices found", file=sys.stderr)
        return 1

    table = pd.DataFrame(rows)
    save_table(
        table,
        "label_homogeneity",
        caption=(
            "**Label homogeneity by document, and how much of the "
            "length-to-label signal is between-document.** The two "
            "within-document estimators disagree and both are reported: "
            "`pooled_within_doc_auc` weights by paragraph pairs and is "
            "dominated by the largest documents, `within_doc_rank_auc` "
            "weights documents far more evenly. The robust column is "
            "`single_label_document_share`."
        ),
    )
    print(table.to_string(index=False))

    manifest = {
        **_provenance(),
        "inputs": ["data/processed/paragraphs_exhibits.parquet"],
        "slices": list(SLICES),
        "rows": len(table),
        "script": "scripts/65_label_homogeneity.py",
        "decision": "DECISIONS.md R-21",
    }
    out = MANIFESTS / "label_homogeneity.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nprovenance -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
