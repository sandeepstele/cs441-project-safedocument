"""Characterise WHY the two LLM annotators disagree, not just how much.

Produces:
    results/tables/annotator_structure.{csv,md}   per slice, the full 2x2 and
                                                  the structure statistics
    data/manifests/annotator_structure.json       verdict + provenance

Reads:
    data/interim/labels_{slice}_llm_a.jsonl
    data/interim/labels_{slice}_llm_b.jsonl
    data/interim/tiebreak_{slice}.jsonl

Called by: nobody automatically; run it after 45_agreement.py and 47_tiebreak.py.

Why this exists
---------------
`45_agreement.py` reports Cohen's kappa, which answers "how much do the two
annotators agree". On this corpus that number is 0.508, and read against the
Landis & Koch bands alone it looks like weak labels. It is not: the kappa
shortfall is almost entirely a difference in the two annotators' MARGINALS --
where each one puts its cut -- and almost none of it is item-level noise.

This script measures that distinction, because the two have opposite
consequences. Item-level noise means the labels are unreliable. A marginal
difference means the annotators agree about the ordering of how confidential
paragraphs are and disagree about the threshold, which is a calibration
problem with a calibration fix.

# why: the statistics here are standard but rarely reported together.
# - kappa_max is the largest kappa attainable GIVEN the observed marginals
#   (Cohen 1960; the construction is to maximise the agreeing cells subject to
#   fixed row and column totals). kappa/kappa_max is therefore the fraction of
#   achievable agreement actually attained. A high ratio with a low kappa says
#   "the ceiling is low", not "the raters are noisy".
# - McNemar on the two off-diagonal cells tests marginal homogeneity. A large
#   chi-square is a formal rejection of "both annotators call positive at the
#   same rate" and is the signature of a criterion shift.
# - The bias index (Byrt, Bishop & Carlin 1993) is |b-c|/n, the magnitude of
#   that marginal difference; PABAK is the prevalence- and bias-adjusted kappa,
#   reported alongside so a reader can see how much of the kappa deficit the
#   adjustment removes.
# - Nesting: the share of the stricter annotator's positives contained in the
#   looser one's. Near-total nesting is what distinguishes "same ordering,
#   different cut" from "genuinely different judgements".
#
# why: this is a MACHINE-MACHINE analysis throughout. None of it is an
# inter-annotator reliability coefficient for the project's labels, and it is
# kept rigidly separate from any human-human figure, per CLAUDE.md. The script
# never touches data/interim/RELIABILITY_SAMPLE_*.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import git_commit  # noqa: E402

from safedoc import schema  # noqa: E402
from safedoc.config import INTERIM, MANIFESTS, PROCESSED  # noqa: E402
from safedoc.eval.report import save_table  # noqa: E402

#: Default slice. Validation only, because it is not frozen.
DEFAULT_SLICES = ("val_real",)

#: Added only under `--include-frozen-test`.
FROZEN_SLICE = "test_real_internal"

#: Kept for callers that imported this before the flag existed.
SLICES = (FROZEN_SLICE, "val_real")

# why: THIS SCRIPT READ THE FROZEN SLICE WITH NO FLAG AND NO DISCLOSURE. It
# reads labels_test_real_internal_llm_{a,b}.jsonl AND aggregates the frozen
# parquet's n_positive and prevalence, and its manifest recorded
# "test_real_internal" only as a dict key -- no breach marker anywhere.
# CLAUDE.md: "'Read' has no size threshold ... if a script touches those rows
# for any purpose, it needs an explicit flag that records the fact in its
# manifest." Scripts 65, 66, 67 and 69 implement that pattern; this one, which
# is the script that actually reads frozen rows, did not. It is also mine.
# Found by an external audit, 2026-12-09.


def structure(a: pd.Series, b: pd.Series) -> dict:
    """Every structure statistic for one pair of binary annotator label series.

    Args:
        a: annotator A's labels, indexed compatibly with `b`.
        b: annotator B's labels.

    Returns:
        A flat dict of counts and statistics, JSON-safe.
    """
    n = len(a)
    both_pos = int(((a == 1) & (b == 1)).sum())
    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    both_neg = int(((a == 0) & (b == 0)).sum())

    a_pos, b_pos = both_pos + a_only, both_pos + b_only
    po = (both_pos + both_neg) / n
    pe = (a_pos / n) * (b_pos / n) + ((n - a_pos) / n) * ((n - b_pos) / n)
    # why: GUARD the divisor. `pe == 1.0` whenever both annotators label every
    # paragraph the same way, and this raised ZeroDivisionError and aborted the
    # script. `safedoc/data/synthetic/judge.py` guards the identical expression;
    # this one did not. Found by an external audit, 2026-12-09.
    kappa = float("nan") if pe >= 1.0 else (po - pe) / (1 - pe)

    # why: kappa_max holds the marginals fixed and makes the agreeing cells as
    # large as they can be, which is min() of each matching pair of totals.
    max_agree = (min(a_pos, b_pos) + min(n - a_pos, n - b_pos)) / n
    kappa_max = float("nan") if pe >= 1.0 else (max_agree - pe) / (1 - pe)

    discordant = a_only + b_only
    # why: no continuity correction. With 268 discordant pairs the exact and
    # asymptotic tests agree to many decimal places, and the uncorrected
    # statistic is what the bias-index literature reports alongside.
    mcnemar_chi2 = (b_only - a_only) ** 2 / discordant if discordant else 0.0

    # why: THIS STATISTIC ASSUMES INDEPENDENT PARAGRAPHS AND THEY ARE NOT.
    # Discordant pairs cluster hard inside documents -- on val_real, 209 of
    # them sit in 19 of 81 documents and TWO documents carry 174 of 205 net
    # discordant pairs. The unclustered chi2 of 201.08 gives p = 1.2e-45; the
    # project's own primary method, a document-level sign-flip randomization
    # over 99,999 draws, gives p = 0.0003, and a document-level sign test
    # gives p = 0.0007. The conclusion -- that the two annotators differ in
    # criterion rather than reliability -- SURVIVES, because it rests on
    # nesting (97.8%), one-directional share (99.0%) and kappa/kappa_max
    # (96.6%), none of which assume independence. But the p-value is inflated
    # by more than 40 orders of magnitude, and `safedoc.eval.significance`
    # ships a MANDATORY `note` field for exactly this reason -- its docstring
    # calls the note "part of the contract, not a comment". This hand-rolled
    # one-line reimplementation dropped that contract. Found by an external
    # audit, 2026-12-09; see DECISIONS.md R-38.
    mcnemar_note = (
        "assumes independent paragraphs; they cluster in documents. On val_real "
        "209 discordant pairs sit in 19 of 81 documents and two documents carry "
        "174 of 205 net pairs, so this chi2 is anti-conservative by many orders "
        "of magnitude. A document-level randomization test gives p = 0.0003. The "
        "criterion-shift conclusion does not rest on this statistic.")

    stricter, looser = ("A", "B") if a_pos <= b_pos else ("B", "A")
    s_pos = min(a_pos, b_pos)
    return {
        "n": n,
        "both_positive": both_pos,
        "a_only_positive": a_only,
        "b_only_positive": b_only,
        "both_negative": both_neg,
        "a_positive_rate": round(a_pos / n, 4),
        "b_positive_rate": round(b_pos / n, 4),
        "raw_agreement": round(po, 4),
        "cohen_kappa": round(kappa, 4),
        "kappa_max_given_marginals": round(kappa_max, 4),
        "fraction_of_attainable_kappa": round(kappa / kappa_max, 4) if kappa_max else None,
        "n_discordant": discordant,
        "discordant_one_directional_share": round(max(a_only, b_only) / discordant, 4)
        if discordant else None,
        "mcnemar_chi2_marginal_homogeneity": round(mcnemar_chi2, 2),
        "mcnemar_note": mcnemar_note,
        "bias_index": round(abs(b_only - a_only) / n, 4),
        "pabak": round(2 * po - 1, 4),
        "stricter_annotator": stricter,
        "stricter_positives_nested_in_looser": round(both_pos / s_pos, 4) if s_pos else None,
    }


def tiebreak_lean(merged: pd.DataFrame, tb: pd.DataFrame) -> dict:
    """How the adjudicator resolved the disagreements, relative to each annotator.

    Args:
        merged: frame with `para_id`, `label_a`, `label_b`.
        tb: tie-break frame with `para_id` and `label`.

    Returns:
        Counts and the share resolved toward the stricter annotator.

    # why: the adjudicator for this project is a stronger model from the SAME
    # family as annotator A. Because the disagreements are nearly all
    # one-directional, a same-lineage adjudicator inheriting A's cut point
    # would resolve them toward A by construction, and the resulting gold
    # prevalence would sit near A's rather than between the two. Measuring the
    # lean is the only way to show whether that happened, so it is reported
    # beside the structure statistics rather than left as an assumption.
    """
    d = merged.merge(tb[["para_id", "label"]].rename(columns={"label": "label_tb"}),
                     on="para_id", how="inner")
    d = d[d["label_a"] != d["label_b"]]
    if d.empty:
        return {"n_adjudicated": 0}
    toward_a = int((d["label_tb"] == d["label_a"]).sum())
    toward_b = int((d["label_tb"] == d["label_b"]).sum())
    a_pos = int((merged["label_a"] == 1).sum())
    b_pos = int((merged["label_b"] == 1).sum())
    stricter_is_a = a_pos <= b_pos
    return {
        "n_adjudicated": len(d),
        "resolved_toward_a": toward_a,
        "resolved_toward_b": toward_b,
        "resolved_toward_stricter_share": round(
            (toward_a if stricter_is_a else toward_b) / len(d), 4),
    }


def main() -> int:
    """Compute the structure statistics for every slice and write them out."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-frozen-test", action="store_true",
        help=("also compute structure for the frozen test_real_internal slice. "
              "CLAUDE.md forbids reading it; passing this is a disclosable act "
              "and the manifest records it."))
    args = parser.parse_args()

    slices = list(DEFAULT_SLICES)
    if args.include_frozen_test:
        slices.insert(0, FROZEN_SLICE)
        print(f"WARNING: reading the FROZEN slice {FROZEN_SLICE!r}. CLAUDE.md "
              "forbids this; the manifest records it and anywhere these figures "
              "are used must disclose it.", file=sys.stderr)

    rows, verdicts = [], {}
    for sl in slices:
        a_path = INTERIM / f"labels_{sl}_llm_a.jsonl"
        b_path = INTERIM / f"labels_{sl}_llm_b.jsonl"
        if not (a_path.exists() and b_path.exists()):
            print(f"skipping {sl}: annotator files absent")
            continue
        a = pd.read_json(a_path, lines=True)[["para_id", "label"]]
        b = pd.read_json(b_path, lines=True)[["para_id", "label"]]
        m = a.merge(b, on="para_id", suffixes=("_a", "_b"))

        # why: the slice-level results-integrity test requires a prevalence or
        # positive count beside every rate in a per-slice table, and it is
        # right to: an annotator's positive RATE is unreadable without the
        # adjudicated base rate to compare it against. Read from the frozen
        # parquet rather than recomputed, so this table cannot drift from it.
        gold = schema.read(PROCESSED / "paragraphs_exhibits.parquet")
        g = gold[(gold["slice"] == sl) & gold["label"].notna()]
        row = {
            "slice": sl,
            "n_positive": int((g["label"] == 1).sum()),
            "prevalence": round(float((g["label"] == 1).mean()), 4) if len(g) else None,
            **structure(m["label_a"], m["label_b"]),
        }
        tb_path = INTERIM / f"tiebreak_{sl}.jsonl"
        if tb_path.exists():
            row.update(tiebreak_lean(m, pd.read_json(tb_path, lines=True)))
        rows.append(row)
        verdicts[sl] = row

    if not rows:
        print("no annotator files found; nothing written")
        return 1

    table = pd.DataFrame(rows)
    save_table(table, "annotator_structure",
               caption="Why the two LLM annotators disagree: marginal structure, "
                       "not item-level noise (machine-machine; NOT a reliability "
                       "coefficient)")

    out = MANIFESTS / "annotator_structure.json"
    out.write_text(json.dumps({
        "script": "scripts/58_annotator_structure.py",
        "run_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "is_reliability_coefficient": False,
        "caveat": ("Machine-machine agreement between two LLM annotators. Not an "
                   "inter-annotator reliability coefficient and not comparable to a "
                   "human-human figure."),
        # why: CLAUDE.md requires any script that touches the frozen test slice
        # to record the fact in its manifest. THIS KEY DID NOT EXIST until
        # 2026-12-12, although --include-frozen-test's help text and the stderr
        # warning both claimed "the manifest records it". The committed
        # annotator_structure.json carried the key because a human added it by
        # hand, so the next --include-frozen-test run would have overwritten the
        # manifest and silently dropped the disclosure. Found by an external
        # audit. The comment block at the top of this file records a previous
        # breach of the same rule by this same script, which is the reason the
        # flag was promised in the first place.
        "read_frozen_test_slice": bool(args.include_frozen_test),
        "read_frozen_test_slice_reason": (
            "--include-frozen-test was passed, so the annotator JSONLs and the "
            "n_positive/prevalence aggregate for test_real_internal were read"
            if args.include_frozen_test else
            "not read; only the non-frozen slices were processed"
        ),
        "slices": verdicts,
    }, indent=2) + "\n", encoding="utf-8")

    print(table.to_string(index=False))
    print(f"\nprovenance -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
