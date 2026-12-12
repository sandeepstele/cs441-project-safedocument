"""Write reports/minilm_threshold_comparison-*/ tables and provenance.

CLI reads negative_slice_scores.parquet and paragraphs_exhibits.parquet
from the R-49 archive. Evaluate the fixed cutoffs separately on each slice.
"""

import pandas as pd
from retrospective import CUTS, EXHIBITS, MODEL, SCORES, archive_frame, run

# why: guard against incomplete joins using the original R-49 slice sizes.
SIZES = {"calibration": 283, "test_real_internal": 1100, "edgar_test": 3576, "ucsf_negatives": 518}


def compare(args, out, meta):
    """Join exhibit labels by ID and report only false alarms on negative slices."""
    scores = archive_frame(args.share_dir, SCORES, filters=[("model", "=", MODEL)])
    labels = archive_frame(
        args.share_dir,
        EXHIBITS,
        columns=["para_id", "doc_id", "label", "slice"],
        filters=[("slice", "in", ["val_real", "test_real_internal"])],
    )
    rows = []
    docs = set()
    meta.update(sizes=SIZES)
    for name, size in SIZES.items():
        data = scores.loc[scores.slice == name, ["para_id", "score"]]
        if len(data) != size or not data.score.between(0, 1).all() or not data.para_id.is_unique:
            raise ValueError(f"Unexpected scores for {name}")
        if name in ("calibration", "test_real_internal"):
            source = "val_real" if name == "calibration" else name
            data = data.merge(labels[labels.slice == source], on="para_id", validate="one_to_one")
            if (
                len(data) != size
                or not data.label.isin([0, 1]).all()
                or not docs.isdisjoint(data.doc_id)
            ):
                raise ValueError(f"Invalid labels or document overlap for {name}")
            docs.update(data.doc_id)
            y = data.label.eq(1)
        else:
            y = pd.Series(False, index=data.index)
        for threshold in CUTS:
            flag = data.score.ge(threshold)
            tp = int((flag & y).sum())
            fp = int((flag & ~y).sum())
            missed = int(y.sum()) - tp
            rows.append(
                dict(
                    dataset=name,
                    threshold=threshold,
                    n=size,
                    caught=tp,
                    missed=missed,
                    false_alarms=fp,
                    correct_negatives=size - int(y.sum()) - fp,
                    precision=tp / (tp + fp) if y.any() and tp + fp else None,
                    recall=tp / int(y.sum()) if y.any() else None,
                    false_positive_rate=fp / int((~y).sum()),
                    f1=2 * tp / (2 * tp + fp + missed) if y.any() else None,
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run(
        "minilm_threshold_comparison",
        "Archived real-only MiniLM predictions at three fixed cutoffs. Dashes indicate metrics omitted for negative-only samples.",
        compare,
        [SCORES, EXHIBITS],
    )
