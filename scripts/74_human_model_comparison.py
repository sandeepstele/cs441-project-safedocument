"""Write reports/human_model_comparison-*/ tables and provenance.

CLI reads archived negative_slice_scores.parquet, training_mix.json and
data/human_labels exports. Omit unanswered items separately per reviewer.
"""

import json
from pathlib import Path

import pandas as pd
from retrospective import CUTS, MODEL, SCORES, archive_frame, run
from sklearn.metrics import average_precision_score, cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

TRAINING = Path("data/manifests/training_mix.json")
# why: R-49 includes exactly the three original blind exports.
FILES = [Path(f"data/human_labels/RELIABILITY_LABELS_person_{i}.csv") for i in (1, 2, 3)]


def evaluate(args, out, meta):
    """Compute paired classification metrics per reviewer at the recorded cutoffs."""
    thresholds = json.loads(TRAINING.read_text())["thresholds"]
    runs = list(thresholds.items()) + [(MODEL, t) for t in CUTS]
    meta.update(
        thresholds=thresholds, accuracy_interval="95% Wilson, paragraph independence approximation"
    )
    answers = []
    for i, path in enumerate(FILES, 1):
        labels = pd.read_csv(path).set_index("para_id")[f"label_person_{i}"]
        if not labels.index.is_unique or len(labels) != 60 or set(labels.dropna()) != {0, 1}:
            raise ValueError(f"Invalid reliability export {path}")
        answers.append(labels)
    ids = answers[0].index
    if any(set(y.index) != set(ids) for y in answers):
        raise ValueError("Reliability sample IDs differ")
    scores = archive_frame(
        args.share_dir,
        SCORES,
        filters=[("slice", "=", "test_real_internal"), ("para_id", "in", ids.tolist())],
    )
    matrix = scores.pivot(index="para_id", columns="model", values="score").loc[
        ids, list(thresholds)
    ]
    if matrix.isna().any().any():
        raise ValueError("Missing predictions")
    rows = []
    for person, labels in enumerate(answers, 1):
        y = labels.dropna().astype(int)
        for model, cut in runs:
            s = matrix.loc[y.index, model]
            pred = (s >= cut).astype(int)
            tp = int((pred * y).sum())
            fp = int(pred.sum()) - tp
            fn = int(y.sum()) - tp
            rows.append(
                dict(
                    person=person,
                    model=model,
                    cutoff=cut,
                    n=len(y),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=len(y) - tp - fp - fn,
                    precision=tp / (tp + fp) if tp + fp else None,
                    recall=tp / (tp + fn),
                    f1=2 * tp / (2 * tp + fp + fn),
                    accuracy=(pred == y).mean(),
                    kappa=cohen_kappa_score(y, pred),
                    ap=average_precision_score(y, s),
                )
            )
    df = pd.DataFrame(rows)
    df["accuracy_ci_low"], df["accuracy_ci_high"] = proportion_confint(
        df.tp + df.tn, df.n, method="wilson"
    )
    return df


if __name__ == "__main__":
    run(
        "human_model_comparison",
        "Agreement with each reviewer. Accuracy intervals use the 95% Wilson method assuming independent paragraphs.",
        evaluate,
        [SCORES, str(TRAINING), *map(str, FILES)],
        human=True,
    )
