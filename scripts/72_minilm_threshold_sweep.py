"""Write reports/minilm_threshold_sweep-*/ calibration results and provenance.

CLI reads val_real from archived paragraphs_exhibits.parquet or a prior local
calibration.csv. Reuse script 55's real-only training procedure for R-49.
"""

from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from retrospective import EXHIBITS, MODEL, archive_frame, run

from safedoc.models.splits import group_holdout

# why: reproduce the original refit and inline grid, including the exact
# published frozen and matched cutoffs, as recorded in R-49.
FIT = dict(encoder="minilm", seed=441, n_seeds=5, step_budget=800)
GRID = (0.0025, 0.23, 2276)
PUBLISHED = (0.0025334317120723425, 0.20746305137872695)


def refit(folder, *, save_demo=False):
    """Fit only on training documents and return held-out labels and scores."""
    from safedoc.models.embed_mlp import class_weights
    from safedoc.models.finetune import FineTunedEncoder

    val = archive_frame(
        folder,
        EXHIBITS,
        filters=[("slice", "=", "val_real")],
        columns=["group_id", "doc_id", "text", "label", "source"],
    ).dropna(subset=["label"])
    train, cal = group_holdout(val, test_size=0.5, seed=FIT["seed"])
    if len(train) != 590 or train.label.sum() != 93 or set(train.doc_id).intersection(cal.doc_id):
        raise ValueError("Unexpected R-49 training split")
    y = train.label.astype(int).to_numpy()
    weights = class_weights(y, real_mask=train.source.ne("synthetic").to_numpy())
    model = FineTunedEncoder(**FIT, verbose=True)
    model.fit(train.text.tolist(), y, sample_weight=weights)
    scores = model.predict_proba(cal.text.tolist())[:, 1]
    if save_demo:
        # why: make weights portable across machines with different acceleration.
        for member in model.members_:
            member.cpu()
        model.device = "cpu"
        target = Path("models/minilm_real.joblib")
        target.parent.mkdir(exist_ok=True)
        bundle = dict(
            model=model,
            arm=MODEL,
            threshold=PUBLISHED[0],
            encoder=FIT["encoder"],
            loss=model.final_loss_,
        )
        # why: an interrupted dump should leave the previous bundle loadable.
        with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            joblib.dump(bundle, temp)
        Path(temp.name).replace(target)
    return cal[["doc_id", "label"]].assign(score=scores)


def sweep(args, out, meta):
    """Evaluate every distinct score and grid cutoff using inclusive comparisons."""
    meta.update(
        fit=FIT, grid_start_stop_count=GRID, published=PUBLISHED, refit=args.calibration_csv is None
    )
    if args.calibration_csv:
        data = pd.read_csv(args.calibration_csv)
    else:
        data = refit(args.share_dir, save_demo=args.save_demo_model)
        if args.save_demo_model:
            meta["demo_bundle"] = "models/minilm_real.joblib"
        data.to_csv(out / "calibration.csv", index=False)
    if (
        len(data) != 283
        or data.doc_id.nunique() != 41
        or not data.label.isin([0, 1]).all()
        or data.label.sum() != 32
        or not data.score.between(0, 1).all()
    ):
        raise ValueError("Expected R-49 calibration scores from 41 documents")
    y = data.label.to_numpy() == 1
    cuts = np.unique(np.r_[data.score, np.linspace(*GRID), PUBLISHED])
    flags = data.score.to_numpy() >= cuts[:, None]
    tp = flags[:, y].sum(axis=1)
    fp = flags[:, ~y].sum(axis=1)
    positives = y.sum()
    negatives = (~y).sum()
    return pd.DataFrame(
        dict(
            threshold=cuts,
            caught=tp,
            missed=positives - tp,
            false_alarms=fp,
            correct_negatives=negatives - fp,
            precision=tp / (tp + fp),
            recall=tp / positives,
            false_positive_rate=fp / negatives,
            F1=2 * tp / (positives + tp + fp),
            F2=5 * tp / (4 * positives + tp + fp),
        )
    )


if __name__ == "__main__":
    run(
        "minilm_threshold_sweep",
        "Real-only MiniLM refit on 590 training paragraphs. Calibration results on 283 paragraphs, including 32 positives. Use the CSV for exact cutoffs.",
        sweep,
        [EXHIBITS],
        sweep=True,
    )
