"""The central experiment: what does the training mix buy on real documents?

Three training arms, one real test slice:

    synthetic-only   the corpus we generated
    real-only        hand-labelled real paragraphs
    mixed            both, with the real paragraphs up-weighted

The question is not which arm wins on synthetic data -- we already know the
synthetic slice is separable by the generator's writing style alone, so every
model scores near-perfectly there and the number means little. The question is
how much of that survives contact with real documents.

A provisional run put average precision at 1.000 on synthetic and 0.224 on
real for the lexical model, with a keyword rule beating both trained models on
real text. If that holds, the synthetic-to-real gap is the result of this
project, and this script is what measures it.

Every arm is scored at a threshold fixed on real validation paragraphs by
RCPS, and every headline number carries a document-level bootstrap interval.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from safedoc import schema
from safedoc.config import INTERIM, PROCESSED, SEED
from safedoc.eval import bootstrap as bs
from safedoc.eval.metrics import evaluate_slice, rcps_threshold, results_table
from safedoc.eval.report import save_table
from safedoc.eval.significance import (
    intraclass_correlation,
    minimum_detectable_difference,
)
from safedoc.models.embed_mlp import SeedAveragedMLP, class_weights, encode
from safedoc.models.keyword import (
    FIXED_THRESHOLD,
    FIXED_THRESHOLD_MODELS,
    AllNegative,
    AllPositive,
    KeywordRule,
)
from safedoc.models.splits import assert_disjoint, freeze_hash
from safedoc.models.tfidf_lr import build_model


def load_real_labels(slice_name: str) -> pd.DataFrame:
    """Adjudicated labels where both annotators agree; nothing else.

    A paragraph the two annotators split on is left out rather than resolved
    by coin-flip, so the disagreements stay visible as the human queue they
    are.
    """
    a_path = INTERIM / f"labels_{slice_name}_llm_a.jsonl"
    b_path = INTERIM / f"labels_{slice_name}_llm_b.jsonl"
    if not a_path.exists():
        return pd.DataFrame()
    a = pd.read_json(a_path, lines=True).dropna(subset=["label"])
    if not b_path.exists():
        a = a.assign(agreed=True, provisional=True)
        return a[["para_id", "label", "category", "agreed", "provisional"]]
    b = pd.read_json(b_path, lines=True).dropna(subset=["label"])
    merged = a.merge(b, on="para_id", suffixes=("_a", "_b"))
    merged["agreed"] = merged["label_a"].astype(int) == merged["label_b"].astype(int)
    out = merged[merged["agreed"]].rename(
        columns={"label_a": "label", "category_a": "category"}
    )
    return out[["para_id", "label", "category", "agreed"]].assign(provisional=False)


def attach(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    if labels.empty:
        return df.iloc[0:0]
    out = df.merge(labels[["para_id", "label", "category"]], on="para_id",
                   suffixes=("_old", ""))
    out["label"] = out["label"].astype("Int8")
    out["label_category"] = out["category"]
    return out.drop(columns=[c for c in out.columns if c.endswith("_old")] + ["category"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--real-train-fraction", type=float, default=0.5,
                        help="share of labelled validation documents used for "
                             "training in the real-only and mixed arms")
    args = parser.parse_args()

    synth = schema.read(PROCESSED / "synthetic_train.parquet")
    exhibits = schema.read(PROCESSED / "paragraphs_exhibits.parquet")

    val_lab = load_real_labels("val_real")
    test_lab = load_real_labels("test_real_internal")
    val = attach(exhibits[exhibits["slice"] == "val_real"], val_lab)
    test = attach(exhibits[exhibits["slice"] == "test_real_internal"], test_lab)

    if val.empty or test.empty:
        print("need labelled val_real and test_real_internal paragraphs first",
              file=sys.stderr)
        return 1

    # Split the labelled real validation paragraphs by GROUP: half become
    # training material for the real-only and mixed arms, half stay as the
    # calibration set that fixes every arm's threshold.
    from safedoc.models.splits import group_holdout

    real_train, calib = group_holdout(val, test_size=1 - args.real_train_fraction,
                                      seed=SEED)
    assert_disjoint(synth, real_train, calib, test,
                    names=("synthetic", "real_train", "calibration", "test"))

    print(f"synthetic train   {len(synth):,}")
    print(f"real train        {len(real_train):,} ({(real_train.label == 1).sum()} positive)")
    print(f"calibration       {len(calib):,} ({(calib.label == 1).sum()} positive)")
    print(f"TEST (real)       {len(test):,} ({(test.label == 1).sum()} positive, "
          f"{test.doc_id.nunique()} documents, prevalence {(test.label == 1).mean():.1%})")
    print(f"test freeze hash  {freeze_hash(test)[:16]}")
    if val_lab.get("provisional", pd.Series([False])).any():
        print("\nNOTE: single-annotator labels in use; results are provisional.")

    arms = {
        "synthetic-only": synth,
        "real-only": real_train,
        "mixed": pd.concat([synth, real_train], ignore_index=True),
    }

    metrics, scored_frames, thresholds = [], {}, {}

    # Baselines, trained on nothing in particular, reported once.
    for name, model in (("all-positive", AllPositive()), ("all-negative", AllNegative()),
                        ("keyword-rule", KeywordRule())):
        model.fit(test["text"].astype(str).tolist())
        s = model.predict_proba(test["text"].astype(str).tolist())[:, 1]
        tau = FIXED_THRESHOLD if name in FIXED_THRESHOLD_MODELS else 0.0001
        metrics.append(evaluate_slice(test["label"].astype(int).to_numpy(), s,
                       threshold=tau, slice_name="test_real_internal",
                       model=name, doc_ids=test["doc_id"].to_numpy()))
        scored_frames[name] = test.assign(score=s, pred=(s >= tau).astype(int))
        thresholds[name] = tau

    for arm, train_df in arms.items():
        X = train_df["text"].astype(str).tolist()
        y = train_df["label"].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            print(f"  skipping {arm}: only one class present")
            continue

        is_real = (train_df["source"] != "synthetic").to_numpy()
        weights = class_weights(y, real_mask=is_real)

        for family, fitted, scorer in (
            ("tfidf+lr", build_model(seed=SEED).fit(X, y), None),
            ("embed+mlp",
             SeedAveragedMLP(seed=SEED).fit(encode(X, encoder=args.encoder), y,
                                            sample_weight=weights),
             args.encoder),
        ):
            name = f"{family} [{arm}]"

            def score(frame, fitted=fitted, scorer=scorer):
                texts = frame["text"].astype(str).tolist()
                if scorer:
                    return fitted.predict_proba(encode(texts, encoder=scorer))[:, 1]
                return fitted.predict_proba(texts)[:, 1]

            tau = rcps_threshold(calib.assign(score=score(calib)),
                                 target_recall=args.target_recall,
                                 n_resamples=600)["threshold"]
            s = score(test)
            thresholds[name] = tau
            metrics.append(evaluate_slice(test["label"].astype(int).to_numpy(), s,
                           threshold=tau, slice_name="test_real_internal",
                           model=name, doc_ids=test["doc_id"].to_numpy()))
            scored_frames[name] = test.assign(score=s, pred=(s >= tau).astype(int))

    table = results_table(metrics)
    save_table(table, "training_mix_results",
               caption="Three training arms on the real internal test slice, "
                       "at thresholds fixed on real validation paragraphs")
    print()
    print(table[["model", "n_paragraphs", "n_positive", "prevalence", "threshold",
                 "precision", "recall", "f2", "average_precision"]].round(3).to_string(index=False))

    # Intervals on the headline metric.
    rows = []
    for name, frame in scored_frames.items():
        tau = thresholds[name]
        r = bs.document_bootstrap(frame, bs.make_recall(tau), n_resamples=5000)
        p = bs.document_bootstrap(frame, bs.make_precision(tau), n_resamples=5000)
        ap = bs.document_bootstrap(frame, bs.make_average_precision(), n_resamples=5000)
        rows.append({"model": name,
                     "recall": f"{r['point']:.3f} [{r['low']:.3f}, {r['high']:.3f}]",
                     "precision": f"{p['point']:.3f} [{p['low']:.3f}, {p['high']:.3f}]",
                     "average_precision": f"{ap['point']:.3f} [{ap['low']:.3f}, {ap['high']:.3f}]"})
    intervals = pd.DataFrame(rows)
    save_table(intervals, "training_mix_intervals",
               caption="Document-level bootstrap intervals, real internal test slice")
    print()
    print(intervals.to_string(index=False))

    # What this test set can show at all.
    best = max(scored_frames, key=lambda k: thresholds.get(k, 0))
    outcome = scored_frames[best].assign(
        correct=lambda d: (d["pred"] == d["label"].astype(int)).astype(int))
    rho = intraclass_correlation(outcome, outcome_col="correct")
    n_pos = int((test["label"] == 1).sum())
    mcs = n_pos / max(test.loc[test["label"] == 1, "doc_id"].nunique(), 1)
    power = minimum_detectable_difference(n_pos, mean_cluster_size=mcs, icc=rho)
    save_table(pd.DataFrame([power]), "detectable_difference",
               caption="What the real internal slice can and cannot show")
    print("\nWHAT THIS SLICE CAN SHOW")
    for k, v in power.items():
        print(f"  {k}: {round(v, 4) if isinstance(v, float) else v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
