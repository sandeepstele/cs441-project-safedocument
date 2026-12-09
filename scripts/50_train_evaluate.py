"""Train every model, fix the threshold on real validation data, score once.

The order here is the experimental protocol, not a convenience:

1.  Fit on training data only.
2.  Choose the operating threshold on REAL validation paragraphs, by RCPS.
3.  Score the test slices ONCE, at that frozen threshold.
4.  Report each slice separately, with prevalence beside every rate and a
    document-level interval around every headline number.

Trivial baselines are always included. On the closest published task an
all-positive baseline beat every trained classifier on F1, so a table without
that row cannot be read.

STATUS, recorded 2026-12-09: **this script has never run to completion, and it
is superseded by `scripts/55_training_mix.py`.** None of its four outputs --
`headline_results`, `threshold_calibration`, `per_category_recall`,
`document_level` -- exists in any commit. Script 55 runs the same protocol
across three training arms rather than one, and every number in the report
comes from it; `threshold_calibration` and the per-category tables are now
written by 55 under the same names.

The one output nothing else produces is `document_level` -- metrics with the
DOCUMENT as the unit rather than the paragraph. That is a real gap and it is
stated as one in the report rather than quietly filled: document-level recall
is mechanically more forgiving than paragraph-level recall
(P(flagged | k confidential paragraphs) = 1 - (1 - recall)^k, so 96% at k = 2
for a paragraph recall of 0.80), and offering it as evidence for the 0.90
paragraph target would be a category error. It is worth reporting beside the
headline, not instead of it.

Do not run this script expecting it to agree with the report. It would refit
on a different split and overwrite tables 55 owns.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from safedoc import schema
from safedoc.config import INTERIM, PROCESSED, SEED
from safedoc.eval import bootstrap as bs
from safedoc.eval.metrics import (
    by_category,
    document_level,
    evaluate_slice,
    rcps_threshold,
    results_table,
)
from safedoc.eval.report import save_table
from safedoc.models.embed_mlp import SeedAveragedMLP, class_weights, encode
from safedoc.models.keyword import (
    FIXED_THRESHOLD,
    FIXED_THRESHOLD_MODELS,
    AllNegative,
    AllPositive,
    KeywordRule,
)
from safedoc.models.splits import assert_disjoint, freeze_hash
from safedoc.models.tfidf_lr import build_model, top_features


def load_corpus() -> pd.DataFrame:
    shards = sorted(PROCESSED.glob("paragraphs_*.parquet")) + sorted(
        PROCESSED.glob("synthetic_*.parquet")
    )
    if not shards:
        raise SystemExit("no paragraph shards; run scripts/30_build_paragraphs.py")
    df = pd.concat([schema.read(p) for p in shards], ignore_index=True)
    return df


def merge_llm_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Attach adjudicated labels where they exist.

    Until humans adjudicate, the two LLM annotators' agreement stands in: a
    paragraph both annotators agree on is treated as labelled, and one they
    split on is left unlabelled rather than resolved by coin-flip. That keeps
    the disagreements visible as the human queue they are.
    """
    out = df.copy()
    for slice_name in ("val_real", "test_real_internal"):
        a_path = INTERIM / f"labels_{slice_name}_llm_a.jsonl"
        b_path = INTERIM / f"labels_{slice_name}_llm_b.jsonl"
        if not (a_path.exists() and b_path.exists()):
            continue
        a = pd.read_json(a_path, lines=True).set_index("para_id")
        b = pd.read_json(b_path, lines=True).set_index("para_id")
        common = a.index.intersection(b.index)
        agree = common[(a.loc[common, "label"] == b.loc[common, "label"])
                       & a.loc[common, "label"].notna()]

        mask = out["para_id"].isin(agree)
        labels = out.loc[mask, "para_id"].map(a.loc[agree, "label"])
        cats = out.loc[mask, "para_id"].map(a.loc[agree, "category"])
        out.loc[mask, "label"] = labels.astype("Int8")
        out.loc[mask, "label_category"] = cats
        out.loc[mask, "label_source"] = "adjudicated"
        print(f"  {slice_name}: {len(common):,} double-labelled, "
              f"{len(agree):,} agreed ({len(agree)/max(len(common),1):.1%}), "
              f"{len(common)-len(agree):,} queued for human adjudication")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--target-recall", type=float, default=0.90)
    args = parser.parse_args()

    print("loading corpus")
    df = load_corpus()
    df = merge_llm_labels(df)

    labelled = df[df["label"].notna()].copy()
    train = labelled[labelled["slice"] == "train"]
    val = labelled[labelled["slice"] == "val_real"]
    tests = {name: labelled[labelled["slice"] == name]
             for name in ("test_real_internal", "test_real_public", "test_synthetic")
             if (labelled["slice"] == name).any()}

    print(f"\n  train {len(train):,} | val_real {len(val):,} | "
          + " | ".join(f"{k} {len(v):,}" for k, v in tests.items()))

    if train.empty or val.empty:
        print("\nNot enough labelled data yet: need a non-empty train and val_real.",
              file=sys.stderr)
        return 1

    assert_disjoint(train, val, *tests.values(),
                    names=("train", "val_real", *tests.keys()))
    print("  group-disjointness: OK")

    for name, block in tests.items():
        print(f"  freeze hash [{name}]: {freeze_hash(block)[:16]}")

    # --- fit --------------------------------------------------------------
    print("\nfitting models")
    X_train = train["text"].astype(str).tolist()
    y_train = train["label"].astype(int).to_numpy()

    models: dict[str, object] = {}
    models["all-positive"] = AllPositive().fit(X_train)
    models["all-negative"] = AllNegative().fit(X_train)
    models["keyword-rule"] = KeywordRule().fit(X_train)

    tfidf = build_model(seed=SEED).fit(X_train, y_train)
    models["tfidf+lr"] = tfidf
    print("  tfidf+lr top features:",
          ", ".join(f for f, _ in top_features(tfidf, 10)))

    emb_train = encode(X_train, encoder=args.encoder)
    weights = class_weights(y_train, real_mask=(train["source"] != "synthetic").to_numpy())
    mlp = SeedAveragedMLP(seed=SEED).fit(emb_train, y_train, sample_weight=weights)
    models[f"embed({args.encoder})+mlp"] = mlp

    def score(model, frame: pd.DataFrame) -> np.ndarray:
        texts = frame["text"].astype(str).tolist()
        if isinstance(model, SeedAveragedMLP):
            return model.predict_proba(encode(texts, encoder=args.encoder))[:, 1]
        return model.predict_proba(texts)[:, 1]

    # --- threshold on REAL validation -------------------------------------
    print("\nchoosing thresholds on real validation paragraphs (RCPS)")
    thresholds, calib_rows = {}, []
    for name, model in models.items():
        if name in FIXED_THRESHOLD_MODELS:
            # A constant predictor has no operating point to choose. Running
            # a threshold search on one produces a meaningless result: the
            # all-negative model scores 0 everywhere, so a fallback to the
            # minimum candidate flags everything and reports recall 1.000 for
            # the model that predicts nothing.
            thresholds[name] = FIXED_THRESHOLD
            print(f"  {name:22s} fixed threshold {FIXED_THRESHOLD} (constant predictor)")
            continue
        v = val.assign(score=score(model, val))
        try:
            r = rcps_threshold(v, target_recall=args.target_recall, n_resamples=600)
        except ValueError as exc:
            print(f"  {name}: {exc}")
            thresholds[name] = 0.5
            continue
        thresholds[name] = r["threshold"]
        calib_rows.append({k: v2 for k, v2 in r.items() if k != "scan"} | {"model": name})
        print(f"  {name:22s} tau={r['threshold']:.4f}  "
              f"val recall={r['validation_recall']:.3f} "
              f"[{r['validation_recall_lower']:.3f}, {r['validation_recall_upper']:.3f}]")
    if calib_rows:
        save_table(pd.DataFrame(calib_rows), "threshold_calibration",
                   caption="Thresholds fixed on real validation paragraphs by RCPS")

    # --- score the test slices ONCE ---------------------------------------
    print("\nscoring test slices")
    metrics, intervals, cat_rows = [], {}, []
    for slice_name, block in tests.items():
        for name, model in models.items():
            s = score(model, block)
            tau = thresholds[name]
            m = evaluate_slice(block["label"].astype(int).to_numpy(), s,
                               threshold=tau, slice_name=slice_name, model=name,
                               doc_ids=block["doc_id"].to_numpy())
            metrics.append(m)

            scored = block.assign(score=s)
            if block["label"].astype(int).sum() > 0:
                for metric, fn in (("recall", bs.make_recall(tau)),
                                   ("precision", bs.make_precision(tau)),
                                   ("f2", bs.make_fbeta(tau))):
                    r = bs.document_bootstrap(scored, fn, n_resamples=2000)
                    intervals.setdefault((slice_name, name), {})[metric] = r
                if slice_name == "test_real_internal":
                    cat_rows.append(by_category(scored, threshold=tau, model=name))

    table = results_table(metrics)
    save_table(table, "headline_results",
               caption="Per-slice results at the validation-frozen threshold")
    print()
    print(table.to_string(index=False))

    if cat_rows:
        save_table(pd.concat(cat_rows, ignore_index=True), "per_category_recall",
                   caption="Recall per confidential category, real internal slice")

    # Document-level view, reported separately and never as paragraph evidence.
    doc_rows = []
    for slice_name, block in tests.items():
        for name, model in models.items():
            doc_rows.append({"slice": slice_name, "model": name,
                             **document_level(block["label"].astype(int).to_numpy(),
                                              score(model, block),
                                              block["doc_id"].to_numpy(),
                                              threshold=thresholds[name])})
    save_table(pd.DataFrame(doc_rows), "document_level",
               caption="Document-level sensitivity and specificity under an any-flag rule")

    print("\ntables written to results/tables/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
