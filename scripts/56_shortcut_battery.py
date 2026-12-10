"""Crippled-baseline diagnostics on the real validation slice.

Produces:
    results/tables/source_probe.{csv,md}       raw and entity-masked separability
    results/tables/shortcut_battery.{csv,md}   one row per probe
    results/tables/marker_ablation.{csv,md}    recall with and without markers
    data/manifests/shortcut_battery.json      provenance for both

Reads:
    data/processed/paragraphs_exhibits.parquet  (val_real, labelled)
    data/processed/paragraphs_ucsf.parquet      (source probe only; NOT training
                                               -- all 648 are unlabelled)
    data/processed/synthetic_train.parquet      (train)

Called from the command line; nothing imports it.

Why `val_real` and not the headline slice: these probes ask whether the slice
design admits a shortcut, and the answer is only actionable while the design
can still change. The test slice is frozen (R-9, `data/manifests/test_freeze.json`),
so running them there would produce a number nobody is allowed to act on, and
`length_only` and `label_shuffle_control` both refit on the rows they score.
`val_real` is labelled, unfrozen, and drawn from the same extraction pipeline,
so a shortcut present in the corpus shows up here.

The probes answer, in order:
  - does paragraph length alone predict the label (form rather than content);
  - how far obvious confidentiality vocabulary gets on its own;
  - does the harness itself leak, which must come back at chance;
  - how much recall rests on author-typed markers.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import git_commit  # noqa: E402

from safedoc import schema  # noqa: E402
from safedoc.config import MANIFESTS, PROCESSED, SEED  # noqa: E402
from safedoc.eval import shortcuts  # noqa: E402
from safedoc.eval.metrics import rcps_threshold  # noqa: E402
from safedoc.eval.report import save_table  # noqa: E402
from safedoc.models.tfidf_lr import build_model  # noqa: E402
from safedoc.text.entities import add_masked_column  # noqa: E402

INPUTS = {
    "exhibits": PROCESSED / "paragraphs_exhibits.parquet",
    "ucsf": PROCESSED / "paragraphs_ucsf.parquet",
    "synthetic": PROCESSED / "synthetic_train.parquet",
}


def _top_terms(df: pd.DataFrame, text_col: str, n: int = 8) -> dict:
    """The terms that most distinguish exhibits from UCSF in one text view.

    `shortcuts.source_probe` returns only an AUC, so the interpretation -- WHAT
    the probe keys on -- is computed here. Without it a high AUC cannot be read
    as "subject matter" rather than "identity", which is the whole question.

    Args:
        df: Frame with `text_col` and a binary `corpus` column.
        text_col: Which view to fit on, `text` or `text_masked`.
        n: Terms per side.

    Returns:
        ``{"top_exhibit_features": str, "top_ucsf_features": str}``, each a
        comma-joined list ordered by coefficient magnitude.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(df[text_col].astype(str))
    y = (df["corpus"] == "exhibit").to_numpy(dtype=int)
    coef = LogisticRegression(max_iter=1000, random_state=SEED).fit(X, y).coef_[0]
    terms = vec.get_feature_names_out()
    order = coef.argsort()
    return {
        "top_exhibit_features": ", ".join(terms[order[::-1][:n]]),
        "top_ucsf_features": ", ".join(terms[order[:n]]),
    }


#: The slice that must not enter any diagnostic without an explicit flag.
FROZEN_SLICE = "test_real_internal"


def main() -> int:
    """Run the battery, write both tables and a provenance record."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-frozen-test", action="store_true",
        help=("pool the frozen test slice into the source probe. CLAUDE.md "
              "forbids reading it; passing this is a disclosable act and the "
              "manifest records it."))
    args = parser.parse_args()

    exhibits = schema.read(INPUTS["exhibits"])
    val = exhibits[(exhibits["slice"] == "val_real") & exhibits["label"].notna()].copy()
    if val.empty:
        print("no labelled val_real paragraphs; run 46_apply_labels.py first")
        return 1

    # --- Source separability, raw and with entities masked -------------------
    # why: an earlier source_probe.csv carried one row (raw, AUC 0.973) and
    # DECISIONS.md R-1 closed U-1 on a masked figure of 0.965 that NO code
    # path produced. Rule 6 makes that unreportable, and the masked arm is not
    # a footnote to the raw one -- it is the measurement that decides whether
    # the two corpora differ by subject matter or by identity, since the raw
    # probe's top features (google, adx, mckinsey, purdue) are precisely the
    # tokens masking removes. So it is measured here and allowed to land
    # wherever it lands.
    #
    # why: the target is an explicit BINARY `corpus` column, not `source`.
    # `source_probe` predicts `y == y[0]`, so pointing it at `source` -- which
    # holds five values across these two corpora -- makes it a one-vs-rest
    # probe against whichever source sits at row 0, and the AUC then depends
    # on row order. A binary column asks the question the probe is named for.
    #
    # why: run on the whole UNFROZEN paragraph corpus, NOT the frozen test
    # slice. This comment said exactly that from the start while the code did
    # the opposite: `exhibits` is the whole parquet, so val_real (873) +
    # test_real_internal (1,100) + unsampled (1,570) were all pooled, 26.3% of
    # the probe frame was frozen, and both the cross-validated probe AND the
    # un-cross-validated `_top_terms` fit were trained on frozen test text.
    # The caption then called all 4,191 rows "unfrozen". Found by an external
    # audit, 2026-12-09; see DECISIONS.md R-31. A comment that asserts the
    # opposite of its code is worse than no comment, so the filter below is
    # what now makes the comment true.
    frozen = exhibits["slice"] == FROZEN_SLICE
    if not args.include_frozen_test:
        exhibits = exhibits[~frozen]
    elif frozen.any():
        print(f"WARNING: including {int(frozen.sum())} FROZEN paragraphs in the "
              "probe. CLAUDE.md forbids reading that slice; the manifest records "
              "this.", file=sys.stderr)

    probe_frame = pd.concat([
        exhibits.assign(corpus="exhibit"),
        schema.read(INPUTS["ucsf"]).assign(corpus="ucsf"),
    ], ignore_index=True)
    probe_frame = probe_frame[probe_frame["text"].astype(str).str.strip() != ""]
    probe_frame = add_masked_column(probe_frame)

    raw = shortcuts.source_probe(probe_frame, target="corpus", seed=SEED)
    masked_frame = probe_frame.assign(text=probe_frame["text_masked"])
    masked = shortcuts.source_probe(masked_frame, target="corpus", seed=SEED)
    probe_rows = [
        {"probe": "source_probe_exhibit_vs_ucsf", "arm": "raw text",
         "auc": raw["auc"], **_top_terms(probe_frame, "text")},
        {"probe": "source_probe_exhibit_vs_ucsf", "arm": "entities masked",
         "auc": masked["auc"], **_top_terms(probe_frame, "text_masked")},
    ]
    probe_table = pd.DataFrame(probe_rows)
    probe_table["auc_drop_from_masking"] = [
        None, (raw["auc"] - masked["auc"]) if (raw["auc"] and masked["auc"]) else None]
    save_table(probe_table, "source_probe",
               caption=f"Source separability on {len(probe_frame):,} unfrozen "
                       f"paragraphs, raw and with organisations, products, "
                       f"people, emails and URLs masked. Masking is partial by "
                       f"design; see safedoc.text.entities.")
    print(probe_table.to_string(index=False))
    print()

    rows = [
        {"probe": "length_only", "asks": "does length alone predict the label",
         **shortcuts.length_only(val, seed=SEED)},
        {"probe": "keyword_only", "asks": "how far obvious vocabulary gets alone",
         **shortcuts.keyword_only(val)},
        {"probe": "label_shuffle_control", "asks": "does the harness leak (must be ~0.5)",
         **shortcuts.label_shuffle_control(val, seed=SEED)},
    ]
    battery = pd.DataFrame(rows)
    save_table(battery, "shortcut_battery",
               caption=f"Crippled baselines on {len(val)} labelled val_real "
                       f"paragraphs from {val['group_id'].nunique()} documents")
    print(battery.to_string(index=False))

    # why: the ablation needs a model that never saw val_real, so it trains on
    # the two training slices only. The threshold is then fixed on val by RCPS,
    # which makes the absolute recall optimistic -- it is chosen on the rows it
    # scores -- but the quantity of interest is the DROP when markers are
    # masked, and both arms share that one threshold.
    # why: SYNTHETIC ONLY, and the UCSF concat that used to be here is gone
    # because it contributed nothing. All 648 UCSF paragraphs are unlabelled,
    # every fitting path filters `label.notna()`, so the filter dropped all of
    # them and the model was synthetic-only while the caption said
    # "synthetic+ucsf". Concatenating a frame that is always discarded is
    # worse than not concatenating it: it documents an intent the code does
    # not carry out. See O-7 in docs/DECISIONS.md for why UCSF is not used as
    # assumed negatives.
    train = schema.read(INPUTS["synthetic"])
    train = train[train["label"].notna()]
    model = build_model(seed=SEED).fit(
        train["text"].astype(str).tolist(), train["label"].astype(int).to_numpy())

    scored = val.assign(score=model.predict_proba(val["text"].astype(str).tolist())[:, 1])
    rcps = rcps_threshold(scored, target_recall=0.90)
    tau = float(rcps["threshold"])
    ablation = pd.DataFrame([
        {"model": "tfidf+lr trained on synthetic only", "threshold": tau,
         **shortcuts.marker_ablation(val, model, threshold=tau)}
    ])
    save_table(ablation, "marker_ablation",
               caption="Recall when author-typed confidentiality markers are masked, "
                       "val_real, threshold fixed by RCPS on this slice")
    print()
    print(ablation.to_string(index=False))

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / "shortcut_battery.json").write_text(json.dumps({
        "run_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "script": "scripts/56_shortcut_battery.py",
        "inputs": {k: str(v) for k, v in INPUTS.items()},
        "slice": "val_real",
        "n_paragraphs": int(len(val)),
        "n_documents": int(val["group_id"].nunique()),
        "n_positive": int(val["label"].sum()),
        "seed": SEED,
        "rcps": rcps,
        "source_probe": probe_rows,
        # why: the help text and the stderr warning both promise the
        # manifest records this, and CLAUDE.md requires it. The promise
        # shipped without the code until 2026-12-09, so passing the flag
        # was an undisclosable act -- the half of the fix that mattered.
        "read_frozen_test_slice": bool(args.include_frozen_test),
        "n_probe_paragraphs": int(len(probe_frame)),
        "probes": rows,
        "marker_ablation": ablation.to_dict(orient="records")[0],
    }, indent=2, default=str) + "\n")
    print(f"\nprovenance -> {MANIFESTS / 'shortcut_battery.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
