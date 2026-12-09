"""Launch the SafeDocument demo.

Loads the trained model and the frozen threshold, then serves the Gradio app
locally. Nothing leaves the machine: that is the point of the project, and a
demo that uploaded the document to check whether it was confidential would
have already done the thing the user was trying to avoid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from safedoc.app.demo import build_app
from safedoc.config import TABLES

MODEL_DIR = Path("models")


def load_model(encoder: str):
    """Load the saved model, or fall back to the keyword rule.

    The fallback exists so the demo is always runnable -- during development,
    in a presentation, on a machine that never trained anything. It prints
    which model it is using, so a screenshot can never silently show the
    baseline while claiming to show the proposed model.
    """
    import joblib

    # why: the saved bundle is whichever arm won on average precision, which
    # on the frozen run is the LEXICAL model -- so this looks for any
    # `*.joblib` in models/ rather than the hard-coded
    # `embed_mlp_<encoder>.joblib` it used to demand. That filename was never
    # written by anything: no script in the repository called `joblib.dump`,
    # so this lookup always missed and the demo always served the keyword rule
    # while announcing itself as the project's demo. The bundle carries its
    # own arm name, threshold and encoder so the demo cannot disagree with the
    # run that produced it.
    bundles = sorted(MODEL_DIR.glob("*.joblib")) if MODEL_DIR.exists() else []
    if bundles:
        bundle = joblib.load(bundles[0])
        if isinstance(bundle, dict) and "model" in bundle:
            print(f"loaded trained model: {bundles[0].name}")
            print(f"  arm       : {bundle.get('arm')}")
            print(f"  threshold : {bundle.get('threshold')}")
            print(f"  from commit: {bundle.get('git_commit', 'unknown')}")
            return bundle["model"], bundle.get("encoder") or encoder
        print(f"loaded trained model: {bundles[0].name}")
        return bundle, encoder

    from safedoc.models.keyword import KeywordRule

    print("WARNING: no trained model found; falling back to the keyword rule.")
    print("         Train one first, or expect baseline-quality output.")
    return KeywordRule().fit([]), encoder


def frozen_threshold(model_name: str) -> float:
    """Read the threshold fixed on real validation data, if one exists.

    Args:
        model_name: Substring of the arm name to look up.

    Returns:
        The RCPS-calibrated threshold for that arm, or 0.5 with a warning if
        no calibration table is on disk.

    # why: two tables are tried, not one. `threshold_calibration.csv` is
    # produced by `scripts/55_training_mix.py`; it was previously produced
    # only by `scripts/50_train_evaluate.py`, which has never run to
    # completion, so this function silently returned 0.5 on every demo that
    # has ever been launched. `training_mix_results.csv` is the fallback
    # because it carries the same `threshold` column and is older.
    """
    import pandas as pd

    for name in ("threshold_calibration.csv", "training_mix_results.csv"):
        path = TABLES / name
        if not path.exists():
            continue
        table = pd.read_csv(path)
        if "threshold" not in table.columns or "model" not in table.columns:
            continue
        row = table[table["model"].astype(str).str.contains(
            model_name, case=False, na=False, regex=False)]
        if not row.empty:
            tau = float(row["threshold"].iloc[0])
            print(f"frozen threshold for {model_name!r}: {tau} (from {name})")
            return tau
    print("WARNING: no frozen threshold; using 0.5, which is not calibrated.")
    return 0.5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true",
                        help="create a public link (off by default: the whole "
                             "point is that documents stay local)")
    args = parser.parse_args()

    model, encoder = load_model(args.encoder)
    threshold = frozen_threshold("embed")
    print(f"threshold: {threshold:.4f}")

    app = build_app(model, encoder=encoder, threshold=threshold)
    app.launch(server_port=args.port, share=args.share, inbrowser=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
