"""Launch the SafeDocument demo.

Loads the trained model and the frozen threshold, then serves the Gradio app
locally. Nothing leaves the machine: that is the point of the project, and a
demo that uploaded the document to check whether it was confidential would
have already done the thing the user was trying to avoid.
"""

from __future__ import annotations

import argparse
import json
import sys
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

    path = MODEL_DIR / f"embed_mlp_{encoder}.joblib"
    if path.exists():
        print(f"loaded trained model: {path}")
        return joblib.load(path), encoder

    from safedoc.models.keyword import KeywordRule

    print("WARNING: no trained model found; falling back to the keyword rule.")
    print(f"         Train one first, or expect baseline-quality output.")
    return KeywordRule().fit([]), encoder


def frozen_threshold(model_name: str) -> float:
    """Read the threshold fixed on real validation data, if one exists."""
    path = TABLES / "threshold_calibration.csv"
    if not path.exists():
        print("WARNING: no frozen threshold; using 0.5, which is not calibrated.")
        return 0.5
    import pandas as pd

    table = pd.read_csv(path)
    row = table[table["model"].str.contains(model_name, case=False, na=False)]
    if row.empty:
        return float(table["threshold"].iloc[0])
    return float(row["threshold"].iloc[0])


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
