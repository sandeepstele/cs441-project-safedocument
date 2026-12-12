"""Print aggregate calibration agreement for the local website MiniLM refit.

Run from the repo root with the trusted demo bundle and R-49 team archive.
Compare the original binary decisions by paragraph ID without reading test
rows or applying the website's review band. Redirect stdout to save the JSON.
"""

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from retrospective import CUTS, DIGEST, EXHIBITS, MODEL, SCORES, SHARE, archive_frame

from safedoc.config import MANIFESTS


def main():
    """Check the original calibration IDs and compare all four published cutoffs."""
    original = json.loads((MANIFESTS / "training_mix.json").read_text())
    scores = archive_frame(
        SHARE,
        SCORES,
        filters=[("slice", "=", "calibration"), ("model", "=", MODEL)],
        columns=["para_id", "score"],
    )
    if len(scores) != original["calibration_paragraphs"] or not scores.para_id.is_unique:
        raise ValueError("Unexpected calibration IDs")
    rows = archive_frame(
        SHARE,
        EXHIBITS,
        filters=[("slice", "=", "val_real"), ("para_id", "in", scores.para_id.tolist())],
        columns=["para_id", "text"],
    ).merge(scores, on="para_id", validate="one_to_one")
    if len(rows) != len(scores):
        raise ValueError("Incomplete calibration text")
    path = Path("models/minilm_real.joblib")
    bundle = joblib.load(path)
    if bundle["arm"] != MODEL:
        raise ValueError("Expected the real-only MiniLM ensemble")
    refit = bundle["model"].predict_proba(rows.text.tolist())[:, 1]
    archived = rows.score.to_numpy()
    delta = np.abs(refit - archived)
    if not np.isfinite(delta).all():
        raise ValueError("Invalid probability")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(
        script=Path(__file__).name,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        created=datetime.now(UTC).isoformat(),
        original_commit=original["git_commit"],
        model=MODEL,
        inputs=[SCORES, EXHIBITS, "data/manifests/training_mix.json", str(path)],
        archive_sha256=DIGEST,
        bundle_sha256=digest,
        read_frozen_test_slice=False,
        calibration_paragraphs=len(rows),
        mean_absolute_difference=float(delta.mean()),
        max_absolute_difference=float(delta.max()),
        changed_binary_decisions={
            str(t): int(np.count_nonzero((refit >= t) != (archived >= t)))
            for t in (original["thresholds"][MODEL], *CUTS)
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
