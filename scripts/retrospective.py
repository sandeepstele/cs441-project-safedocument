"""Support R-49 replays (scripts 72–74) and demo training (script 75).

Read only named parquet members of the original split team archive. Each replay
creates a fresh output directory so a replay cannot replace published results.
"""

import argparse
import datetime
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

MODEL = "finetune+minilm [real-only]"
# why: reproduce the five-seed R-49 recipe for both calibration and the demo.
FIT = dict(encoder="minilm", seed=441, n_seeds=5, step_budget=800)
# why: R-49 fixed these rounded candidates before the archived comparison.
CUTS = (0.0042, 0.207, 0.230)
SCORES = "data/interim/negative_slice_scores.parquet"
EXHIBITS = "data/processed/paragraphs_exhibits.parquet"
SHARE = Path("human-label-safe-doc-team-share")
DIGEST = "14bf47256db622f27777b7342d2590429e72f0bc625e7a67f2a48c4ff0003c6f"


def fit_minilm(train):
    """Fit the real-only ensemble on the training partition supplied by scripts 72 and 75."""
    from safedoc.models.embed_mlp import class_weights
    from safedoc.models.finetune import FineTunedEncoder

    y = train.label.astype(int).to_numpy()
    weights = class_weights(y, real_mask=train.source.ne("synthetic").to_numpy())
    model = FineTunedEncoder(**FIT, verbose=True)
    model.fit(train.text.tolist(), y, sample_weight=weights)
    return model


def archive_frame(folder, member, **options):
    """Read selected parquet fields from a checksum-verified team share."""
    blob = b"".join(p.read_bytes() for p in sorted(folder.glob("safedocument-full.tar.gz.part_??")))
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError(f"Missing or incorrect R-49 archive parts in {folder}")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        with archive.extractfile(f"cs441-project-safedocument/{member}") as stream:
            return pd.read_parquet(io.BytesIO(stream.read()), **options)


def run(name, caption, calculate, members, *, human=False, sweep=False):
    """Parse access flags and log inputs before invoking the analysis callback."""
    parser = argparse.ArgumentParser(description=caption)
    parser.add_argument("--share-dir", type=Path, default=SHARE)
    if sweep:
        source = parser.add_mutually_exclusive_group()
        source.add_argument(
            "--save-demo-model", action="store_true", help="Save the fitted ensemble for script 60"
        )
        source.add_argument("--calibration-csv", type=Path, help="Reuse a local script 72 refit")
    else:
        parser.add_argument("--include-frozen-test", required=True, action="store_true")
    if human:
        parser.add_argument("--include-human-labels", required=True, action="store_true")
    args = parser.parse_args()
    root = Path("reports")
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=name + "-", dir=root))
    print(out, flush=True)
    log = out / "manifest.json"
    meta = dict(
        script=parser.prog,
        time=datetime.datetime.now().astimezone().isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        read_frozen_test_slice=vars(args).get("include_frozen_test", False),
        read_human_reliability_sample=vars(args).get("include_human_labels", False),
        reason=caption,
        status="started",
        model=MODEL,
        cutoffs=CUTS,
    )
    if sweep and args.calibration_csv:
        meta.update(
            inputs=[str(args.calibration_csv)],
            calibration_sha256=hashlib.sha256(args.calibration_csv.read_bytes()).hexdigest(),
        )
    else:
        meta.update(inputs=members, share_dir=str(args.share_dir), archive_sha256=DIGEST)
    log.write_text(json.dumps(meta, indent=2) + "\n")
    table = calculate(args, out, meta)
    table.to_csv(out / (name + ".csv"), index=False)
    with (out / (name + ".md")).open("w") as stream:
        print(caption + "\n", file=stream)
        print("| " + " | ".join(table.columns) + " |", file=stream)
        print("|" + "---|" * len(table.columns), file=stream)
        for row in table.itertuples(index=False, name=None):
            cells = []
            for key, value in zip(table.columns, row, strict=True):
                if pd.isna(value):
                    cells.append("—")
                elif isinstance(value, float) and key not in ("threshold", "cutoff"):
                    cells.append(f"{value:.4f}")
                else:
                    cells.append(str(value))
            print("| " + " | ".join(cells) + " |", file=stream)
    meta.update(rows=len(table), status="complete", table=name + ".csv")
    log.write_text(json.dumps(meta, indent=2) + "\n")
