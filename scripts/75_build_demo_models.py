"""Build missing local demo bundles in models/ without running an evaluation.

Read the published val_real labels and training_mix settings, and only the
training texts from a local exhibit parquet or the private R-49 archive.
Run from the repository root before scripts/60_demo.py. Keep the original
binary thresholds so the presets remain comparable with the published runs.
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from retrospective import DIGEST, EXHIBITS, FIT, SHARE, archive_frame, fit_minilm

from safedoc.app.models import LEXICAL, MINILM
from safedoc.config import MANIFESTS
from safedoc.models.splits import group_holdout
from safedoc.models.tfidf_lr import build_model

LABELS = MANIFESTS / "val_real_labels.jsonl"
SETTINGS = MANIFESTS / "training_mix.json"
FILES = {LEXICAL: "tfidf_lr_real-only.joblib", MINILM: "minilm_real.joblib"}


def training_rows(settings, exhibits, share_dir):
    """Recover script 55's training split by ID before requesting any text."""
    with LABELS.open(encoding="utf-8") as source:
        header = json.loads(next(source))
        labels = pd.DataFrame(json.loads(line) for line in source)
    train, cal = group_holdout(
        labels, test_size=1 - settings["real_train_fraction"], seed=settings["seed"]
    )
    if (
        header["_slice"] != "val_real"
        or [len(train), len(cal)] != settings["train_calibration_rows"]
        or set(train.doc_id).intersection(cal.doc_id)
    ):
        raise ValueError("Unexpected development split. Check the label and training manifests.")
    options = dict(
        filters=[("slice", "=", "val_real"), ("para_id", "in", train.para_id.tolist())],
        columns=["para_id", "doc_id", "n_words", "source", "text"],
    )
    if exhibits:
        texts = pd.read_parquet(exhibits, **options)
    else:
        texts = archive_frame(share_dir, EXHIBITS, **options)
    # why: preserve parquet order for seeded training and reject changed paragraph boundaries.
    rows = texts.merge(train, on=["para_id", "doc_id", "n_words"], validate="one_to_one")
    if len(rows) != len(train) or rows.text.isna().any():
        raise ValueError("Training paragraphs do not match the published IDs and word counts.")
    return rows


def build(arm, train, settings, target, source):
    """Save a complete bundle with training provenance, leaving existing files intact."""
    seed = settings["seed"]
    if arm == LEXICAL:
        model = build_model(seed=seed).fit(train.text.tolist(), train.label.astype(int).to_numpy())
    else:
        model = fit_minilm(train)
        for member in model.members_:
            member.cpu()
        model.device = "cpu"
    # why: an exported source tree can lack Git history.
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = "unknown"
    bundle = dict(
        arm=arm,
        model=model,
        threshold=settings["thresholds"][arm],
        encoder=FIT["encoder"] if arm == MINILM else None,
        git_commit=commit,
        created=datetime.now(UTC).isoformat(),
        inputs=[str(source), LABELS.name, SETTINGS.name],
        training_rows=len(train),
        fit=FIT if arm == MINILM else {"seed": seed},
        read_frozen_test_slice=False,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / target.name
        joblib.dump(bundle, path)
        # why: publish atomically without replacing a bundle made by another process.
        target.hardlink_to(path)
    print(f"Saved {target}")


def main():
    """Build either or both missing models without touching published results."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--exhibits", type=Path, help="Local paragraphs_exhibits.parquet")
    source.add_argument("--share-dir", type=Path, default=SHARE, help="Private R-49 archive folder")
    parser.add_argument("--model", choices=["tfidf", "minilm", "both"], default="both")
    args = parser.parse_args()
    settings = json.loads(SETTINGS.read_text())
    train = None
    for name, arm in (("tfidf", LEXICAL), ("minilm", MINILM)):
        if args.model not in ("both", name):
            continue
        target = Path("models") / FILES[arm]
        if target.exists():
            print(f"Keeping {target}")
            continue
        if train is None:
            if not args.exhibits and not args.share_dir.is_dir():
                parser.error("Provide --exhibits or --share-dir. See README.md for demo setup.")
            train = training_rows(settings, args.exhibits, args.share_dir)
        source_id = args.exhibits or f"{args.share_dir} (archive SHA256 {DIGEST})/{EXHIBITS}"
        build(arm, train, settings, target, source_id)


if __name__ == "__main__":
    main()
