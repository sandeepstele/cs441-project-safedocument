"""Exercise script 75 on synthetic local fixtures without downloading weights."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import pandas as pd
import pytest

from safedoc.app.models import LEXICAL, MINILM


@pytest.fixture
def builder(monkeypatch):
    """Make the numbered script importable with its sibling helpers."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("75_build_demo_models")


def test_build_reads_only_training_text(builder, tmp_path, monkeypatch):
    """Join development labels to an unlabelled shard and reject incomplete data."""
    labels = pd.DataFrame(
        dict(para_id=i, doc_id=i, group_id=i, n_words=2, label=i % 2) for i in range(10)
    )
    manifest = tmp_path / "labels.jsonl"
    manifest.write_text('{"_slice":"val_real"}\n' + labels.to_json(orient="records", lines=True))
    monkeypatch.setattr(builder, "LABELS", manifest)
    settings = dict(real_train_fraction=0.5, train_calibration_rows=[5, 5], seed=441)
    shard = tmp_path / "exhibits.parquet"
    texts = labels[["para_id", "doc_id", "n_words"]].assign(
        source="fixture", text="example input", slice="val_real"
    )
    texts.to_parquet(shard)
    rows = builder.training_rows(settings, shard, None)
    _, held_out = builder.group_holdout(labels, test_size=0.5, seed=441)
    assert len(rows) == 5 and set(rows.doc_id).isdisjoint(held_out.doc_id)
    texts.loc[texts.para_id == rows.para_id.iloc[0], "slice"] = "excluded"
    texts.to_parquet(shard)
    with pytest.raises(ValueError, match="do not match"):
        builder.training_rows(settings, shard, None)


def test_minilm_bundle_and_skip_existing(builder, monkeypatch, tmp_path):
    """Make the demo bundle portable and never retrain over an existing file."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builder.subprocess, "check_output", lambda *a, **kw: "fixture")
    monkeypatch.setattr(builder, "training_rows", Mock(return_value=[1, 2]))
    fit = Mock(return_value=SimpleNamespace(device="mps", members_=[]))
    monkeypatch.setattr(builder, "fit_minilm", fit)
    monkeypatch.setattr(sys, "argv", ["75_build_demo_models.py", "--share-dir", "."])
    Path("models").mkdir()
    lexical = Path("models") / builder.FILES[LEXICAL]
    lexical.write_bytes(b"keep")
    builder.main()
    builder.main()
    fit.assert_called_once()
    assert lexical.read_bytes() == b"keep"
    bundle = joblib.load(Path("models") / builder.FILES[MINILM])
    assert bundle["model"].device == "cpu"
    assert bundle["threshold"] == json.loads(builder.SETTINGS.read_text())["thresholds"][MINILM]
    assert bundle["read_frozen_test_slice"] is False
