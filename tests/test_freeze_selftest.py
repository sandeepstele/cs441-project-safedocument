"""Prove the freeze guard actually fires.

A guard that never trips is worse than no guard, because it buys false
confidence. These tests build a throwaway test slice in a tmp directory,
freeze it, tamper with it, and assert the tamper is caught.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

import freeze_lib
from safedoc import config
from safedoc.schema import write


def _slice_frame(labels, prefix="x"):
    rows = []
    for i, lab in enumerate(labels):
        rows.append(
            {
                "para_id": f"{prefix}:p{i:04d}",
                "doc_id": prefix,
                "para_idx": i,
                "source": "exhibit_doj_google_2023",
                "slice": "test_real_internal",
                "company_id": "GOOG",
                "doc_type": "email",
                "group_id": prefix,
                "text": f"paragraph {i}",
                "text_raw": f"paragraph {i}",
                "label": lab,
                "label_category": "deal_terms" if lab == 1 else None,
                "label_source": "adjudicated",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point freeze_lib at a tmp data dir instead of the real one."""
    processed = tmp_path / "processed"
    manifests = tmp_path / "manifests"
    processed.mkdir()
    manifests.mkdir()
    monkeypatch.setattr(config, "PROCESSED", processed)
    monkeypatch.setattr(config, "INTERIM", tmp_path / "interim")
    monkeypatch.setattr(config, "MANIFESTS", manifests)
    (tmp_path / "interim").mkdir()
    monkeypatch.setattr(freeze_lib, "FREEZE_PATH", manifests / "test_freeze.json")
    return processed


def _freeze_now():
    payload = {
        "frozen_at": "2026-12-09T12:00:00-06:00",
        "git_commit": "deadbeef",
        "reason": "selftest",
        "slices": freeze_lib.current_digests(),
        "history": [],
    }
    freeze_lib.FREEZE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def test_digest_is_stable_across_row_order(sandbox):
    a = _slice_frame([1, 0, 1])
    b = a.iloc[::-1].reset_index(drop=True)
    assert freeze_lib.digest_slice(a) == freeze_lib.digest_slice(b)


def test_digest_changes_when_a_label_flips(sandbox):
    a = _slice_frame([1, 0, 1])
    b = _slice_frame([1, 1, 1])
    assert freeze_lib.digest_slice(a) != freeze_lib.digest_slice(b)


def test_digest_changes_when_a_paragraph_is_added(sandbox):
    a = _slice_frame([1, 0])
    b = _slice_frame([1, 0, 0])
    assert freeze_lib.digest_slice(a) != freeze_lib.digest_slice(b)


def test_clean_slice_freezes_and_matches(sandbox):
    write(_slice_frame([1, 0, 1, 0]), sandbox / "test_internal.parquet")
    frozen = _freeze_now()
    now = freeze_lib.current_digests()
    assert now["test_real_internal"]["digest"] == frozen["slices"]["test_real_internal"]["digest"]
    assert now["test_real_internal"]["n_positive"] == 2


def test_relabelling_after_the_freeze_is_caught(sandbox):
    """The exact malpractice the guideline forbids: relabel after seeing a score."""
    path = sandbox / "test_internal.parquet"
    write(_slice_frame([1, 0, 1, 0]), path)
    frozen = _freeze_now()

    write(_slice_frame([1, 1, 1, 0]), path)  # someone "fixed" a label
    now = freeze_lib.current_digests()

    assert now["test_real_internal"]["digest"] != frozen["slices"]["test_real_internal"]["digest"], (
        "a gold label changed after the freeze and the digest did not move"
    )


def test_quietly_dropping_hard_paragraphs_is_caught(sandbox):
    path = sandbox / "test_internal.parquet"
    write(_slice_frame([1, 0, 1, 0, 1, 0]), path)
    frozen = _freeze_now()

    write(_slice_frame([1, 0, 1, 0]), path)  # two awkward ones removed
    now = freeze_lib.current_digests()

    assert now["test_real_internal"]["n"] < frozen["slices"]["test_real_internal"]["n"]
    assert now["test_real_internal"]["digest"] != frozen["slices"]["test_real_internal"]["digest"]


def test_adding_an_extra_shard_of_test_paragraphs_is_caught(sandbox):
    write(_slice_frame([1, 0, 1, 0], prefix="a"), sandbox / "a.parquet")
    frozen = _freeze_now()

    write(_slice_frame([1, 1], prefix="b"), sandbox / "b.parquet")  # topped up later
    now = freeze_lib.current_digests()

    assert now["test_real_internal"]["digest"] != frozen["slices"]["test_real_internal"]["digest"]
    assert now["test_real_internal"]["n"] == 6


def test_text_cleanup_alone_does_not_break_the_freeze(sandbox):
    """Fixing OCR in the text must not look like test-set tampering."""
    path = sandbox / "test_internal.parquet"
    df = _slice_frame([1, 0, 1, 0])
    write(df, path)
    frozen = _freeze_now()

    df2 = df.copy()
    df2["text"] = df2["text"].str.replace("paragraph", "Windows")  # a cleaning pass
    write(df2, path)

    assert freeze_lib.current_digests()["test_real_internal"]["digest"] == (
        frozen["slices"]["test_real_internal"]["digest"]
    )


# --- the guard must say what KIND of change it saw ------------------------------


def _entry(frame):
    return {
        "n": len(frame),
        "n_positive": int((frame["label"] == 1).sum()),
        "n_unlabelled": 0,
        "digest": freeze_lib.digest_slice(frame),
        "labels": freeze_lib.label_map(frame),
    }


def test_drift_report_names_relabelling_as_relabelling():
    before = _entry(_slice_frame([1, 0, 1, 0]))
    after = _entry(_slice_frame([1, 1, 1, 0]))
    msg = freeze_lib.classify_drift(before, after)
    assert "RELABELLED" in msg
    assert "x:p0001 0->1" in msg
    assert "RE-SEGMENTATION" not in msg


def test_drift_report_recognises_re_segmentation_rather_than_crying_tampering():
    """OCR cleanup then re-segmentation renumbers every para_id.

    It must still break the freeze — the labelled spans really did move — but
    it must not be reported as someone editing a gold label.
    """
    before = _entry(_slice_frame([1, 0, 1, 0, 1, 0], prefix="x"))
    after = _entry(_slice_frame([1, 0, 1, 0, 1, 0], prefix="x_resegmented"))
    msg = freeze_lib.classify_drift(before, after)
    assert "RE-SEGMENTATION" in msg
    assert "RELABELLED" not in msg
    assert before["digest"] != after["digest"], "re-segmentation must still break the freeze"


def test_drift_report_names_additions_and_removals():
    before = _entry(_slice_frame([1, 0, 1, 0]))
    assert "ADDED" in freeze_lib.classify_drift(before, _entry(_slice_frame([1, 0, 1, 0, 1])))
    assert "REMOVED" in freeze_lib.classify_drift(before, _entry(_slice_frame([1, 0, 1])))


def test_drift_report_survives_a_freeze_written_before_labels_were_recorded():
    before = {"n": 4, "n_positive": 2, "n_unlabelled": 0, "digest": "old"}
    msg = freeze_lib.classify_drift(before, _entry(_slice_frame([1, 0, 1, 0])))
    assert "re-freeze" in msg.lower()
