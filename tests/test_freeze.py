"""The test set must be frozen before any model is fit, and must not move after.

The project's whole claim is "the threshold was fixed on real validation
paragraphs, then each test slice was scored once per pre-declared
configuration". That claim is only as good as the evidence that the test set
did not quietly change while the models were being tuned.

So: once a test slice exists, its content is hashed into
`data/manifests/test_freeze.json`. Thereafter any change to which paragraphs
are in the slice, or to their gold labels, fails here — loudly, with the diff.

To (re-)freeze deliberately:

    ./.venv/bin/python scripts/freeze_test_set.py --write

Re-freezing is a decision someone makes and records, not something a pipeline
does by accident. The report should state the freeze date and hash.
"""

from __future__ import annotations

import json

import pytest
from freeze_lib import FREEZE_PATH, classify_drift, current_digests, load_freeze

from safedoc import config


def _require_test_slices():
    digests = current_digests()
    if not digests:
        pytest.skip("no test slice on disk yet — freeze check arms itself when one lands")
    return digests


def test_a_test_slice_that_exists_has_been_frozen():
    digests = _require_test_slices()
    pending = sum(d["n_unlabelled"] for d in digests.values())
    if pending:
        total = sum(d["n"] for d in digests.values())
        pytest.skip(
            f"labelling in progress: {total - pending}/{total} labelled; "
            "a slice cannot be frozen until it is complete"
        )
    frozen = load_freeze()
    if frozen is None:
        raise AssertionError(
            "test slices exist but "
            f"{FREEZE_PATH.relative_to(config.ROOT)} does not.\n"
            "Freeze them before fitting anything:\n"
            "    ./.venv/bin/python scripts/freeze_test_set.py --write\n"
            f"Slices found: {', '.join(sorted(digests))}"
        )


def test_frozen_slices_have_not_changed():
    digests = _require_test_slices()
    frozen = load_freeze()
    if frozen is None:
        pytest.skip("nothing frozen yet; the previous test reports that")

    # why: dates are read PER SLICE, falling back to the manifest's own date
    # for entries written before per-slice stamping existed. The manifest can
    # now hold more than one freeze event -- `test_real_internal` frozen
    # before it was scored, `test_real_public` added later -- and a single
    # top-level date would misreport both. What is NOT relaxed is the
    # guarantee: a test slice present on disk must still appear in the
    # manifest with a matching digest, so a new slice cannot be scored without
    # first being frozen and dated.
    drifted = []
    for name, now in sorted(digests.items()):
        before = frozen["slices"].get(name)
        if before is None:
            drifted.append(
                f"  {name}: on disk but NOT in the freeze. Freeze it before "
                f"scoring it, or the flag rate could have been chosen by "
                f"trying corpora until one flattered the model "
                f"(manifest first frozen {frozen['frozen_at']})"
            )
            continue
        when = before.get("frozen_at", frozen["frozen_at"])
        if before["digest"] != now["digest"]:
            drifted.append(
                f"  {name}: changed since {when}\n"
                f"      {classify_drift(before, now)}"
            )
    for name in sorted(set(frozen["slices"]) - set(digests)):
        drifted.append(f"  {name}: was frozen but is now missing from disk")

    assert not drifted, (
        "the test set moved after it was frozen. Every number measured against "
        "it is now unsupported until this is explained:\n" + "\n".join(drifted)
    )


def test_freeze_file_is_well_formed_and_records_its_provenance():
    frozen = load_freeze()
    if frozen is None:
        pytest.skip("nothing frozen yet")
    for key in ("frozen_at", "git_commit", "slices"):
        assert key in frozen, f"freeze file lacks {key!r}; it must be auditable"
    assert frozen["slices"], "freeze file records no slices"
    for name, entry in frozen["slices"].items():
        assert name in config.SLICES, f"freeze records unknown slice {name!r}"
        assert entry["n"] > 0, f"{name} frozen with zero paragraphs"


def test_freeze_file_is_tracked_by_git():
    """An untracked freeze file proves nothing to a grader."""
    import subprocess

    if load_freeze() is None:
        pytest.skip("nothing frozen yet")
    out = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(FREEZE_PATH)],
        cwd=config.ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, (
        f"{FREEZE_PATH.name} is not tracked by git. Commit it — the freeze is "
        "only evidence if it is in the history with a timestamp."
    )


def test_json_is_readable_by_a_human():
    if not FREEZE_PATH.exists():
        pytest.skip("nothing frozen yet")
    text = FREEZE_PATH.read_text()
    json.loads(text)
    assert "\n" in text, "freeze file should be pretty-printed so diffs are reviewable"
