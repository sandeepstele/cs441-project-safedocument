#!/usr/bin/env python
"""Freeze the test slices, or show how they differ from the freeze.

    ./.venv/bin/python scripts/freeze_test_set.py           # report only
    ./.venv/bin/python scripts/freeze_test_set.py --write   # (re-)freeze

Freezing records, for each `test_*` slice, how many paragraphs it holds, how
many are positive, and a digest of its (para_id, gold label) pairs. After that
`pytest tests/test_freeze.py` fails if any of it moves.

Re-freezing is deliberate and auditable: the file keeps the previous freeze in
a `history` list, with the date and the reason you give on the command line.
Commit the file. The report should quote the freeze date and digest.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import (  # noqa: E402
    FREEZE_PATH,
    classify_drift,
    current_digests,
    git_commit,
    load_freeze,
)


def _describe(digests: dict[str, dict]) -> str:
    if not digests:
        return "  (no test slices found on disk)"
    lines = []
    for name, d in sorted(digests.items()):
        prevalence = d["n_positive"] / d["n"] if d["n"] else 0.0
        lines.append(
            f"  {name:24s} {d['n']:6d} paragraphs  "
            f"{d['n_positive']:5d} positive ({prevalence:.1%})  "
            f"{d['n_unlabelled']:4d} unlabelled  {d['digest'][:12]}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="write or update the freeze file")
    ap.add_argument("--reason", default="", help="why you are re-freezing (recorded)")
    args = ap.parse_args()

    now = current_digests()
    frozen = load_freeze()

    print("Test slices on disk:")
    print(_describe(now))

    if frozen is None:
        print("\nNo freeze file yet.")
        if not args.write:
            print("Run again with --write to freeze these slices.")
            return 1 if now else 0
    else:
        print(f"\nFrozen at {frozen['frozen_at']} (commit {frozen['git_commit'][:8]}):")
        print(_describe(frozen["slices"]))
        # why: a slice ON DISK BUT NOT IN THE MANIFEST is NEW, not drifted,
        # and the two need different words. The old code put both in one
        # `drift` list and then crashed on `frozen["slices"][n]` for the new
        # one -- a KeyError that only appeared once a slice was added after
        # the first freeze, which had never happened until EDGAR arrived.
        # Calling a new arrival "drift" would also be wrong on the substance:
        # nothing moved, something was added beside it.
        drift = [
            n for n, d in now.items()
            if n in frozen["slices"] and frozen["slices"][n].get("digest") != d["digest"]
        ]
        new_slices = sorted(n for n in now if n not in frozen["slices"])
        missing = sorted(set(frozen["slices"]) - set(now))
        if new_slices:
            print("\nNEW, not yet frozen:")
            for n in new_slices:
                print(f"  {n}: {now[n]['n']} paragraphs, "
                      f"{now[n]['n_positive']} positive, "
                      f"digest {now[n]['digest'][:12]}")
            print("  Freeze before scoring: --write --reason \"...\". Existing")
            print("  slices keep their original dates.")
        if drift or missing:
            print("\nDRIFT:")
            for n in sorted(drift):
                print(f"  {n}:")
                print("      " + classify_drift(frozen["slices"][n], now[n]))
            for n in missing:
                print(f"  {n} was frozen but is gone from disk")
            if not args.write:
                print("\nThis is a problem unless you meant it. To re-freeze deliberately:")
                print('  ... scripts/freeze_test_set.py --write --reason "why"')
                return 1
        elif new_slices:
            if not args.write:
                return 1
        else:
            print("\nNo drift: every frozen slice matches disk.")
            if not args.write:
                return 0

    if not args.write:
        return 0

    if not now:
        print("\nRefusing to freeze: there are no test slices on disk.")
        return 1

    unlabelled = {n: d["n_unlabelled"] for n, d in now.items() if d["n_unlabelled"]}
    if unlabelled:
        print(f"\nRefusing to freeze: unlabelled paragraphs remain in {unlabelled}.")
        print("A frozen slice is scored once; finish labelling first.")
        return 1

    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    # why: ADDING a slice must not re-date the slices already frozen. The old
    # write path replaced the whole manifest with one `frozen_at`, so freezing
    # a newly arrived slice would have restamped `test_real_internal` and
    # `test_synthetic` with today's time and pushed their real freeze into
    # `history`. The headline would then appear to have been frozen AFTER it
    # was scored, which is the precise claim the freeze exists to make
    # impossible. A slice that was frozen at 10:44 must still say 10:44 after
    # a second slice is added at 16:00.
    #
    # why: per-slice `frozen_at` and `git_commit` rather than one pair at the
    # top. With dated slices the manifest can be read as what it is -- two
    # freeze events, not one -- and nobody can mistake a late arrival for
    # having been frozen alongside the headline. The top-level `frozen_at`
    # becomes the FIRST freeze and stops moving; `last_modified` records the
    # most recent addition.
    previous = dict(frozen.get("slices", {})) if frozen else {}
    merged, added, rewritten = {}, [], []
    for name, entry in now.items():
        was = previous.get(name)
        if was and was.get("digest") == entry.get("digest"):
            merged[name] = was                      # untouched, keeps its date
        elif was:
            merged[name] = {**entry, "frozen_at": stamp, "git_commit": git_commit(),
                            "replaces_digest": was.get("digest"),
                            "reason": args.reason or "(no reason given)"}
            rewritten.append(name)
        else:
            merged[name] = {**entry, "frozen_at": stamp, "git_commit": git_commit(),
                            "reason": args.reason or "added after the first freeze"}
            added.append(name)
    for name, was in previous.items():
        if name not in merged:
            merged[name] = was                      # kept; the test reports it missing

    history = list(frozen.get("history", [])) if frozen else []
    if rewritten:
        history.append({
            "at": stamp, "git_commit": git_commit(),
            "action": "re-froze slices whose digest changed",
            "slices": sorted(rewritten),
            "previous": {n: previous[n] for n in rewritten},
            "superseded_reason": args.reason or "(no reason given)",
        })
    if added:
        history.append({
            "at": stamp, "git_commit": git_commit(),
            "action": "added slices beside the existing freeze",
            "slices": sorted(added),
            "note": "existing slices keep their original frozen_at",
        })

    payload = {
        "frozen_at": (frozen.get("frozen_at") if frozen else stamp),
        "last_modified": stamp,
        "git_commit": (frozen.get("git_commit") if frozen else git_commit()),
        "reason": (frozen.get("reason") if frozen else (args.reason or "initial freeze")),
        "slices": merged,
        "history": history,
    }
    if added:
        print(f"\nAdded beside the existing freeze: {', '.join(sorted(added))}")
        print("Existing slices keep their original freeze dates.")
    if rewritten:
        print(f"\nRE-FROZE (digest changed): {', '.join(sorted(rewritten))}")
    FREEZE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote {FREEZE_PATH}")
    print("Commit it now — the freeze is only evidence if it is in the git history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
