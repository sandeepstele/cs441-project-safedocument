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
        drift = [
            n for n, d in now.items()
            if frozen["slices"].get(n, {}).get("digest") != d["digest"]
        ]
        missing = sorted(set(frozen["slices"]) - set(now))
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

    history = list(frozen.get("history", [])) if frozen else []
    if frozen:
        history.append(
            {
                "frozen_at": frozen["frozen_at"],
                "git_commit": frozen["git_commit"],
                "slices": frozen["slices"],
                "superseded_reason": args.reason or "(no reason given)",
            }
        )

    payload = {
        "frozen_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "reason": args.reason or "initial freeze",
        "slices": now,
        "history": history,
    }
    FREEZE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FREEZE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote {FREEZE_PATH}")
    print("Commit it now — the freeze is only evidence if it is in the git history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
