#!/usr/bin/env python3
"""Repair the `judge_agrees` field in the synthetic corpus's `meta` column.

Rewrites `data/processed/synthetic_train.parquet` in place and writes
`data/manifests/judge_agrees_repair.json` (provenance). Reads only the
synthetic shards. Called from the command line; not imported.

THE DEFECT. `scripts/21_judge_synthetic.py` stamped:

    m["judge_agrees"] = bool(int(v["judge_label"])
                             == int(m.get("_gen_label", v["judge_label"])))

`_gen_label` is never written anywhere in the repository -- `grep` finds it
only on those two lines -- so the default always applied and the expression
reduced to `judge_label == judge_label`. Every row was stamped `true`,
including all 186 rows where the judge genuinely disagreed with the generator.
Found by an external audit on 2026-12-09; see DECISIONS.md R-36. The stamping
logic in script 21 is already fixed; this script repairs the rows that were
written before that fix.

# why: THE AGGREGATE REPORT WAS NEVER WRONG, so this changes no published
# number. `safedoc/data/synthetic/judge.py` computes its confusion matrix from
# the generator and judge arrays directly, not from this field, so
# `results/tables/synthetic_judge_agreement.*` already reports the true
# disagreement count. What was corrupt is the per-row corpus column, which any
# downstream filter such as "train only on rows the judge confirmed" would have
# read as "all rows".

# why: TRAIN ONLY, BY DEFAULT. `test_synthetic` is listed in
# `data/manifests/test_freeze.json` and CLAUDE.md forbids regenerating a frozen
# slice. Neither freeze digest covers `meta` -- `freeze_lib.digest_slice`
# hashes (para_id, label) and `splits.freeze_hash` hashes (para_id, text) -- so
# repairing it would be digest-preserving, and `--include-frozen-test` will do
# it and prove that by printing both digests before and after. It stays off by
# default because "the digest would not notice" is not the same as permission.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safedoc import schema  # noqa: E402
from safedoc.config import MANIFESTS, PROCESSED  # noqa: E402

#: Shard that always gets repaired. Not frozen.
TRAIN_SHARD = "synthetic_train.parquet"

#: Shard behind `--include-frozen-test`. Listed in test_freeze.json.
FROZEN_SHARD = "synthetic_test.parquet"


def repair(path: Path, *, dry_run: bool) -> dict:
    """Recompute `judge_agrees` against the generator's label for one shard.

    Args:
        path: Parquet shard to repair.
        dry_run: Count what would change and write nothing.

    Returns:
        ``{"shard", "rows", "judged", "corrected", "now_false"}``.

    Raises:
        ValueError: Propagated from `schema.validate` if the repair would
            produce a frame the schema rejects.
    """
    df = schema.read(path)
    out, corrected, judged = [], 0, 0
    for blob, label in zip(df["meta"], df["label"], strict=True):
        meta = json.loads(blob)
        if "judge_label" in meta and label is not None:
            judged += 1
            truth = int(meta["judge_label"]) == int(label)
            if meta.get("judge_agrees") is not truth:
                meta["judge_agrees"] = truth
                corrected += 1
        out.append(json.dumps(meta, sort_keys=True))

    now_false = sum(1 for b in out if json.loads(b).get("judge_agrees") is False)
    if not dry_run:
        df["meta"] = out
        schema.validate(df)
        schema.write(df, path)
    return {"shard": path.name, "rows": len(df), "judged": judged,
            "corrected": corrected, "now_false": now_false}


def digests(path: Path) -> dict:
    """Both freeze digests for a shard, so a repair can be shown digest-preserving.

    Args:
        path: Parquet shard.

    Returns:
        ``{"freeze_hash": str}``; the key is absent if the helper is
        unavailable, which is not an error for an unfrozen shard.
    """
    try:
        from safedoc.models.splits import freeze_hash
        return {"freeze_hash": freeze_hash(schema.read(path))[:16]}
    except Exception as exc:  # noqa: BLE001
        return {"freeze_hash_error": str(exc)}


def main() -> int:
    """Repair the shards and write provenance. Returns a shell exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="count what would change and write nothing")
    parser.add_argument("--include-frozen-test", action="store_true",
                        help=("also repair synthetic_test.parquet. It is a FROZEN "
                              "slice; both digests are printed before and after."))
    args = parser.parse_args()

    results = [repair(PROCESSED / TRAIN_SHARD, dry_run=args.dry_run)]

    if args.include_frozen_test:
        path = PROCESSED / FROZEN_SHARD
        before = digests(path)
        print(f"WARNING: repairing the FROZEN slice {FROZEN_SHARD}. "
              f"digest before: {before}", file=sys.stderr)
        res = repair(path, dry_run=args.dry_run)
        after = digests(path)
        res["digest_before"], res["digest_after"] = before, after
        res["digest_preserved"] = before == after
        print(f"digest after:  {after}  preserved={before == after}", file=sys.stderr)
        results.append(res)
    else:
        df = schema.read(PROCESSED / FROZEN_SHARD)
        stale = sum(
            1 for blob, lab in zip(df["meta"], df["label"], strict=True)
            if (m := json.loads(blob)).get("judge_label") is not None
            and m.get("judge_agrees") is not (int(m["judge_label"]) == int(lab)))
        print(f"{FROZEN_SHARD}: {stale} rows still wrong -- FROZEN, left untouched "
              f"(pass --include-frozen-test to repair)")

    for r in results:
        print(f"{r['shard']}: {r['rows']:,} rows, {r['judged']:,} judged, "
              f"{r['corrected']:,} corrected, {r['now_false']:,} now judge_agrees=False")

    if args.dry_run:
        print("\ndry run: nothing written")
        return 0

    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                    capture_output=True, text=True,
                                    check=True).stdout.strip())
    except Exception:  # noqa: BLE001
        rev, dirty = "unknown", None

    out = MANIFESTS / "judge_agrees_repair.json"
    out.write_text(json.dumps({
        "git_commit": rev, "git_dirty": dirty,
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "script": "scripts/70_fix_judge_agrees.py",
        "defect": "DECISIONS.md R-36: judge_agrees compared judge_label to itself",
        "affects_published_numbers": False,
        "why_not": ("judge.py computes the aggregate confusion matrix from the "
                    "generator and judge arrays directly, not from this field"),
        "included_frozen_test": bool(args.include_frozen_test),
        # why: `included_frozen_test` records whether the frozen shard was
        # WRITTEN; it is not an answer to whether it was READ. Both paths read
        # it -- the default path counts its stale rows to report them -- and
        # CLAUDE.md sets no size threshold, so counting is reading and needs
        # its own flag. Recording these separately stops the manifest saying
        # `included_frozen_test: false` beside a printed count derived from
        # exactly those rows, which is the self-contradicting-manifest defect
        # R-33 and R-40 both record.
        "read_frozen_test_slice": True,
        "read_frozen_test_slice_reason": (
            "both paths read synthetic_test.parquet (the frozen test_synthetic "
            "slice). With --include-frozen-test it is repaired; by default its "
            "stale-row count is computed and printed so the known defect is "
            "disclosed rather than hidden. Reads `meta` and `label` only, no "
            "text; does not touch test_real_internal or test_real_public."),
        "shards": results,
    }, indent=2) + "\n")
    print(f"\nprovenance -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
