#!/usr/bin/env python
"""Relabel the synthetic corpus blind, with a judge from the other model family.

    .venv/bin/python scripts/21_judge_synthetic.py

Every paragraph is re-labelled from its text alone - no fact sheet, no release
status, no generator label, no category, no document context - by the model
family that did *not* write it, as cold as each provider allows. The judge label
lands in its own columns; the generator label is never touched.

Outputs:
  data/processed/synthetic_judge_labels.parquet  judge label per para_id
  data/processed/synthetic_{train,test}.parquet  `meta` enriched with judge fields
  data/interim/synthetic_disagreements.jsonl     every disagreement, for review
  results/tables/synthetic_judge_agreement.{json,md}

Disagreements are flagged, never dropped: expect 5-20% doubtful labels on a
judgement-heavy binary task, and that rate is itself a reported result.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safedoc import schema as sdschema  # noqa: E402
from safedoc.config import INTERIM, PROCESSED, SEED, TABLES  # noqa: E402
from safedoc.data.synthetic.generate import (  # noqa: E402
    CROSS_FAMILY,
    GenerationLogger,
    UsageTracker,
    preflight,
)
from safedoc.data.synthetic.judge import (  # noqa: E402
    JUDGE_BATCH_SIZE,
    JUDGE_TEMPERATURE,
    JudgeClient,
    JudgeVerdict,
    agreement_report,
    disagreement_records,
    plan_batches,
    run_batch,
)

DEFAULT_INPUTS = (PROCESSED / "synthetic_train.parquet", PROCESSED / "synthetic_test.parquet")
SIDECAR = PROCESSED / "synthetic_judge_labels.parquet"
DISAGREEMENTS = INTERIM / "synthetic_disagreements.jsonl"

#: Fields lifted out of the `meta` JSON blob so the agreement tables can group on
#: them. They are read-only here; `meta` itself stays the source of truth.
META_COLUMNS = ("generator_family", "generator_model", "unit", "pair_id", "pair_role", "reason")


def load_inputs(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            print(f"  ! skipping missing input {path}", file=sys.stderr)
            continue
        df = sdschema.read(path)
        df["_source_path"] = str(path)
        frames.append(df)
    if not frames:
        raise SystemExit("no inputs found - run scripts/20_generate_synthetic.py first")
    return pd.concat(frames, ignore_index=True)


def explode_meta(df: pd.DataFrame) -> pd.DataFrame:
    meta = df["meta"].map(json.loads)
    out = df.copy()
    for col in META_COLUMNS:
        out[col] = [m.get(col) for m in meta]
    return out


def run_judging(
    df: pd.DataFrame, *, workers: int, batch_size: int, logger: GenerationLogger, usage: UsageTracker
) -> list[JudgeVerdict]:
    batches = plan_batches(df, seed=SEED, batch_size=batch_size)
    clients = {f: JudgeClient(f) for f in sorted({b.judge_family for b in batches})}
    for family, client in clients.items():
        print(f"  judge family {family} = {client.spec.model}; {client.temperature_note}")
    print(f"  {len(batches)} batches of up to {batch_size} paragraphs", flush=True)

    verdicts: list[JudgeVerdict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_batch, b, clients[b.judge_family], logger=logger, usage=usage)
            for b in batches
        ]
        done = 0
        for future in as_completed(futures):
            verdicts.extend(future.result())
            done += 1
            if done % 10 == 0 or done == len(batches):
                print(
                    f"  {done}/{len(batches)} batches  {len(verdicts)} verdicts  "
                    f"${usage.summary()['total_cost_usd']:.3f} spent",
                    flush=True,
                )
    return verdicts


def update_meta(paths: list[Path], verdicts_df: pd.DataFrame) -> None:
    """Write the judge fields into each shard's `meta`, leaving the labels alone.

    The canonical schema has no judge column, and inventing one would break the
    contract every other loader depends on. `meta` is the schema's documented
    home for source-specific extras, so the judge verdict goes there - and the
    sidecar parquet carries the same values in flat columns for easy joins.
    """
    lookup = verdicts_df.set_index("para_id").to_dict("index")
    for path in paths:
        if not path.exists():
            continue
        df = sdschema.read(path)
        new_meta = []
        # why: `label` joins the zip so `judge_agrees` can compare the judge
        # against the GENERATOR's label. Without it the only label in scope was
        # the judge's own, which is how the comparison became vacuous.
        for para_id, blob, row_label in zip(
                df["para_id"], df["meta"], df["label"], strict=True):
            m = json.loads(blob)
            v = lookup.get(para_id)
            if v is not None:
                m["judge_label"] = int(v["judge_label"])
                m["judge_category"] = v["judge_category"]
                m["judge_uncertain"] = bool(v["judge_uncertain"])
                m["judge_family"] = v["judge_family"]
                m["judge_model"] = v["judge_model"]
                # why: COMPARE AGAINST THE GENERATOR'S LABEL, not against the
                # judge's own. This read `m.get("_gen_label", v["judge_label"])`
                # and `_gen_label` is never written anywhere in the repo, so the
                # default always applied and the expression reduced to
                # `judge_label == judge_label`. Every row in the shipped corpus
                # was stamped `judge_agrees: true`, including all 186 genuine
                # generator-judge disagreements. The aggregate report was
                # unaffected (judge.py computes its confusion matrix from the
                # gen/jud arrays directly), so this corrupted the per-row corpus
                # column only. Found by an external audit, 2026-12-09; see
                # DECISIONS.md R-36.
                gen_label = m.get("_gen_label", row_label)
                m["judge_agrees"] = (
                    bool(int(v["judge_label"]) == int(gen_label))
                    if gen_label is not None else None)
                m.pop("_gen_label", None)
            new_meta.append(json.dumps(m, sort_keys=True))
        df["meta"] = new_meta
        sdschema.write(df, path)
        print(f"  updated meta in {path}")


def report_markdown(report: dict[str, Any], usage: dict[str, Any], n_missing: int) -> str:
    o = report["overall"]
    c = report["confusion"]
    lines = [
        "# Generator-judge agreement on the synthetic corpus",
        "",
        "Every paragraph was relabelled **blind** (text only: no fact sheet, no release",
        "status, no generator label, no category, no document context) by the model family",
        "that did **not** write it. Judge temperature: "
        f"{JUDGE_TEMPERATURE} where the provider accepts the parameter; the Anthropic",
        "Messages API version in use removed `temperature`, so family A judges at default",
        "sampling with reasoning effort `low`. That asymmetry is a limitation, not a choice.",
        "",
        f"- paragraphs judged: {o['n']}  (unjudged, provider or parse failures: {n_missing})",
        f"- **disagreement rate: {o['disagreement_rate']:.1%}**  (raw agreement {o['raw_agreement']:.1%})",
        f"- Cohen's kappa: {o['cohen_kappa']}",
        f"- positive-specific agreement: {o['positive_specific_agreement']}",
        f"- generator positive rate {o['generator_positive_rate']:.3f} vs judge {o['judge_positive_rate']:.3f}",
        f"- judge marked uncertain: {o['judge_uncertain_rate']:.1%}",
        f"- judging cost: ${usage['total_cost_usd']:.4f}",
        "",
        "## Confusion (generator x judge)",
        "",
        "| | judge 0 | judge 1 |",
        "|---|---|---|",
        f"| generator 0 | {c['gen0_judge0']} | {c['gen0_judge1']} |",
        f"| generator 1 | {c['gen1_judge0']} | {c['gen1_judge1']} |",
        "",
        "## Per category (generator positives only)",
        "",
        "| category | n | disagreement | kappa | judge matched category |",
        "|---|---|---|---|---|",
    ]
    for cat, blk in sorted(report["by_category"].items()):
        lines.append(
            f"| {cat} | {blk['n']} | {blk['disagreement_rate']:.1%} | {blk['cohen_kappa']} | "
            f"{blk['judge_agreed_on_category']} |"
        )
    lines += [
        "",
        "## Per generator family",
        "",
        "| generator | judged by | n | disagreement | kappa |",
        "|---|---|---|---|---|",
    ]
    for fam, blk in sorted(report["by_generator_family"].items()):
        lines.append(
            f"| {fam} | {blk['judged_by']} | {blk['n']} | {blk['disagreement_rate']:.1%} | {blk['cohen_kappa']} |"
        )
    lines += ["", "## Per slice", "", "| slice | n | disagreement | kappa |", "|---|---|---|---|"]
    for sl, blk in sorted(report["by_slice"].items()):
        lines.append(f"| {sl} | {blk['n']} | {blk['disagreement_rate']:.1%} | {blk['cohen_kappa']} |")
    lines += ["", "## Per unit kind", "", "| unit | n | disagreement | kappa |", "|---|---|---|---|"]
    for unit, blk in sorted(report["by_unit"].items()):
        lines.append(f"| {unit} | {blk['n']} | {blk['disagreement_rate']:.1%} | {blk['cohen_kappa']} |")
    lines += [
        "",
        f"Every disagreement is written to `{DISAGREEMENTS.relative_to(ROOT)}` with an empty",
        "`adjudicated_label` field for a human reviewer. None are dropped: deleting the hard",
        "examples would raise the corpus's apparent label quality by removing exactly the",
        "paragraphs that test the construct.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="*", type=Path, default=list(DEFAULT_INPUTS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=JUDGE_BATCH_SIZE)
    ap.add_argument("--limit", type=int, default=None, help="judge only the first N paragraphs (smoke test)")
    ap.add_argument("--tag", default="", help="suffix for the output table names")
    ap.add_argument(
        "--no-update-parquet",
        action="store_true",
        help="skip writing judge fields back into the corpus `meta` blobs",
    )
    args = ap.parse_args()

    print("preflight:", preflight(), flush=True)
    print("cross-family routing:", CROSS_FAMILY)

    df = explode_meta(load_inputs(list(args.inputs)))
    if args.limit:
        df = df.head(args.limit).copy()
    print(f"loaded {len(df)} paragraphs from {df['_source_path'].nunique()} shard(s)")

    logger = GenerationLogger()
    usage = UsageTracker()
    verdicts = run_judging(
        df, workers=args.workers, batch_size=args.batch_size, logger=logger, usage=usage
    )

    verdicts_df = pd.DataFrame([v.__dict__ for v in verdicts]).drop_duplicates("para_id")
    merged = df.merge(verdicts_df, on="para_id", how="inner")
    n_missing = len(df) - len(merged)
    print(f"judged {len(merged)}/{len(df)} paragraphs ({n_missing} unjudged)")

    SIDECAR.parent.mkdir(parents=True, exist_ok=True)
    verdicts_df.to_parquet(SIDECAR, index=False)
    print(f"wrote judge labels -> {SIDECAR}")

    report = agreement_report(merged)
    tag = f"_{args.tag}" if args.tag else ""
    (TABLES / f"synthetic_judge_agreement{tag}.json").write_text(
        json.dumps({"agreement": report, "usage": usage.summary(), "n_unjudged": n_missing}, indent=2) + "\n",
        encoding="utf-8",
    )
    (TABLES / f"synthetic_judge_agreement{tag}.md").write_text(
        report_markdown(report, usage.summary(), n_missing), encoding="utf-8"
    )

    records = disagreement_records(merged)
    DISAGREEMENTS.parent.mkdir(parents=True, exist_ok=True)
    with DISAGREEMENTS.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    print(f"wrote {len(records)} disagreements -> {DISAGREEMENTS}")

    if not args.no_update_parquet:
        update_meta([p for p in args.inputs], verdicts_df)

    print(json.dumps({"agreement": report["overall"], "confusion": report["confusion"]}, indent=2))
    print(json.dumps(usage.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
