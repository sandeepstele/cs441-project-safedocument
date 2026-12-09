#!/usr/bin/env python
"""Generate the synthetic corpus: fact sheets -> documents -> schema-conformant parquet.

Run order (the run plan, and the order the stages must actually be executed in):

    1.  .venv/bin/python scripts/20_generate_synthetic.py --stage pilot
        20 documents. STOP and read data/interim/synthetic_pilot_review.txt in
        full: are the labels consistent with docs/labelling_guideline.md, do the
        fact citations match the text, is the prose plausible, is the
        0.0-confidential-share document genuinely innocuous? Fix the prompts
        before going on. Pilot output is written to data/interim/ and is NOT
        merged into the training set, because anything generated under a prompt
        we then changed is a different data-generating process.

    2.  .venv/bin/python scripts/20_generate_synthetic.py --stage bulk
        350 documents split equally between the two generator families, plus the
        minimal-pair batches. slice="train".

    3.  .venv/bin/python scripts/20_generate_synthetic.py --stage test
        40 documents from companies that appear nowhere in training, including a
        document type held out of training, from ONE generator family only.
        slice="test_synthetic".

Then: scripts/21_judge_synthetic.py.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safedoc import schema as sdschema  # noqa: E402
from safedoc.config import INTERIM, MANIFESTS, PROCESSED, SEED, TABLES  # noqa: E402
from safedoc.data.synthetic import factsheets as fs  # noqa: E402
from safedoc.data.synthetic.attributes import (  # noqa: E402
    PAIR_DOC_TYPES,
    TEST_ONLY_DOC_TYPES,
    DocAttributes,
    document_seed,
    sample_attributes,
)
from safedoc.data.synthetic.generate import (  # noqa: E402
    FAMILIES,
    Deduper,
    GenerationLogger,
    UnitResult,
    UsageTracker,
    generate_document,
    generate_pair_batch,
    make_client,
    preflight,
    to_paragraphs,
)

FACTSHEET_PATH = MANIFESTS / "synthetic_factsheets.json"

# --- Stage plans -------------------------------------------------------------
#
# The paragraph budget: 350 documents at a ~10-paragraph mean is ~3,500
# paragraphs, and 300 minimal pairs add 600 more, for ~4,100 in the training
# slice. That is the target. Published work finds returns on synthetic volume
# flatten after roughly a thousand examples, so going further would cost money
# for nothing; the budget is a ceiling, not a floor.


@dataclass(frozen=True)
class StagePlan:
    name: str
    slice_name: str
    pool: str  # which fact-sheet pool: "train" or "test"
    n_documents: int
    n_pair_batches: int
    pairs_per_batch: int
    families: tuple[str, ...]
    out_path: Path


PLANS: dict[str, StagePlan] = {
    "pilot": StagePlan(
        name="pilot",
        slice_name="train",
        pool="train",
        n_documents=20,
        n_pair_batches=2,
        pairs_per_batch=4,
        families=("A", "B"),
        out_path=INTERIM / "synthetic_pilot.parquet",
    ),
    "bulk": StagePlan(
        name="bulk",
        slice_name="train",
        pool="train",
        n_documents=350,
        n_pair_batches=60,
        pairs_per_batch=5,
        families=("A", "B"),
        out_path=PROCESSED / "synthetic_train.parquet",
    ),
    # One family only, so the synthetic test slice carries a generator-family
    # shift as well as unseen companies and an unseen document type. Family A is
    # held out of this slice entirely.
    "test": StagePlan(
        name="test",
        slice_name="test_synthetic",
        pool="test",
        n_documents=40,
        n_pair_batches=5,
        pairs_per_batch=5,
        families=("B",),
        out_path=PROCESSED / "synthetic_test.parquet",
    ),
}


# --- Work assignment ---------------------------------------------------------


@dataclass(frozen=True)
class Job:
    kind: str  # "document" | "pair_batch"
    index: int
    doc_id: str
    family: str
    company: fs.Company
    attrs: DocAttributes
    seed: int


def plan_jobs(plan: StagePlan, companies: list[fs.Company]) -> list[Job]:
    """Assign families, companies and attribute draws to every unit, reproducibly.

    Family and company are assigned from independently shuffled lists rather
    than from `index % n`: a modular assignment ties company identity to family
    parity, which would make "written by Gemini" and "is company 7" the same
    variable and quietly confound every family comparison downstream.
    """
    rng = random.Random(SEED ^ hash(plan.name) & 0xFFFFFFFF)

    def family_list(n: int) -> list[str]:
        base = list(plan.families)
        out = [base[i % len(base)] for i in range(n)]
        rng.shuffle(out)
        return out

    def company_list(n: int) -> list[fs.Company]:
        pool: list[fs.Company] = []
        while len(pool) < n:
            chunk = list(companies)
            rng.shuffle(chunk)
            pool.extend(chunk)
        return pool[:n]

    jobs: list[Job] = []

    fams, comps = family_list(plan.n_documents), company_list(plan.n_documents)
    for i in range(plan.n_documents):
        seed = document_seed(SEED, f"{plan.name}:doc", i)
        attrs = sample_attributes(seed, slice_name=plan.slice_name, industry=comps[i].industry)
        jobs.append(
            Job("document", i, f"SYN-{plan.name[:2].upper()}D-{i:04d}", fams[i], comps[i], attrs, seed)
        )

    fams, comps = family_list(plan.n_pair_batches), company_list(plan.n_pair_batches)
    for i in range(plan.n_pair_batches):
        seed = document_seed(SEED, f"{plan.name}:pair", i)
        # Pair batches borrow the grid for doc_type/tone/noise only; their
        # paragraph count comes from the number of pairs, and their doc types are
        # restricted to the ones that read as a run of independent paragraphs.
        attrs = sample_attributes(
            seed,
            slice_name=plan.slice_name,
            doc_type_pool=PAIR_DOC_TYPES,
            length_band="short",
            industry=comps[i].industry,
        )
        jobs.append(
            Job("pair_batch", i, f"SYN-{plan.name[:2].upper()}P-{i:04d}", fams[i], comps[i], attrs, seed)
        )
    return jobs


# --- Execution ---------------------------------------------------------------


def run_jobs(
    jobs: list[Job],
    plan: StagePlan,
    *,
    workers: int,
    logger: GenerationLogger,
    usage: UsageTracker,
) -> list[UnitResult]:
    clients = {f: make_client(f) for f in sorted({j.family for j in jobs})}
    results: list[UnitResult] = []

    def work(job: Job) -> UnitResult:
        rng = random.Random(job.seed)
        client = clients[job.family]
        common = dict(
            doc_id=job.doc_id,
            slice_name=plan.slice_name,
            stage=plan.name,
            seed=job.seed,
            rng=rng,
            logger=logger,
            usage=usage,
        )
        if job.kind == "document":
            return generate_document(client, job.company, job.attrs, **common)
        return generate_pair_batch(
            client, job.company, job.attrs, n_pairs=plan.pairs_per_batch, **common
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, job): job for job in jobs}
        done = 0
        for future in as_completed(futures):
            job = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # a unit must never kill the run
                print(f"  ! {job.doc_id} raised {type(exc).__name__}: {exc}", file=sys.stderr)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(
                    f"  {done}/{len(jobs)} units  "
                    f"${usage.summary()['total_cost_usd']:.3f} spent",
                    flush=True,
                )
    # Deterministic order regardless of thread completion order.
    return sorted(results, key=lambda r: r.doc_id)


def build_frame(results: list[UnitResult], companies: dict[str, fs.Company]) -> tuple[pd.DataFrame, Deduper]:
    deduper = Deduper()
    rows: list[sdschema.Paragraph] = []
    for result in results:
        rows.extend(to_paragraphs(result, companies[result.company_id], deduper))
    df = sdschema.to_frame(rows)
    sdschema.validate(df, require_labels=True)
    return df, deduper


# --- Reporting ---------------------------------------------------------------


def summarise(df: pd.DataFrame, results: list[UnitResult], deduper: Deduper, usage: UsageTracker) -> dict[str, Any]:
    """Build the numbers the write-up needs, from the data rather than by hand."""
    meta = df["meta"].map(json.loads)
    family = meta.map(lambda m: m["generator_family"])
    unit = meta.map(lambda m: m["unit"])
    issue_counts = Counter(i.code for r in results for i in r.issues)

    def xtab(series: pd.Series) -> dict[str, dict[str, int]]:
        tab = pd.crosstab(series, df["label"].astype("int8"))
        return {str(k): {str(c): int(v) for c, v in row.items()} for k, row in tab.iterrows()}

    banner = df["has_author_marker"].fillna(False).astype(bool)
    pairs = meta.map(lambda m: m.get("pair_id"))

    return {
        "documents": {
            "total_units": len(results),
            "ok_units": sum(1 for r in results if r.ok),
            "failed_units": sum(1 for r in results if not r.ok),
            "by_family": dict(Counter(r.family for r in results)),
            "by_unit_kind": dict(Counter(r.unit for r in results)),
            "mean_attempts": round(sum(r.attempts for r in results) / max(1, len(results)), 3),
            "retried_units": sum(1 for r in results if r.attempts > 1),
        },
        "paragraphs": {
            "total": int(len(df)),
            "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().items()},
            "positive_rate": round(float(df["label"].mean()), 4),
            "by_family_label": xtab(family),
            "by_unit_label": xtab(unit),
            "by_doc_type_label": xtab(df["doc_type"]),
            "category_counts": {
                str(k): int(v) for k, v in df["label_category"].value_counts().items()
            },
            "mean_words": round(float(df["n_words"].mean()), 1),
            "n_companies": int(df["company_id"].nunique()),
            "n_groups": int(df["group_id"].nunique()),
            "n_templates": int(meta.map(lambda m: m["template_id"]).nunique()),
        },
        "minimal_pairs": {
            "n_pairs": int(pairs.dropna().nunique()),
            "pair_paragraphs": int(pairs.notna().sum()),
            "share_of_positives": round(
                float(((pairs.notna()) & (df["label"] == 1)).sum() / max(1, int((df["label"] == 1).sum()))),
                4,
            ),
            "by_direction": dict(
                Counter(m.get("pair_direction") for m in meta if m.get("pair_direction"))
            ),
        },
        "banner_balance": {
            "label0_with_banner": int((banner & (df["label"] == 0)).sum()),
            "label0_without": int((~banner & (df["label"] == 0)).sum()),
            "label1_with_banner": int((banner & (df["label"] == 1)).sum()),
            "label1_without": int((~banner & (df["label"] == 1)).sum()),
            "banner_positive_rate": round(
                float(df.loc[banner, "label"].mean()) if banner.any() else float("nan"), 4
            ),
        },
        "quality_control": {
            "duplicate_paragraphs_dropped": deduper.dropped,
            "issues_by_code": dict(sorted(issue_counts.items())),
        },
        "usage": usage.summary(),
    }


def write_pilot_review(df: pd.DataFrame, path: Path) -> Path:
    """Dump the pilot in a form a human can actually read end to end.

    The pilot is a manual gate, not an automated one. It only works if the whole
    thing is laid out for reading: every paragraph with its label, its category,
    its cited fact_ids and the generator's own stated reason, grouped by
    document, with the document's drawn attributes on top.
    """
    lines: list[str] = ["SYNTHETIC PILOT REVIEW", "=" * 78, ""]
    meta = df["meta"].map(json.loads)
    for doc_id, chunk in df.groupby("doc_id", sort=True):
        m = json.loads(chunk.iloc[0]["meta"])
        attrs = m["attributes"]
        lines += [
            f"### {doc_id}   company={chunk.iloc[0]['company_id']}  "
            f"family={m['generator_family']}  unit={m['unit']}  attempts={m['attempts']}",
            f"    doc_type={attrs['doc_type']} dept={attrs['department']} seniority={attrs['seniority']} "
            f"tone={attrs['tone']} noise={attrs['formatting_noise']}",
            f"    confidential_share={attrs['confidential_share']} target_positives={attrs['n_positive_target']} "
            f"category={attrs['confidential_category']} banners(neg/pos)="
            f"{attrs['banners_on_negative']}/{attrs['banners_on_positive']}",
            "",
        ]
        for _, row in chunk.iterrows():
            rm = json.loads(row["meta"])
            tag = f"[{row['label']}]"
            cat = row["label_category"] if pd.notna(row["label_category"]) else "-"
            pair = f" pair={rm.get('pair_role')}/{rm.get('pair_direction')}" if rm.get("pair_id") else ""
            lines += [
                f"  {tag} cat={cat} facts={row['fact_ids']} marker={bool(row['has_author_marker'])}{pair}",
                f"      reason: {rm.get('reason', '')}",
                f"      {row['text']}",
                "",
            ]
        lines.append("-" * 78)
        lines.append("")
    _ = meta
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def summary_markdown(stage: str, summary: dict[str, Any]) -> str:
    p, d = summary["paragraphs"], summary["documents"]
    lines = [
        f"# Synthetic generation summary - stage `{stage}`",
        "",
        f"- units attempted: {d['total_units']} (ok {d['ok_units']}, failed {d['failed_units']})",
        f"- units needing a retry: {d['retried_units']} (mean attempts {d['mean_attempts']})",
        f"- paragraphs: {p['total']}  positive rate {p['positive_rate']:.3f}",
        f"- companies: {p['n_companies']}  groups: {p['n_groups']}  templates: {p['n_templates']}",
        f"- minimal pairs: {summary['minimal_pairs']['n_pairs']} "
        f"({summary['minimal_pairs']['share_of_positives']:.1%} of positives)",
        f"- duplicates dropped: {summary['quality_control']['duplicate_paragraphs_dropped']}",
        f"- cost: ${summary['usage']['total_cost_usd']:.4f}",
        "",
        "## Label counts by family",
        "",
        "| family | label 0 | label 1 |",
        "|---|---|---|",
    ]
    for fam, row in sorted(p["by_family_label"].items()):
        lines.append(f"| {fam} | {row.get('0', 0)} | {row.get('1', 0)} |")
    bb = summary["banner_balance"]
    lines += [
        "",
        "## Confidentiality-banner balance",
        "",
        "| | banner | no banner |",
        "|---|---|---|",
        f"| label 0 | {bb['label0_with_banner']} | {bb['label0_without']} |",
        f"| label 1 | {bb['label1_with_banner']} | {bb['label1_without']} |",
        "",
        f"P(label=1 | banner present) = {bb['banner_positive_rate']}. A value far from 1.0 is the "
        "point: the word 'confidential' must not be a free giveaway.",
        "",
        "## Category counts",
        "",
    ]
    for cat, n in sorted(p["category_counts"].items()):
        lines.append(f"- {cat}: {n}")
    qc = summary["quality_control"]["issues_by_code"]
    if qc:
        lines += ["", "## Validation issues (every one logged to results/logs/generation_log.jsonl)", ""]
        for code, n in qc.items():
            lines.append(f"- {code}: {n}")
    return "\n".join(lines) + "\n"


# --- Main --------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=[*PLANS, "all"], required=True)
    ap.add_argument("--workers", type=int, default=6, help="concurrent API calls per stage")
    ap.add_argument("--n-docs", type=int, default=None, help="override the stage's document count")
    ap.add_argument("--n-pair-batches", type=int, default=None, help="override the pair-batch count")
    ap.add_argument("--rebuild-factsheets", action="store_true", help="regenerate the fact-sheet manifest")
    args = ap.parse_args()

    print("preflight:", preflight(), flush=True)

    if args.rebuild_factsheets or not FACTSHEET_PATH.exists():
        pools = fs.build_factsheets()
        fs.write_manifest(pools, FACTSHEET_PATH)
        print(f"wrote fact sheets -> {FACTSHEET_PATH}")
    else:
        pools = fs.load_manifest(FACTSHEET_PATH)
        print(f"loaded fact sheets <- {FACTSHEET_PATH}")

    train_ids = {c.company_id for c in pools["train"]}
    test_ids = {c.company_id for c in pools["test"]}
    assert not (train_ids & test_ids), "train and test companies must be disjoint"
    print(
        f"companies: {len(train_ids)} train, {len(test_ids)} test (disjoint); "
        f"doc types held out of train: {TEST_ONLY_DOC_TYPES}"
    )

    logger = GenerationLogger()
    stages = [args.stage] if args.stage != "all" else ["bulk", "test"]

    for stage in stages:
        plan = PLANS[stage]
        if args.n_docs is not None:
            plan = StagePlan(**{**plan.__dict__, "n_documents": args.n_docs})
        if args.n_pair_batches is not None:
            plan = StagePlan(**{**plan.__dict__, "n_pair_batches": args.n_pair_batches})

        companies = pools[plan.pool]
        by_id = {c.company_id: c for c in companies}
        jobs = plan_jobs(plan, companies)
        print(
            f"\n=== stage {stage}: {plan.n_documents} documents + {plan.n_pair_batches} pair batches "
            f"x {plan.pairs_per_batch} pairs, families {plan.families}, slice={plan.slice_name} ===",
            flush=True,
        )
        print(
            "families by model: "
            + ", ".join(f"{f}={FAMILIES[f].model}" for f in plan.families),
            flush=True,
        )

        usage = UsageTracker()
        results = run_jobs(jobs, plan, workers=args.workers, logger=logger, usage=usage)
        df, deduper = build_frame(results, by_id)

        sdschema.write(df, plan.out_path)
        print(f"wrote {len(df)} paragraphs -> {plan.out_path}")

        summary = summarise(df, results, deduper, usage)
        (TABLES / f"synthetic_generation_{stage}.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (TABLES / f"synthetic_generation_{stage}.md").write_text(
            summary_markdown(stage, summary), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))

        if stage == "pilot":
            review = write_pilot_review(df, INTERIM / "synthetic_pilot_review.txt")
            print(f"\nPILOT GATE: read {review} in full before running --stage bulk.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
