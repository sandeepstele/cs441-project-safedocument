"""Cohen's kappa between the human labellers: the ONLY reportable reliability figure.

Produces:
    results/tables/human_reliability.csv        full precision
    results/tables/human_reliability.md         rounded, for the report
    data/manifests/human_reliability.json       verdict + provenance

Reads:
    data/human_labels/RELIABILITY_LABELS_person_*.csv

    One file per labeller, exported by `tools/label.html`. Each holds
    `para_id`, `doc_id`, `label_person_N` and `category_person_N` and NO
    document text, which is why they are safe to commit while the sample they
    came from is not.

Called by: a human, from the command line, once every labeller has pushed
    their file. Nothing downstream imports it.

Decisions baked in:

*   `is_reliability=True` is passed to `agreement_report`, and this is the
    only script in the repository that passes it. Script 45 and script 58
    both pass False, because they compare two LLM annotators.
    docs/labelling_guideline.md v1.1 section 5 is explicit that an LLM-LLM
    kappa must never be reported as an inter-annotator coefficient, so the
    distinction is enforced at the one place the flag is set.

*   Every unordered pair of labellers is reported separately and they are NOT
    pooled into one number. Two labellers give one kappa; three give three.
    # why: pooling would average over pairs whose marginals differ, and the
    # marginal difference is the finding the project already has on the LLM
    # annotators (R-7: roughly 10% and 34% prevalence for the two of them).
    # A pooled figure would hide the same structure in the humans.

*   Fleiss' kappa is deliberately not computed for the three-labeller case.
    # why: every figure the report cites from the literature is a Cohen's
    # kappa over two coders (McDonald 2014 at 0.5525, Baron 2021 at 0.67,
    # Pilan 2022 at 0.30). A Fleiss number would not be comparable to any of
    # them, and comparability is the whole reason those citations are there.

*   A paragraph counts only where BOTH labellers in the pair answered it.
    Skips are dropped by `agreement_report`, so `n_paragraphs` is the overlap
    and can be smaller than the sample. The table prints it so a shrunken
    overlap is visible rather than silent.

CONSTRAINT NOTE. This script reads the human-human reliability labels, which
CLAUDE.md places off limits to casual reading, and its manifest records that
fact in `read_human_reliability_sample`. The labels are the input it exists to
consume; the restriction is on reading them ad hoc, not on the one script
whose output is the reliability claim.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import pandas as pd

# why: freeze_lib lives under tests/, not scripts/. Scripts 58 and 59 reach it
# the same way, so the path insert is copied rather than invented.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import git_commit  # noqa: E402

from safedoc.config import MANIFESTS  # noqa: E402
from safedoc.eval.report import save_table  # noqa: E402
from safedoc.labeling.agreement import agreement_report  # noqa: E402

#: Where `tools/label.html` exports are collected. Tracked by git, unlike
#: data/interim, because these files carry labels and IDs but no text.
LABEL_DIR = Path("data/human_labels")

#: Matches the exporter's filename and captures the labeller number.
FILE_PATTERN = re.compile(r"^RELIABILITY_LABELS_person_(\d+)\.csv$")

#: The guideline's floor. Below this the kappa is reported with a loud note
#: rather than withheld, because a wide interval is more informative than a
#: missing row.
# why: docs/labelling_guideline.md v1.1 section 5, "a random sample of at
# least 50 paragraphs". scripts/45_agreement.py draws 60 to absorb paragraphs
# that turn out unreadable without dropping under the floor.
MINIMUM_OVERLAP = 50

#: Fixed so the interval is reproducible. Matches the project default.
SEED = 441

#: Resamples for the document-level kappa interval.
# why: 10,000 is what agreement_report defaults to and what script 45 used, so
# the human interval is drawn the same way as every other interval reported.
N_BOOTSTRAP = 10_000


def discover(directory: Path) -> dict[str, Path]:
    """Find one label file per labeller.

    Args:
        directory: Folder holding the exported CSVs.

    Returns:
        Labeller number (as a string) mapped to its file path, in numeric
        order. Empty if the folder is missing or holds no matching file.
    """
    if not directory.is_dir():
        return {}
    found: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        match = FILE_PATTERN.match(path.name)
        if match:
            found[match.group(1)] = path
    return dict(sorted(found.items(), key=lambda kv: int(kv[0])))


def load_one(path: Path, person: str) -> pd.DataFrame:
    """Read one labeller's export and normalise its columns.

    Args:
        path: The CSV written by `tools/label.html`.
        person: The labeller number, used to name the expected columns.

    Returns:
        A frame indexed by nothing, with `para_id`, `doc_id`, `label_<person>`
        and `category_<person>`. Rows the labeller skipped keep a null label
        and are dropped later by the pairwise merge.

    Raises:
        SystemExit: if a required column is absent, naming what was found, so
            a hand-edited file fails loudly rather than producing a kappa over
            the wrong column.
    """
    df = pd.read_csv(path, dtype=str)
    label_col = f"label_person_{person}"
    needed = ["para_id", "doc_id", label_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{path}: missing column(s) {missing}. Found {list(df.columns)}. "
            "Export it again from tools/label.html rather than editing by hand."
        )

    out = pd.DataFrame({
        "para_id": df["para_id"].astype(str),
        "doc_id": df["doc_id"].astype(str),
        # why: to_numeric with errors="coerce" turns a blank skip, and any
        # stray text, into NaN. The pair merge then drops it. A silent
        # astype(int) would raise on the blanks that the tool writes by design.
        f"label_{person}": pd.to_numeric(df[label_col], errors="coerce"),
    })
    category_col = f"category_person_{person}"
    if category_col in df.columns:
        out[f"category_{person}"] = df[category_col].fillna("")
    return out


def marginal_structure(merged: pd.DataFrame, left: str, right: str) -> dict:
    """Separate a kappa shortfall into marginal difference and item-level noise.

    Args:
        merged: Frame carrying both labellers' label columns.
        left: First labeller's number.
        right: Second labeller's number.

    Returns:
        `kappa_max_given_marginals`, `fraction_of_attainable_kappa`,
        `one_directional_share` and `stricter_nested_in_looser`. Every value
        is NaN when the pair has no usable overlap.

    # why: the formula is copied from scripts/58_annotator_structure.py rather
    # than re-derived, so the human figures and the machine figures are
    # computed identically and can be set side by side. 58 covers the two LLM
    # annotators; this covers the humans. If they diverge, the divergence is in
    # the data and not in two different definitions of kappa_max.
    #
    # why: this matters more than it looks. The report argues the machine
    # disagreement is a CRITERION SHIFT (same ranking, different cut) rather
    # than label noise, and that argument rests entirely on kappa reaching a
    # high fraction of kappa_max. Reporting a human kappa without the same
    # decomposition would invite the reader to assume the same explanation
    # holds for humans, which is a claim the number itself has to support.
    """
    pair = merged[[f"label_{left}", f"label_{right}"]].dropna()
    n = len(pair)
    if n == 0:
        return dict.fromkeys(
            ("kappa_max_given_marginals", "fraction_of_attainable_kappa",
             "one_directional_share", "stricter_nested_in_looser"), float("nan"))

    a = pair[f"label_{left}"].astype(int).to_numpy()
    b = pair[f"label_{right}"].astype(int).to_numpy()
    both_pos = int(((a == 1) & (b == 1)).sum())
    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    both_neg = int(((a == 0) & (b == 0)).sum())

    a_pos, b_pos = both_pos + a_only, both_pos + b_only
    po = (both_pos + both_neg) / n
    pe = (a_pos / n) * (b_pos / n) + ((n - a_pos) / n) * ((n - b_pos) / n)
    if pe >= 1.0:
        return dict.fromkeys(
            ("kappa_max_given_marginals", "fraction_of_attainable_kappa",
             "one_directional_share", "stricter_nested_in_looser"), float("nan"))

    kappa = (po - pe) / (1 - pe)
    max_agree = (min(a_pos, b_pos) + min(n - a_pos, n - b_pos)) / n
    kappa_max = (max_agree - pe) / (1 - pe)

    discordant = a_only + b_only
    stricter_only = min(a_only, b_only)
    stricter_total = min(a_pos, b_pos)

    # why: McNemar's EXACT test, not the chi-square script 58 uses for the
    # machines. 58 justifies the asymptotic form by having 268 discordant
    # pairs; these pairs have 18 to 25, which is squarely in the regime the
    # exact test exists for. It answers the question the decomposition is
    # really asking -- do the two labellers differ in base rate at all -- with
    # a p-value instead of an eyeballed ratio.
    from statsmodels.stats.contingency_tables import mcnemar
    mcnemar_p = (float(mcnemar([[both_pos, a_only], [b_only, both_neg]],
                               exact=True).pvalue)
                 if discordant else float("nan"))

    return {
        "kappa_max_given_marginals": kappa_max,
        # why: PABAK = 2*po - 1, prevalence-adjusted bias-adjusted kappa. Added
        # so the human row carries the same columns script 58 reports for the
        # machines; without it the two cannot actually be set side by side,
        # which the module docstring promises they can.
        "pabak": 2 * po - 1,
        "mcnemar_exact_p_marginal_homogeneity": mcnemar_p,
        # why: |a_only - b_only| / discordant, NOT max(...)/discordant. The max
        # form cannot go below 0.5 by construction, so reporting 0.52 beside
        # the machines' 0.963 reads as "a modest majority runs one way" when it
        # actually means "there is no directional structure at all". This form
        # has a floor of 0 and says what it looks like it says: 0 is perfectly
        # symmetric disagreement, 1 is entirely one-directional. Caught in
        # review 2026-12-11 after the misleading form had reached the report.
        "directional_asymmetry": (
            abs(a_only - b_only) / discordant if discordant else float("nan")),
        # why: the ratio, not the difference. A kappa of 0.07 against a
        # kappa_max of 0.98 is a different finding from 0.07 against 0.09:
        # the first is item-level noise, the second is a marginal difference
        # that leaves almost no room for agreement in the first place.
        "fraction_of_attainable_kappa": (
            kappa / kappa_max if kappa_max > 0 else float("nan")),
        "one_directional_share": (
            max(a_only, b_only) / discordant if discordant else float("nan")),
        "stricter_nested_in_looser": (
            1 - stricter_only / stricter_total if stricter_total else float("nan")),
    }


def pair_row(merged: pd.DataFrame, left: str, right: str) -> dict:
    """Score one pair of labellers.

    Args:
        merged: Frame carrying `doc_id` and both labellers' label columns.
        left: First labeller's number.
        right: Second labeller's number.

    Returns:
        The dict `agreement_report` returns, plus the marginal decomposition
        and `below_minimum`, so a thin overlap is visible in the table itself.
    """
    row = agreement_report(
        merged,
        col_a=f"label_{left}",
        col_b=f"label_{right}",
        doc_col="doc_id",
        label_a=f"person {left}",
        label_b=f"person {right}",
        # why: THE flag. True here and nowhere else in the repository.
        is_reliability=True,
        n_bootstrap=N_BOOTSTRAP,
        seed=SEED,
    )
    if "n_paragraphs" not in row:
        # agreement_report returns {"n": 0, "note": ...} on an empty overlap,
        # with a different key, so a caller reading n_paragraphs would KeyError.
        raise SystemExit(
            f"person {left} and person {right} have no paragraph both answered. "
            "Check that both exports came from the same sample file."
        )
    row.update(marginal_structure(merged, left, right))
    row["below_minimum"] = bool(row["n_paragraphs"] < MINIMUM_OVERLAP)
    return row


def main() -> int:
    """Compute and write the human reliability table.

    Returns:
        0 on success; 1 when fewer than two labellers have filed, which is not
        an error so much as "not yet".
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=LABEL_DIR,
                        help="folder holding the exported label files")
    parser.add_argument("--exclude", action="append", default=[], metavar="PERSON",
                        help="labeller to leave out; repeatable. Requires --why. "
                             "Writes to a separate table, never the primary one.")
    parser.add_argument("--why", default="",
                        help="the protocol reason for --exclude, recorded in the "
                             "manifest and printed in the table caption")
    args = parser.parse_args()

    # why: an exclusion is the single most suspect operation this script can
    # perform -- leaving out the labeller whose numbers you dislike, after
    # seeing them, is how a reliability figure stops meaning anything. Three
    # guards make it survivable rather than forbidden: it cannot run without a
    # stated reason, the reason is stored in the manifest beside the figure,
    # and the output goes to its own table name so it can never be mistaken
    # for the primary result. R-44 in docs/DECISIONS.md is this project's own
    # worked example of what happens without such guards.
    if args.exclude and not args.why:
        print("--exclude requires --why: the protocol reason for leaving a "
              "labeller out, in a few words.")
        print()
        print("It is recorded in the manifest and printed in the table caption,")
        print("because an unexplained exclusion is indistinguishable from")
        print("dropping the labeller whose result you did not like.")
        return 2

    files = discover(args.dir)
    if len(files) < 2:
        print(f"found {len(files)} labeller file(s) in {args.dir}; need at least 2.")
        print("Each labeller exports from tools/label.html and commits their own file.")
        return 1

    print(f"labellers found: {', '.join('person ' + p for p in files)}")

    all_found = list(files)
    excluded = [p for p in args.exclude if p in files]
    unknown = [p for p in args.exclude if p not in files]
    if unknown:
        print(f"--exclude named {unknown}, which did not file. Nothing to exclude.")
        return 2
    if excluded:
        files = {p: path for p, path in files.items() if p not in excluded}
        if len(files) < 2:
            print(f"excluding {excluded} leaves {len(files)} labeller(s); need 2.")
            return 2
        print(f"EXCLUDED: {', '.join('person ' + p for p in excluded)}")
        print(f"  reason: {args.why}")

    frames = [load_one(path, person) for person, path in files.items()]
    merged = frames[0]
    for frame in frames[1:]:
        # why: an outer merge, not inner. Dropping a para_id here would hide a
        # labeller who worked from a stale sample file; the pairwise scoring
        # drops non-overlapping rows anyway, and n_paragraphs then shows it.
        merged = merged.merge(frame.drop(columns=["doc_id"]), on="para_id", how="outer")
    merged["doc_id"] = merged["doc_id"].fillna("unknown")

    rows = [pair_row(merged, left, right) for left, right in combinations(files, 2)]
    table = pd.DataFrame(rows)

    base_caption = (
        "Cohen's kappa between human labellers on the blind reliability "
        "sample, with a document-level bootstrap interval. Each pair is "
        "reported separately and they are not pooled. This is the only "
        "inter-annotator reliability figure in the project; the "
        "machine-machine agreement in annotator_structure is a "
        "consistency check and is not comparable to it."
    )
    if excluded:
        name = "human_reliability_excluding_" + "_".join(sorted(excluded))
        caption = (
            "SENSITIVITY ANALYSIS, NOT THE PRIMARY RESULT. Excludes "
            + ", ".join("person " + p for p in sorted(excluded))
            + f". Stated reason: {args.why}. The primary figure, over all "
            f"{len(all_found)} labellers who filed, is in human_reliability. "
            "Quote this table only beside that one, and only with the reason "
            "above attached. " + base_caption
        )
    else:
        name, caption = "human_reliability", base_caption
    save_table(table, name, caption=caption)

    thin = [r["comparison"] for r in rows if r["below_minimum"]]
    manifest = {
        "script": "scripts/49_human_reliability.py",
        "run_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "table": name,
        "is_primary_result": not excluded,
        "labellers_who_filed": all_found,
        "excluded_labellers": sorted(excluded),
        "exclusion_reason": args.why,
        "inputs": {person: str(path) for person, path in files.items()},
        "n_labellers": len(files),
        "n_pairs": len(rows),
        "is_reliability_coefficient": True,
        "minimum_overlap": MINIMUM_OVERLAP,
        "pairs_below_minimum": thin,
        "seed": SEED,
        "n_bootstrap": N_BOOTSTRAP,
        # why: CLAUDE.md requires any script touching the reliability labels
        # to record the fact in its manifest, with no size threshold. This is
        # that record. The read is the script's purpose, not an incidental.
        "read_human_reliability_sample": True,
        "read_human_reliability_sample_reason": (
            "These labels are the input this script exists to consume; the "
            "kappa it writes is the figure docs/labelling_guideline.md v1.1 "
            "section 5 requires the report to quote."
        ),
        "guideline_version": "1.1",
    }
    out = MANIFESTS / f"{name}.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print()
    print(table.to_string(index=False))
    if thin:
        print()
        print(f"BELOW THE {MINIMUM_OVERLAP}-PARAGRAPH FLOOR: {', '.join(thin)}")
        print("  Report the interval, and say in the limitations that the "
              "sample fell under the guideline's minimum.")
    print(f"\nprovenance -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
