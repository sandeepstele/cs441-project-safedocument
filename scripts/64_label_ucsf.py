"""Label the UCSF paragraphs with the two LLM annotators -- GATED, see below.

What this produces
------------------
One JSON-lines file per annotator, in the same format
``scripts/46_apply_labels.py`` already consumes:

    data/interim/labels_ucsf_llm_a.jsonl      (AnthropicAnnotator)
    data/interim/labels_ucsf_llm_b.jsonl      (GeminiAnnotator)

and one provenance manifest:

    data/manifests/label_run_<corpus>.json

It does **not** write labels into any parquet. `46_apply_labels.py` owns the
write-back, and keeping that split means a bad annotation run is deleted by
removing a JSONL rather than by rebuilding the corpus.

What it reads
-------------
``data/processed/paragraphs_ucsf.parquet`` (``--corpus ucsf``) or
``data/processed/synthetic_train.parquet`` (``--corpus synthetic``),
``docs/labelling_guideline.md`` via `safedoc.labeling.annotate_llm`, and
``docs/DECISIONS.md`` when checking the ruling gate. API keys come from
``.env`` through `safedoc.config`.

Who calls it
------------
A human at the command line. The dry run, which needs no ruling:

    ./.venv/bin/python scripts/64_label_ucsf.py --corpus synthetic --max 12

The gated run, which does:

    ./.venv/bin/python scripts/64_label_ucsf.py --corpus ucsf --ruling O-8

=============================================================================
WHY THIS SCRIPT IS GATED, AND WHAT THE GATE IS
=============================================================================
Sending real internal paragraphs to a hosted API is governed by the first hard
constraint in ``CLAUDE.md``, ruled by the project owner on 2026-12-09 and recorded as
**R-20**: hosted models may be used as ANNOTATORS, never as BASELINES on test
data, and corpus text never goes into an agent conversation. This script is
named in that constraint as one of the two permitted annotation pipelines.

Three consequences bind here:

* **Annotation is permitted** on these paragraphs. The earlier wording ("real
  internal paragraphs never go into a third-party or hosted API prompt") was
  stricter than the project's own practice and would have retroactively
  condemned its headline labels -- the Google exhibits are also "Real
  internal" and all 1,100 of their test labels were made this way.
* **Scoring is not**, for any baseline. `FORBIDDEN_SLICES` enforces it here.
* **Ad-hoc pasting is not.** Corpus text never enters a Claude Code or agent
  prompt, including a subagent's. That is why this is a script a human runs,
  and why `write_manifest` records counts only.

The gate stays in place even though the ruling exists, because the ruling has
to be *findable*. ``--ruling <id>`` must name a decision `docs/DECISIONS.md`
actually contains, so the authority travels with the repository rather than
with whoever remembers the conversation. An agent cannot satisfy it by
believing it has approval, and a relayed "go ahead" in a chat message is not
enough. For this corpus the ruling is ``R-20``. See `ruling_is_recorded`.

Decisions baked in
------------------
* **Selection is by ``source``, not by ``slice``.** All 648 UCSF paragraphs
  carry ``slice == "train"``, so they are invisible to
  ``40_label_real.py``, whose ``--slice`` is restricted to ``val_real`` and
  ``test_real_internal``. That restriction is left intact and this script is a
  separate entry point rather than a loosened ``choices`` list -- the two
  scripts answer to different gates and should not share one argument that
  could be typed wrong.
* **The dry-run corpus is synthetic, and it is a real API run.** Synthetic
  paragraphs are generator-written, so they are outside the constraint
  entirely, and they carry gold labels -- which makes the plumbing test also
  a fidelity check on the two annotators against known answers. See
  `report_fidelity`.
* **``--redact`` exists, is OFF by default, and is RECOMMENDED ON for this
  corpus.** It replaces email addresses and phone numbers with placeholders
  before the text is sent. The default stays off because silently changing the
  text an annotator sees, relative to the text the corpus stores, would make
  the labels describe a document the project does not have — so a human types
  the flag rather than inheriting it. Whether it ran is in the manifest.

  It is recommended on here because of what the marginal exposure actually
  looks like (measured 2026-12-09, local, no API). Baseline is the **873
  `val_real` paragraphs** already sent to both vendors — not the frozen slice;
  see the superseded note below. Against it, UCSF's 648 paragraphs add 13.0%
  more words, 29.6% more email addresses and 17.1% more name-like token pairs:
  more paragraphs but far less text, because these average 52 tokens.

  The exception is phone numbers, and it is stark: **120 occurrences against
  3**. `val_real` has essentially none; this corpus has forty times as many.
  That is the one dimension where UCSF is a material increase, and `--redact`
  eliminates exactly it.

  # why: SUPERSEDED, and why the baseline is val_real alone. An earlier
  # version of this note used a 1,973-paragraph baseline that pooled
  # `val_real` with the 1,100 frozen `test_real_internal` paragraphs, giving
  # +5.0% words / +7.4% emails / +187.5% phones (commit 09fb394). Obtaining
  # it meant counting identifiers in the frozen slice's text, which the fourth
  # hard constraint in CLAUDE.md forbids: "the frozen test set ... not to be
  # read". The counts are aggregates and no text or label was examined, but
  # the rule is a bright line and does not bend to a harmless read. The
  # figures above rest on the unfrozen slice only. The conclusion did not
  # change -- it got stronger, since the pooled baseline diluted the phone
  # signal from 40x to 1.9x by averaging in a slice that has 64 of them.
  # why: and it costs the labels nothing. A phone number cannot legitimately
  # decide a label here: the six categories are business-confidentiality
  # categories, and `config.CONFIDENTIAL_CATEGORIES` excludes personal data
  # on purpose because existing PII tooling covers it. Redaction does NOT
  # touch names, which remain the largest share of the exposure at 687
  # occurrences and are not removable without destroying the prose.
* **No write-back, by design.** See above.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from freeze_lib import git_commit  # noqa: E402

from safedoc import schema  # noqa: E402
from safedoc.config import INTERIM, MANIFESTS, PROCESSED, ROOT, SEED  # noqa: E402

SCRIPT = "scripts/64_label_ucsf.py"

DECISIONS_PATH = ROOT / "docs" / "DECISIONS.md"

#: The two corpora this script will read, and whether sending them to a hosted
#: API needs a recorded ruling.
#:
#: # why: a table rather than an if-chain, so that adding a corpus forces an
#: # explicit answer to "does this one need the gate?". The sources are listed
#: # rather than inferred from the file, because the guard in `select` checks
#: # the frame's actual source column against this list -- a parquet whose
#: # contents changed under us fails loudly instead of being sent.
CORPORA: dict[str, dict] = {
    "synthetic": {
        "parquet": "synthetic_train.parquet",
        "sources": ("synthetic",),
        "needs_ruling": False,
        "has_gold": True,
    },
    "ucsf": {
        "parquet": "paragraphs_ucsf.parquet",
        "sources": ("ucsf_mckinsey", "ucsf_mallinckrodt"),
        "needs_ruling": True,
        "has_gold": False,
    },
}

#: Slices that must never appear in a frame this script is about to send.
#:
#: # why: belt and braces over the corpus table. CLAUDE.md's second hard
#: # constraint ("test paragraphs never go to a hosted API") is the one whose
#: # violation cannot be undone -- a test paragraph a hosted model has seen is
#: # contaminated for every baseline afterwards, and no later commit repairs
#: # it. The check costs one set intersection.
FORBIDDEN_SLICES = ("test_real_internal", "test_real_public", "test_synthetic")

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}(?!\d)")

#: Characters per token, for the pre-flight estimate only.
#:
#: # why: 4.0 is the standard English rough rule, not a tokeniser. The
#: # estimate exists to catch an order-of-magnitude surprise before a run
#: # starts; the billed figure comes from the provider. Do not quote it as a
#: # measured token count.
CHARS_PER_TOKEN = 4.0


def ruling_is_recorded(decision_id: str) -> bool:
    """Whether `docs/DECISIONS.md` contains a decision with this id.

    Args:
        decision_id: A decision key such as ``"O-8"``, matched against the
            heading form `### <id>.` that DECISIONS.md uses throughout.

    Returns:
        True if a heading for that id exists.

    Raises:
        FileNotFoundError: if DECISIONS.md is missing, rather than treating an
            absent decisions log as "no ruling found" and printing a message
            that sends the reader looking for the wrong problem.

    # why: this checks only that the decision EXISTS, not what it says. A
    # script cannot read a prose ruling and decide whether it is permission.
    # The gate's job is to force the ruling into the repository, where a human
    # and the next session can both read it; the human typing `--ruling O-8`
    # is the one asserting that O-8 says yes.
    """
    if not DECISIONS_PATH.exists():
        raise FileNotFoundError(f"decisions log not found at {DECISIONS_PATH}")
    pattern = re.compile(rf"^###\s+{re.escape(decision_id)}\.", re.MULTILINE)
    return bool(pattern.search(DECISIONS_PATH.read_text()))


def select(df: pd.DataFrame, *, corpus: str, max_paragraphs: int | None,
           seed: int = SEED) -> pd.DataFrame:
    """Take paragraphs for labelling, spreading the budget across documents.

    Args:
        df: A corpus frame read through `schema.read`.
        corpus: Key into `CORPORA`; its ``sources`` select the rows.
        max_paragraphs: Cap, or None for every row.
        seed: Shuffle seed, defaulting to the project `SEED`.

    Returns:
        The selected rows, round-robin across documents, with no helper
        columns left on the frame.

    Raises:
        ValueError: if the frame carries a source outside the corpus's
            declared set, or any row in a slice in `FORBIDDEN_SLICES`.

    # why: round-robin across documents rather than `head(n)`, mirroring
    # `scripts/40_label_real.py:select`. UCSF yield is concentrated -- 648
    # paragraphs over 247 documents, so a handful of documents carry a
    # disproportionate share -- and taking the first N would label a few
    # documents exhaustively. That inflates the intra-document correlation and
    # shrinks the effective sample size every interval in the report depends
    # on.
    # why: NOT imported from 40_label_real.py despite being the same logic.
    # A module whose name starts with a digit is not importable by `import`,
    # and reaching for importlib to share ten lines would make both scripts
    # harder to read than the duplication does. The two are kept in step by
    # this comment naming the other.
    """
    allowed = set(CORPORA[corpus]["sources"])
    present = set(df["source"].dropna().unique())
    unexpected = present - allowed
    if unexpected:
        raise ValueError(
            f"corpus {corpus!r} expects sources {sorted(allowed)} but the frame "
            f"also carries {sorted(unexpected)}; refusing to send it")

    block = df[df["source"].isin(allowed)].copy()
    bad_slices = set(block["slice"].dropna().unique()) & set(FORBIDDEN_SLICES)
    if bad_slices:
        raise ValueError(
            f"refusing to send paragraphs from test slices {sorted(bad_slices)} "
            "to a hosted API (CLAUDE.md hard constraint)")

    if max_paragraphs is None or len(block) <= max_paragraphs:
        return block
    block = block.sample(frac=1.0, random_state=seed)
    block["_rank"] = block.groupby("doc_id").cumcount()
    block = block.sort_values(["_rank", "doc_id"])
    return block.head(max_paragraphs).drop(columns="_rank")


def redact(text: str) -> tuple[str, int]:
    """Replace email addresses and phone numbers with placeholders.

    Args:
        text: A cleaned paragraph.

    Returns:
        ``(redacted_text, n_substitutions)``.

    # why: placeholders rather than deletion, so the paragraph keeps its
    # shape. A sentence with the address cut out reads as a grammatical
    # error, and an annotator asked to judge a malformed sentence is being
    # asked a different question than the one the corpus poses.
    """
    out, n_email = EMAIL_PATTERN.subn("[EMAIL]", text)
    out, n_phone = PHONE_PATTERN.subn("[PHONE]", out)
    return out, n_email + n_phone


def estimate(todo: pd.DataFrame, *, n_annotators: int) -> dict:
    """Pre-flight token estimate for a labelling run.

    Args:
        todo: The selected paragraphs.
        n_annotators: 1 or 2.

    Returns:
        A dict of the estimate, embedded in the manifest and printed before
        any call is made.

    # why: the guideline is inlined verbatim into EVERY prompt
    # (`annotate_llm._build_system_prompt`), so for paragraphs this short it
    # dominates the bill -- measured at 93% of input tokens for UCSF. That
    # makes the estimate almost a function of the paragraph COUNT rather than
    # the text length, and it is the reason a caching change to
    # `annotate_llm` would be worth more than any saving available here.
    """
    from safedoc.labeling.annotate_llm import GUIDELINE_PATH

    guideline_tokens = len(GUIDELINE_PATH.read_text()) / CHARS_PER_TOKEN
    # why: +120 for the fixed scaffold around the guideline (the answer-format
    # block and the category list). Rounded, not counted.
    per_call_fixed = guideline_tokens + 120
    para_tokens = todo["text"].astype(str).str.len() / CHARS_PER_TOKEN
    input_tokens = n_annotators * (per_call_fixed * len(todo) + para_tokens.sum())
    return {
        "paragraphs": int(len(todo)),
        "documents": int(todo["doc_id"].nunique()),
        "annotators": n_annotators,
        "guideline_tokens_per_call": round(guideline_tokens),
        "guideline_share_of_input": round(
            per_call_fixed / (per_call_fixed + para_tokens.mean()), 3),
        "est_input_tokens": int(input_tokens),
        # why: 60 output tokens per call, from the four-field object with a
        # one-sentence reason. Output is a rounding error next to input here.
        "est_output_tokens": int(n_annotators * len(todo) * 60),
        "basis": f"{CHARS_PER_TOKEN} chars/token, not a tokeniser",
    }


def report_fidelity(result: pd.DataFrame, gold: pd.DataFrame, name: str) -> dict:
    """Compare an annotator's labels against gold labels, where gold exists.

    Args:
        result: `annotate_frame` output, with ``para_id`` and ``label``.
        gold: The selected corpus rows, with ``para_id`` and ``label``.
        name: Annotator name, for the printed line.

    Returns:
        A dict of counts and agreement, or ``{}`` when nothing overlaps.

    # why: this is the dry run's payload, not a side effect. Proving the
    # plumbing works only shows the JSON parses; running against the
    # generator's own labels also shows whether the annotator AGREES with the
    # construct the synthetic data encodes. A dry run that comes back at
    # chance would mean the guideline and the generator disagree about what
    # confidential means, which is a finding about the project and not about
    # this script.
    # why: deliberately NOT called a reliability coefficient. Generator labels
    # are the generator's intent, not an independent human judgement, so this
    # is a construct-consistency check. Guideline section 5 and P-2 govern
    # what may be reported as agreement.
    """
    merged = result.merge(
        gold[["para_id", "label"]].rename(columns={"label": "gold"}),
        on="para_id", how="inner")
    scored = merged[merged["label"].notna() & merged["gold"].notna()]
    if scored.empty:
        return {}
    agree = (scored["label"].astype(int) == scored["gold"].astype(int))
    stats = {
        "n_scored": int(len(scored)),
        "agreement_with_gold": round(float(agree.mean()), 3),
        "annotator_positive_rate": round(float(scored["label"].astype(int).mean()), 3),
        "gold_positive_rate": round(float(scored["gold"].astype(int).mean()), 3),
    }
    print(f"    vs gold: {stats['agreement_with_gold']:.1%} agreement on "
          f"{stats['n_scored']} paragraphs "
          f"(annotator positive {stats['annotator_positive_rate']:.1%}, "
          f"gold {stats['gold_positive_rate']:.1%})")
    return stats


def write_manifest(path: Path, payload: dict) -> None:
    """Write the run's provenance manifest.

    Args:
        path: Destination under ``data/manifests/``.
        payload: The record to serialise.

    # why: CLAUDE.md rule 5 -- a script that writes an artifact writes
    # provenance with it. `40_label_real.py` writes none, so the existing
    # label JSONLs cannot be traced to a commit; this script does not repeat
    # that. NO PARAGRAPH TEXT GOES IN HERE, only counts and parameters: the
    # corpus carries real employees' names and emails, and on 2026-12-09
    # `scripts/57_strip_audit.py` published 212,467 characters of it to a
    # tracked results table by way of a column that looked like metadata.
    """
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"manifest -> {path}")


def main() -> int:
    """Parse arguments, check the gate, label, and record provenance.

    Returns:
        0 on success; 1 if the gate is unsatisfied, the corpus is missing, or
        the selection is empty. Every exit prints the reason.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="synthetic", choices=sorted(CORPORA),
                        help="synthetic is the ungated dry run; ucsf needs --ruling")
    parser.add_argument("--ruling", default=None,
                        help="id of the decision in docs/DECISIONS.md that "
                             "authorises sending this corpus to a hosted API")
    parser.add_argument("--max", type=int, default=None,
                        help="cap the number of paragraphs labelled")
    parser.add_argument("--annotator", default="both",
                        choices=["both", "llm_a", "llm_b"])
    parser.add_argument("--redact", action="store_true",
                        help="replace emails and phone numbers before sending")
    parser.add_argument("--estimate-only", action="store_true",
                        help="print the token estimate and exit without calling any API")
    args = parser.parse_args()

    spec = CORPORA[args.corpus]
    path = PROCESSED / spec["parquet"]
    if not path.exists():
        print(f"corpus not found: {path}", file=sys.stderr)
        return 1

    df = schema.read(path)
    todo = select(df, corpus=args.corpus, max_paragraphs=args.max)
    if todo.empty:
        print(f"no paragraphs selected for corpus {args.corpus!r}", file=sys.stderr)
        return 1

    n_annotators = 2 if args.annotator == "both" else 1
    est = estimate(todo, n_annotators=n_annotators)
    print(f"corpus {args.corpus!r}: {est['paragraphs']:,} paragraphs from "
          f"{est['documents']} documents, {n_annotators} annotator(s)")
    print(f"  estimated input ~{est['est_input_tokens']:,} tokens "
          f"({est['guideline_share_of_input']:.0%} of it the re-sent guideline), "
          f"output ~{est['est_output_tokens']:,}")

    if args.estimate_only:
        print("--estimate-only: no API call made")
        return 0

    # why: the gate is checked AFTER the estimate and BEFORE any client is
    # constructed, so that `--estimate-only` and a blocked run both cost
    # nothing, and a reader who runs the gated form without a ruling still
    # learns what the run would have cost.
    if spec["needs_ruling"]:
        if not args.ruling:
            print(
                f"\nBLOCKED. Corpus {args.corpus!r} is real internal document text.\n"
                "CLAUDE.md permits hosted models as ANNOTATORS on it, but the "
                "authorising decision has to be named explicitly:\n"
                f"  {SCRIPT} --corpus {args.corpus} --ruling <decision-id>\n"
                "For this corpus that is R-20 (the project owner, 2026-12-09).",
                file=sys.stderr)
            return 1
        if not ruling_is_recorded(args.ruling):
            print(
                f"\nBLOCKED. No decision {args.ruling!r} in {DECISIONS_PATH}.\n"
                "The ruling has to be written into the decisions log before this "
                "script will send anything -- a relayed go-ahead is not enough, "
                "because the next session cannot read a chat message.",
                file=sys.stderr)
            return 1
        print(f"  ruling {args.ruling} found in docs/DECISIONS.md")

    if args.redact:
        redacted = todo["text"].astype(str).map(redact)
        todo = todo.assign(text=[t for t, _ in redacted])
        n_subs = int(sum(n for _, n in redacted))
        print(f"  redacted {n_subs} email/phone spans before sending")
    else:
        n_subs = 0

    from safedoc.labeling.annotate_llm import AnthropicAnnotator, GeminiAnnotator, annotate_frame

    annotators = []
    if args.annotator in ("both", "llm_a"):
        annotators.append(AnthropicAnnotator())
    if args.annotator in ("both", "llm_b"):
        annotators.append(GeminiAnnotator())

    runs: dict[str, dict] = {}
    for annotator in annotators:
        out_path = INTERIM / f"labels_{args.corpus}_{annotator.name}.jsonl"
        print(f"  {annotator.name} -> {out_path.name}")
        result = annotate_frame(todo, annotator, out_path=out_path)
        ok = result["label"].notna()
        print(f"    done: {int(ok.sum()):,} labelled, {int((~ok).sum())} errors, "
              f"positives {int(result.loc[ok, 'label'].sum()):,} "
              f"({result.loc[ok, 'label'].mean():.1%})")
        runs[annotator.name] = {
            "output": str(out_path.relative_to(ROOT)),
            "model": annotator.model,
            "n_labelled": int(ok.sum()),
            "n_errors": int((~ok).sum()),
            "positive_rate": round(float(result.loc[ok, "label"].mean()), 3)
            if int(ok.sum()) else None,
        }
        if spec["has_gold"]:
            fidelity = report_fidelity(result, todo, annotator.name)
            if fidelity:
                runs[annotator.name]["vs_gold"] = fidelity

    # why: the annotator selection is in the manifest FILENAME, not just the
    # body. The two annotators hit different vendors and are safely run as two
    # concurrent processes to halve a 1,296-call wall clock; with one shared
    # filename the second process to finish would overwrite the first's
    # provenance, leaving a manifest that describes half the run and reads as
    # if it described all of it.
    suffix = "" if args.annotator == "both" else f"_{args.annotator}"
    write_manifest(MANIFESTS / f"label_run_{args.corpus}{suffix}.json", {
        "script": SCRIPT,
        "git_commit": git_commit(),
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "corpus": args.corpus,
        "input": str(path.relative_to(ROOT)),
        "ruling": args.ruling,
        "redacted": bool(args.redact),
        "n_redacted_spans": n_subs,
        "seed": SEED,
        "estimate": est,
        "annotators": runs,
    })

    # why: printed rather than done. This script deliberately does not touch
    # any parquet -- see the module docstring -- so the run is not finished
    # until a human decides the JSONLs are good enough to apply.
    # why: `46_apply_labels.py` will NOT pick these up as written. It iterates
    # `for slice_name in SLICES`, and the corpus names here ("ucsf",
    # "synthetic") are SOURCE names, not slice names -- every UCSF paragraph
    # carries `slice == "train"`. So the JSONLs are inert until 46 grows a
    # corpus-keyed path. Saying so here rather than printing a next step that
    # silently does nothing, which is the failure this project pays most for.
    # `45_agreement.py --slice ucsf` DOES work unmodified: it joins on
    # para_id and never loops over SLICES.
    print(f"\nNo parquet was modified. Next:\n"
          f"  kappa between the annotators: "
          f"./.venv/bin/python scripts/45_agreement.py --slice {args.corpus}\n"
          f"  write-back: NOT yet wired. scripts/46_apply_labels.py iterates "
          f"SLICES, and {args.corpus!r} is a source name, not a slice -- these "
          f"labels are inert until it takes a --corpus argument.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
