"""Auditing what the cleaner removed, to bound over-stripping.

Every probe in `shortcuts.py` looks for leakage: signal that should not be
there. Over-stripping is the opposite failure, and none of them would see it.

It also hides behind a circularity. If a strip rule destroys the confidential
content of a paragraph, the cleaned paragraph discloses nothing, the annotator
labels it 0, it never enters the positive set, and any check computed over
positives never sees the damage.

The rejected fix was to show annotators `text_raw`. That would be worse: the
guideline deliberately shows stripped text so a stamp cannot drive the label,
and contaminating gold labels with the marker the design is blind to is
unrecoverable after the round. Annotators keep seeing `text`.

This audit needs no labels at all, which is the point. The cleaner records
every removal, litigation stamps are highly repetitive, and so a whole corpus
collapses to a few dozen distinct strings per rule. Sorting unique removals by
word count descending puts over-stripping candidates at the top: a stamp is a
handful of words, and a long removal is prose.

Where "long" is cut, and a correction
-------------------------------------
``PROSE_WORD_THRESHOLD`` is **12**. An earlier version of this paragraph said
"25 or more", following the proposal in ``docs/reports/triage_dec09.md``
("a removal carrying 25+ words is prose"). The code has always used 12. The
number in the code is the one that decides ``is_defect``, so the prose has
been corrected to match it rather than the other way round -- changing the
constant would change the audit's verdict.
# why: UNDOCUMENTED - what moved the cut from the proposed 25 to 12. The
# reported outcome (longest marker removal: one word) clears both by a wide
# margin, so no published figure turns on it, but a future run on a different
# corpus would be sensitive to the choice.

What this module produces
-------------------------
DataFrames and one verdict dict. It writes no files.

What it reads
-------------
Raw document text passed in by the caller, which it re-cleans itself through
``safedoc.text.clean``. It needs no labels and no corpus artifact.

Who calls it
------------
``scripts/57_strip_audit.py`` re-reads the raw documents and writes
``results/tables/strip_audit_{inventory,marker_rules,candidates,leave_one_out}``.

# why: CLOSED, and the figures it replaced were wrong. This note recorded that
# "three marker rules, 51 distinct removals, longest one word" in
# DATA_STATEMENT.md and REPORT_DRAFT.md came from an ad-hoc run with no script
# behind it. Re-measured over all 779 raw documents: 8 marker rules, 4,564
# distinct removals, longest 7 words, 0 defects against the 12-word threshold.
# The old numbers described a sample, not the corpus.
#
# why: SUPERSEDED - do not re-quote "3 rules / 51 removals / longest 1 word".
# The VERDICT is unchanged and is the point: no marker rule removed anything
# of prose length, with 5 words of headroom.

Two recommendations from the triage note are NOT implemented here
-----------------------------------------------------------------
Both are in ``docs/reports/triage_dec09.md`` and neither exists in this file:

1. **Ranking by share of the host paragraph.** A 30-word removal from a
   200-word paragraph is furniture; the same removal from a 35-word paragraph
   gutted it. ``inventory`` ranks on absolute word count only, so a short
   paragraph destroyed by a phrase-matching rule does not rise in the queue.
2. **Counting the silent-deletion channel.** ``segment.py`` drops any block
   under ``MIN_PARAGRAPH_WORDS``, so a paragraph that cleaning pushes below
   that bound is deleted before it ever becomes a record. That is the most
   severe over-stripping outcome and it is invisible to this audit, which
   only ever sees removals from paragraphs that survived. Measuring it needs
   instrumentation in ``segment.py``, not analysis here.

So the bound this module reports is "no marker rule removed a prose-length
span from a surviving paragraph" -- which is narrower than "no content was
destroyed".
"""

from __future__ import annotations

import re

import pandas as pd

PROSE_WORD_THRESHOLD = 12
"""At or above this many words, a removal is more likely prose than a marker.

A judgement, not a validated cut-off.

Note the comparison is ``>=``, not ``>``: a 12-word removal already counts as
prose. "It only orders the queue" understates it -- the same constant also
sets ``is_defect``, and ``verdict`` turns that into the PASS/FAIL line the
report quotes. See the module docstring on why this is 12 and not the 25 the
triage note proposed.
"""

MARKER_KINDS = frozenset({"bates", "stamp_line", "redaction", "page_id", "exhibit_sticker"})
"""Rules that excise a MARKER from inside a paragraph the model will still see.

These are the dangerous ones. Their patterns match short, fixed strings, and a
long match means the pattern has escaped into prose — silently deleting the
very content we are trying to detect. Any prose-length removal by one of these
is a defect.

# why: this set is NARROWER than clean.py's PRODUCTION_KINDS, which also
# contains ``redaction_hole``, ``case_number``, ``page_number``,
# ``provenance`` and ``placeholder``. Removals of those five fall through to
# ``rule_type == "other"`` and so can NEVER be marked ``is_defect``, however
# long they are, and ``verdict`` does not count them. That is why the reported
# audit covers three marker rules rather than every stripping rule.
# why: MEASURED, and the exclusion hides nothing. Over the full corpus the
# five kinds outside MARKER_KINDS top out at 7 words -- page_number 1,352
# removals / longest 7, redaction_hole 67 / 7, case_number 26 / 1,
# placeholder 1 / 2, and `provenance` produced no removal at all -- so zero
# of them cross the 12-word prose threshold. Narrowing the audited set does
# not conceal a prose-length removal. Re-check this if a pattern changes,
# since `provenance` matches PHRASES and would be the first to escape.
#
# why: the remaining open question is only whether those five were judged
# pattern-safe (``case_number``
# and ``page_number`` do match fixed formats, but ``provenance`` matches
# phrases, which the triage note names as the prime suspects) or simply
# omitted. Until that is settled, read the PASS as covering the five kinds
# listed above and nothing else.
"""

BLOCK_KINDS = frozenset({"email_header", "reply_chain", "signature", "disclaimer"})
"""Rules that remove a whole structural BLOCK, prose included, by design.

Truncating at the first reply delimiter is supposed to discard the quoted
message body: it keeps each paragraph labelled exactly once instead of
counting it again in every message that quotes it. A long match here is
correct behaviour, so these rules are audited on whether they fire in the
right PLACE, not on how much they remove.
"""


def _normalise(text: str) -> str:
    """Collapse whitespace, strip and lowercase, for deduplicating removals.

    Args:
        text: A removed span.

    Returns:
        The normalised form used as the dedupe key -- never reported; the
        original ``matched`` string is what reaches the table.
    """
    # why: whitespace collapsing is what makes the dedupe work at all. The
    # same Bates stamp arrives with different line breaks and padding from
    # every page of a PDF text layer, so without this a corpus of 93 PDFs
    # yields hundreds of "distinct" strings instead of the few dozen the
    # audit is readable at.
    #
    # why: lowercasing can merge two genuinely different removals that differ
    # only in case, which would understate `distinct_strings` in
    # `rule_summary`. Harmless for the defect question -- word count is
    # case-insensitive -- but do not read the distinct counts as exact.
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def inventory(results: list, *, doc_ids: list[str] | None = None) -> pd.DataFrame:
    """Every distinct string the cleaner removed, with counts and rule.

    `results` is a list of `clean.CleanResult`. Deduplicates on the normalised
    string so a stamp appearing on 400 pages contributes one row.

    Args:
        results: ``clean.CleanResult`` objects, one per document, in the same
            order as `doc_ids`.
        doc_ids: Optional document labels. When omitted, a result's
            POSITION in the list is used as its document id, so
            ``n_documents`` still counts correctly but cannot be traced back
            to a real document.

    Returns:
        One row per (rule, normalised string): ``rule``, ``kind``,
        ``rule_type`` (marker / block / other), ``n_words``,
        ``n_occurrences``, ``n_documents``, ``looks_like_prose``,
        ``is_defect``, and ``matched`` truncated to 300 characters. Sorted by
        word count then occurrence count, both descending, so the
        over-stripping candidates are the first rows. Empty input gives an
        empty frame with NO columns -- every downstream function here guards
        on ``inv.empty`` for that reason.

    # why: the dedupe key is (rule, normalised string), not the string alone.
    # Two rules matching the same span is itself a finding -- it means the
    # patterns overlap and the per-rule attribution in `leave_one_out` will
    # double-count that span -- so collapsing them would hide it.
    #
    # why: `n_occurrences` counts every match while `n_documents` counts
    # distinct documents, and the gap between them is the repetitiveness the
    # whole approach relies on. A removal with n_occurrences == n_documents
    # fired once per document, which is unusual for a page stamp and worth a
    # look.
    #
    # why: `matched` is truncated to 300 characters for display. The word
    # count in `n_words` is taken from the FULL string first, so truncation
    # cannot hide a long removal from the defect test.
    """
    seen: dict[tuple[str, str], dict] = {}
    for position, result in enumerate(results):
        doc = doc_ids[position] if doc_ids else str(position)
        for removal in result.removals:
            key = (removal.rule, _normalise(removal.matched))
            entry = seen.setdefault(key, {
                "rule": removal.rule,
                "kind": removal.kind,
                "matched": removal.matched,
                "n_occurrences": 0,
                "documents": set(),
            })
            entry["n_occurrences"] += 1
            entry["documents"].add(doc)

    rows = []
    for entry in seen.values():
        words = len(str(entry["matched"]).split())
        kind = entry["kind"]
        is_marker = kind in MARKER_KINDS
        rows.append({
            "rule": entry["rule"],
            "kind": kind,
            "rule_type": "marker" if is_marker else ("block" if kind in BLOCK_KINDS else "other"),
            "n_words": words,
            "n_occurrences": entry["n_occurrences"],
            "n_documents": len(entry["documents"]),
            "looks_like_prose": words >= PROSE_WORD_THRESHOLD,
            # Only a marker rule removing prose is a defect. A block rule
            # removing prose is doing its job.
            "is_defect": bool(is_marker and words >= PROSE_WORD_THRESHOLD),
            "matched": str(entry["matched"])[:300],
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["n_words", "n_occurrences"], ascending=[False, False]).reset_index(
        drop=True
    )


def rule_summary(inv: pd.DataFrame) -> pd.DataFrame:
    """Per-rule attribution: which rule to narrow, not just that one is wrong.

    Rules matching on phrases are the ones to read first; rules matching
    structural furniture such as Bates numbers are inherently safe because
    their patterns cannot match prose.

    Args:
        inv: `inventory` output.

    Returns:
        One row per (rule, kind), sorted by ``prose_candidates`` descending.
        Returns the empty input unchanged when `inv` is empty.
    """
    if inv.empty:
        return inv
    # why: `documents_touched` aggregates with MAX, not sum, and it is a
    # LOWER BOUND, not a count. It takes the largest per-string document
    # count, so a rule whose two distinct removals hit five disjoint
    # documents each reports 5 rather than 10. Summing would overcount the
    # other way, since one document can contribute several distinct strings;
    # the union is not recoverable from the inventory frame, which keeps only
    # the count. Read it as "at least this many documents".
    grouped = inv.groupby(["rule", "kind"], as_index=False).agg(
        distinct_strings=("matched", "count"),
        total_removals=("n_occurrences", "sum"),
        documents_touched=("n_documents", "max"),
        max_words=("n_words", "max"),
        median_words=("n_words", "median"),
        prose_candidates=("looks_like_prose", "sum"),
    )
    return grouped.sort_values("prose_candidates", ascending=False).reset_index(drop=True)


def over_stripping_candidates(inv: pd.DataFrame, *, top: int = 40) -> pd.DataFrame:
    """The queue a human reads: marker rules that swallowed prose.

    Complete coverage of what each marker rule removes, not a sampled
    estimate, and no human judgement needed to build it. Block rules are
    excluded because removing prose is their purpose; flagging them produces
    dozens of false alarms and an audit that cries wolf gets ignored.

    Args:
        inv: `inventory` output.
        top: Cap on rows returned. 40 is a queue length a human will actually
            work through in one sitting, not a statistical cut -- `verdict`
            reports the UNCAPPED defect count, so capping here cannot hide a
            failure from the report.

    Returns:
        The defect rows, longest removal first, at most `top` of them. Empty
        frame when there are none, which is the expected result.
    """
    if inv.empty:
        return inv
    # why: filters on `is_defect`, which is already marker-only, so block
    # rules are excluded here by construction rather than by a second test.
    # A block rule that fires in the WRONG PLACE is a real failure this
    # queue cannot show -- see the module docstring; block rules are audited
    # on position, which nothing in this file does.
    return inv[inv["is_defect"]].head(top)


def verdict(inv: pd.DataFrame) -> dict:
    """One-line answer: did any marker rule escape into prose?

    This is the number the report quotes for the over-stripping bound.

    Args:
        inv: `inventory` output.

    Returns:
        ``marker_rules_audited``, ``distinct_marker_removals``,
        ``longest_marker_removal_words``, ``marker_removals_reaching_prose_length``
        and a ``status`` string beginning ``PASS`` or ``FAIL``. On an empty
        inventory, a dict with ``status`` ALONE and none of the counts --
        callers must not index the count keys unconditionally.

    # why: an empty inventory returns "no removals recorded" rather than
    # PASS. A corpus the cleaner removed nothing from has not been audited;
    # reporting that as a pass would turn a wiring fault (cleaner not run, or
    # results not collected) into a clean bill of health.
    #
    # why: `longest_marker_removal_words` is the figure the report leans on,
    # not the defect count. Zero defects only says nothing crossed 12 words;
    # the longest actual removal says how much headroom there was. The
    # reported value is one word, i.e. the marker patterns never came close
    # to prose -- a much stronger statement than "zero defects".
    """
    if inv.empty:
        return {"status": "no removals recorded"}
    markers = inv[inv["rule_type"] == "marker"]
    defects = inv[inv["is_defect"]]
    return {
        "marker_rules_audited": int(markers["rule"].nunique()),
        "distinct_marker_removals": int(len(markers)),
        "longest_marker_removal_words": int(markers["n_words"].max()) if len(markers) else 0,
        "marker_removals_reaching_prose_length": int(len(defects)),
        "status": "PASS - no marker rule removed prose" if defects.empty
                  else f"FAIL - {len(defects)} marker removals are prose-length",
    }


def leave_one_out(texts: list[str], *, rule_names: list[str] | None = None) -> pd.DataFrame:
    """How much text each rule is responsible for removing.

    Disabling one rule at a time and measuring the change in surviving
    characters attributes the cost of each rule separately, which is what tells
    you which one to narrow.

    Args:
        texts: Raw document texts. Re-cleaned here, repeatedly.
        rule_names: Rules to attribute. When omitted, every rule that fired
            anywhere in `texts`.

    Returns:
        A frame led by an ``(all rules active)`` row, then one row per rule,
        sorted by ``extra_chars_kept_if_disabled`` descending -- the rule
        removing the most text first. Columns: ``chars_surviving``,
        ``chars_removed``, ``pct_removed``, ``extra_chars_kept_if_disabled``.

    # why: "disabling" is SIMULATED, not real -- the function never re-runs
    # the cleaner with a rule turned off. It adds back the summed length of
    # that rule's matches, which is only an approximation, and it is
    # optimistic where rules OVERLAP: when two patterns match the same span,
    # that span is credited to both, so the per-rule figures can sum to more
    # than the total removed. Compare each row against the
    # ``(all rules active)`` row, never against the sum of the others.
    # A true leave-one-out would need clean() to accept a rule subset.
    #
    # why: characters, not words or paragraphs. It is the cheapest proxy for
    # "how much text does this rule cost", and the unit is comparable across
    # rules that remove stamps and rules that remove whole blocks. It says
    # nothing about whether the removed characters mattered -- that is the
    # defect question, and `inventory` answers it.
    """
    from safedoc.text import clean as C

    # why: C.clean is called over the whole corpus once here, once for
    # raw_total's loop-free counterpart, once to collect rule names, and once
    # more PER RULE in the loop below -- so the corpus is cleaned
    # O(len(all_rules)) times. Acceptable at 93 PDFs and a dozen rules, and
    # the reason this is an audit run by hand rather than a pipeline stage.
    baseline = sum(len(C.clean(t).text) for t in texts)
    raw_total = sum(len(t) for t in texts)

    all_rules = rule_names or sorted({r.rule for t in texts for r in C.clean(t).removals})
    rows = [{
        "rule": "(all rules active)",
        "chars_surviving": baseline,
        "chars_removed": raw_total - baseline,
        "pct_removed": 100 * (raw_total - baseline) / max(raw_total, 1),
        "extra_chars_kept_if_disabled": 0,
    }]

    for rule in all_rules:
        # Re-clean with this rule's removals restored, approximated by summing
        # the characters that rule took out.
        removed_by_rule = sum(
            len(r.matched) for t in texts for r in C.clean(t).removals if r.rule == rule
        )
        rows.append({
            "rule": rule,
            "chars_surviving": baseline + removed_by_rule,
            "chars_removed": raw_total - baseline - removed_by_rule,
            "pct_removed": 100 * (raw_total - baseline - removed_by_rule) / max(raw_total, 1),
            "extra_chars_kept_if_disabled": removed_by_rule,
        })
    return pd.DataFrame(rows).sort_values(
        "extra_chars_kept_if_disabled", ascending=False
    ).reset_index(drop=True)


def audit_corpus(texts: list[str], doc_ids: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Run the whole audit over a corpus of raw document texts.

    Args:
        texts: Raw document texts, before cleaning.
        doc_ids: Optional document labels, same order as `texts`.

    Returns:
        ``{"inventory", "by_rule", "candidates", "leave_one_out"}``, all
        DataFrames. Note it does NOT include ``verdict`` -- call
        ``verdict(result["inventory"])`` for the PASS/FAIL line the report
        quotes.

    # why: this is the entry point an ad-hoc run should use, and it takes RAW
    # text rather than the processed corpus. The audit must see what the
    # cleaner removed, and `data/processed/paragraphs_*.parquet` holds only
    # survivors plus their `text_raw`; the removal records live nowhere on
    # disk, so they have to be regenerated by re-cleaning. Pass the same raw
    # text scripts/30_build_paragraphs.py was given, or the audit describes a
    # different corpus from the one the models were trained on.
    """
    from safedoc.text import clean as C

    results = [C.clean(t) for t in texts]
    inv = inventory(results, doc_ids=doc_ids)
    return {
        "inventory": inv,
        "by_rule": rule_summary(inv),
        "candidates": over_stripping_candidates(inv),
        "leave_one_out": leave_one_out(texts),
    }
