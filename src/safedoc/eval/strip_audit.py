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
handful of words, and a removal carrying 25 or more is prose.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

PROSE_WORD_THRESHOLD = 12
"""Above this many words, a removal is more likely prose than a marker.

A judgement, not a validated cut-off. It only orders the queue.
"""

MARKER_KINDS = frozenset({"bates", "stamp_line", "redaction", "page_id", "exhibit_sticker"})
"""Rules that excise a MARKER from inside a paragraph the model will still see.

These are the dangerous ones. Their patterns match short, fixed strings, and a
long match means the pattern has escaped into prose — silently deleting the
very content we are trying to detect. Any prose-length removal by one of these
is a defect.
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
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def inventory(results: list, *, doc_ids: list[str] | None = None) -> pd.DataFrame:
    """Every distinct string the cleaner removed, with counts and rule.

    `results` is a list of `clean.CleanResult`. Deduplicates on the normalised
    string so a stamp appearing on 400 pages contributes one row.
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
    """
    if inv.empty:
        return inv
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
    """
    if inv.empty:
        return inv
    return inv[inv["is_defect"]].head(top)


def verdict(inv: pd.DataFrame) -> dict:
    """One-line answer: did any marker rule escape into prose?

    This is the number the report quotes for the over-stripping bound.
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
    """
    from safedoc.text import clean as C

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
    """Run the whole audit over a corpus of raw document texts."""
    from safedoc.text import clean as C

    results = [C.clean(t) for t in texts]
    inv = inventory(results, doc_ids=doc_ids)
    return {
        "inventory": inv,
        "by_rule": rule_summary(inv),
        "candidates": over_stripping_candidates(inv),
        "leave_one_out": leave_one_out(texts),
    }
