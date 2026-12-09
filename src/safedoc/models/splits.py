"""Group-aware splitting and the leakage checks that guard it.

Produces splits, folds and audits over a schema-conformant paragraph frame
(`safedoc.schema`): `group_holdout` (one disjoint train/test split),
`grouped_folds` (stratified group-disjoint CV folds), `assert_disjoint` (the
pre-fit and pre-score guard), `near_duplicate_audit` (text-similarity check
that grouping cannot catch) and `freeze_hash` (the test-set digest quoted in
the report). Writes no artifact.

Called by `scripts/50_train_evaluate.py` and `scripts/55_training_mix.py`
(`assert_disjoint`, `freeze_hash`, `group_holdout`) and by
`safedoc.eval.shortcuts` (`grouped_folds`, for the shortcut battery and the
label-shuffle control).

# why: WHAT A GROUP IS. `group_id` is built in
# `scripts/30_build_paragraphs.py::assign_groups` as
# f"{company_id}||{document_family}", where the document family links any two
# documents sharing a normalised paragraph. So one group spans a company AND
# its text-sharing document cluster — the two keys are combined, not
# alternatives. For synthetic data the group is the company
# (`data/synthetic/factsheets.py`): every document and both members of every
# minimal pair carry one group_id, which is what makes the pairs safe.
# Templates and generation prompts are therefore NOT separate group keys; they
# are covered only to the extent that one company's paragraphs came from one
# factsheet.
# why: leakage through any of those four channels (document, company,
# template, prompt) inflates every score, and the inflation is invisible — it
# looks like a good model. That is why `assert_disjoint` is called twice per
# run rather than relied on once.

The single most expensive mistake available to this project is a split that
lets related paragraphs sit on both sides of a train/test boundary. Drafts,
forwards and attachment copies genuinely repeat text across documents in this
corpus, and synthetic minimal pairs are near-identical by construction. A
random paragraph split would therefore report a score that measures
memorisation. On a comparable biomedical benchmark, moving from a random split
to a document-disjoint one dropped F-score from 77.9 to 64.4.

Everything here splits on `group_id`, never on rows.

# why: the 77.9 -> 64.4 figure is a published random-vs-document-disjoint
# comparison on a biomedical benchmark; this project never ran the leaky
# variant, so it has no such number of its own and must not imply one.
# What it does have, for the same "where the boundary falls dominates" point,
# is a measured convenience-subset effect: scoring only the 832 paragraphs
# both annotators agreed on gave AP 0.811 for the best arm, against 0.720 on
# the full 1,100 (DECISIONS.md R-9). Same model, easier slice, +0.09 AP.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from safedoc.config import SEED


def group_holdout(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    seed: int = SEED,
    group_col: str = "group_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into two frames that share no group.

    Args:
        df: Schema-conformant paragraph frame.
        test_size: Fraction of GROUPS (not rows) in the second frame.
        seed: `random_state` for the splitter.
        group_col: Column holding the anti-leakage key.

    Returns:
        (train, test) as independent copies, sharing no value of `group_col`.

    Note:
        Not stratified. Used in `scripts/55_training_mix.py` to carve a
        calibration half out of val_real, where the label balance is not
        controlled.
    """
    # why: GroupShuffleSplit here rather than StratifiedGroupKFold (used in
    # `grouped_folds`) because this is a single split, not a fold scheme, and
    # it must honour an exact size fraction. StratifiedGroupKFold offers no
    # test_size and would force the split to 1/n_splits. The cost is no label
    # stratification, which matters: with a few hundred real paragraphs a
    # GroupShuffleSplit can land a visibly different positive rate on each
    # side, so check the prevalence of both halves before trusting a
    # comparison across them.
    # why: test_size counts groups, not paragraphs, so a 0.2 request can yield
    # far from 20% of rows when document lengths are uneven — and they are
    # (R-6: the labelled test sample is document-balanced, not
    # paragraph-random). Always print the realised row counts.
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))
    # why: .copy() so callers can assign slice labels or score columns onto
    # the results without triggering SettingWithCopyWarning or mutating `df`.
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def grouped_folds(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = SEED,
    group_col: str = "group_id",
    label_col: str = "label",
):
    """Yield stratified, group-disjoint cross-validation folds.

    Used for every hyper-parameter search and for the out-of-fold predictions
    that the stacking meta-learner is fitted on.

    Args:
        df: Schema-conformant paragraph frame.
        n_splits: Number of folds.
        seed: `random_state` for the splitter.
        group_col: Column holding the anti-leakage key.
        label_col: Column to stratify on. Must contain no nulls — it is cast
            with `.astype(int)`, which raises on <NA>.

    Returns:
        The generator from `StratifiedGroupKFold.split`, yielding
        (train_positions, test_positions) as POSITIONAL indices into `df`.
        Use `df.iloc[...]`, never `df.loc[...]`.

    Raises:
        ValueError: From scikit-learn, if a fold would end up with a single
            class, or from `.astype(int)` if `label_col` has nulls.
    """
    # why: StratifiedGroupKFold rather than GroupKFold or GroupShuffleSplit
    # because the positive class is scarce (34.2% on the test slice, lower in
    # places) and groups vary wildly in size — one long document can carry
    # dozens of paragraphs. Plain group splitting can hand a fold almost no
    # positives, and average precision computed on such a fold is not
    # comparable with the others. StratifiedGroupKFold keeps every group
    # inside one fold while approximately preserving the class proportions,
    # which the scikit-learn user guide names as the safer choice for grouped
    # data.
    # why: "approximately" is the catch — it is a greedy heuristic, so the
    # per-fold positive rate is not exact. Do not read fold-to-fold variation
    # as model instability without checking each fold's prevalence.
    # why: shuffle=True with an explicit random_state, because the paragraph
    # frame arrives in document order; unshuffled folds would correlate with
    # source and document type.
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    labels = df[label_col].astype(int)
    return cv.split(df, labels, groups=df[group_col])


def assert_disjoint(
    *frames: pd.DataFrame,
    group_col: str = "group_id",
    names: tuple[str, ...] | None = None,
) -> None:
    """Raise if any group appears in more than one frame.

    Call this immediately before fitting and immediately before scoring. It is
    cheap and it is the check that keeps the headline number meaningful.

    Args:
        *frames: Two or more paragraph frames, e.g. train, val_real and each
            test slice.
        group_col: Column holding the anti-leakage key.
        names: Labels for the frames, used in the error message. Defaults to
            frame_0, frame_1, ...

    Returns:
        None. The function's whole value is the exception it may raise.

    Raises:
        AssertionError: If any two frames share a group, naming both frames,
            the overlap size and up to five example group ids.
    """
    # why: raises AssertionError rather than ValueError so the failure reads
    # as a broken invariant rather than bad user input. Note the consequence:
    # `python -O` strips `assert` statements but NOT an explicit `raise
    # AssertionError`, so this check survives optimised runs. Do not "tidy"
    # it into a bare assert.
    # why: dropna() means a NULL group_id is silently exempt from this check.
    # That is safe only because `schema.validate` rejects null group_id
    # outright (DECISIONS.md F-3); if that guard is ever relaxed, this one
    # stops protecting anything.
    names = names or tuple(f"frame_{i}" for i in range(len(frames)))
    sets = [set(f[group_col].dropna()) for f in frames]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlap = sets[i] & sets[j]
            if overlap:
                # why: 5 is an error-message display cap, nothing more; the
                # full count is reported separately on the next line, so a
                # reader never mistakes "e.g. 5 groups" for the extent of the
                # overlap. sorted() so the sample is deterministic across runs
                # and two failures of the same cause look the same.
                sample = sorted(overlap)[:5]
                raise AssertionError(
                    f"{names[i]} and {names[j]} share {len(overlap)} group(s), "
                    f"e.g. {sample}. Splits must be group-disjoint."
                )


def near_duplicate_audit(
    train_texts: list[str],
    test_texts: list[str],
    *,
    threshold: float = 0.9,
    max_report: int = 50,
) -> pd.DataFrame:
    """Report test paragraphs that closely resemble a training paragraph.

    Group-disjoint splitting does not catch text that was copied between
    unrelated documents. This computes, for each test paragraph, its maximum
    TF-IDF cosine similarity against the training set.

    The threshold is a starting point for manual review, not a validated
    cut-off: anything above it should be read by a human before the test set
    is frozen, not deleted automatically.

    Args:
        train_texts: Training paragraphs.
        test_texts: Test paragraphs, in the order whose positions are
            reported.
        threshold: Minimum cosine similarity to report.
        max_report: Cap on returned rows.

    Returns:
        DataFrame with columns test_index (position in `test_texts`),
        max_similarity and nearest_train_index (position in `train_texts`),
        sorted by similarity descending, truncated to `max_report` rows.
        Empty if nothing crosses the threshold.

    Note:
        Has no caller in src/, scripts/ or tests/. It is a manual audit tool.
        The test set is already frozen at digest c7aa27d9b906, so running this
        now can only document the frozen set, never change it — the frozen
        test set is not to be regenerated.
    """
    # why: the vectoriser is fitted on train + test TOGETHER. That is correct
    # here and would be leakage anywhere else in the project: this function
    # measures text similarity between the two sides, which needs one shared
    # vocabulary and one shared IDF. It produces no features for any model.
    # Do not copy this `fit(train + test)` pattern into a modelling path.
    # why: min_df=1 keeps rare terms, which are exactly the ones that identify
    # a copied paragraph; the default of 1 is restated explicitly so nobody
    # "optimises" it upward and blinds the audit.
    # why: TF-IDF cosine rather than an embedding similarity or a shingle
    # hash, because it costs nothing on top of the existing dependency and the
    # target is near-verbatim copying, which lexical overlap catches best.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    vec = TfidfVectorizer(min_df=1, sublinear_tf=True).fit(train_texts + test_texts)
    train_m = vec.transform(train_texts)
    test_m = vec.transform(test_texts)

    best_sim = np.zeros(len(test_texts))
    best_idx = np.zeros(len(test_texts), dtype=int)
    # Chunked so a large training set does not materialise a dense matrix.
    # why: linear_kernel on L2-normalised TF-IDF rows IS cosine similarity, so
    # no separate normalisation step is needed — TfidfVectorizer's norm="l2"
    # default does it. If that default is ever changed, max_similarity stops
    # being a cosine and the 0.9 threshold stops meaning anything.
    # why: the chunk size of 256 is a memory knob only; the output is
    # identical at any value. 256 test rows x the full training set is a few
    # MB of float64 at this corpus size.
    for start in range(0, test_m.shape[0], 256):
        block = linear_kernel(test_m[start : start + 256], train_m)
        best_sim[start : start + block.shape[0]] = block.max(axis=1)
        best_idx[start : start + block.shape[0]] = block.argmax(axis=1)

    out = pd.DataFrame(
        {
            "test_index": np.arange(len(test_texts)),
            "max_similarity": best_sim,
            "nearest_train_index": best_idx,
        }
    )
    # why: 0.9 and 50 are review-budget numbers, not validated cut-offs — the
    # docstring says so, and both are stated here because they silently bound
    # what the audit can find. A pair at 0.89 is never shown, and if more than
    # 50 pairs cross 0.9 the tail is invisible: check `len(out[...])` before
    # concluding "only N near-duplicates".
    flagged = out[out["max_similarity"] >= threshold].sort_values(
        "max_similarity", ascending=False
    )
    return flagged.head(max_report)


def freeze_hash(df: pd.DataFrame, *, text_col: str = "text") -> str:
    """Return a stable hash of a frozen test set.

    Recorded in the report. If this value changes between the declaration and
    the final run, the test set was edited after being frozen and the result
    is not what it claims to be.

    Args:
        df: Paragraph frame. Needs `para_id` and `text_col`; nothing else is
            hashed.
        text_col: Column holding the text to hash. Pass "text_raw" to hash
            the pre-cleaning version.

    Returns:
        A 64-character hex SHA-256 digest.

    Raises:
        ValueError: From `zip(strict=True)` if the two columns differ in
            length.

    Note:
        Callers print `freeze_hash(block)[:16]`, and DECISIONS.md R-9 records
        the frozen test set as digest c7aa27d9b906 — a 12-character prefix.
        Compare prefixes, not full digests, against that entry.
    """
    # why: sorted by para_id, so the digest is invariant to row order. A
    # reordered frame is the same frozen test set and must not look like a
    # different one.
    # why: para_id is hashed alongside the text, not just the text, so
    # relabelling a paragraph's identity is detected even if the corpus text
    # is unchanged. Note what is NOT hashed: labels, slices and label_source.
    # The digest therefore proves the TEXT and IDs are untouched; it does not
    # prove the labels are. Re-adjudicating a label leaves this value equal.
    # why: tab and newline as separators. Both can occur inside a paragraph
    # after PDF extraction, so a crafted text could in principle shift a field
    # boundary. Acceptable for an integrity marker against accidental edits,
    # which is all this is; it is not a tamper-proof commitment.
    joined = "\n".join(
        f"{pid}\t{txt}"
        for pid, txt in sorted(
            zip(df["para_id"].astype(str), df[text_col].astype(str), strict=True)
        )
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
