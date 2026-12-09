"""Keyword rule baseline, plus the two trivial corner baselines.

Produces three fitted scikit-learn-shaped estimators — `KeywordRule`,
`AllPositive`, `AllNegative` — and the `FIXED_THRESHOLD_MODELS` /
`FIXED_THRESHOLD` pair that tells the evaluation harness which of them must
bypass threshold selection. Writes no artifact and reads no dataset: input is
a list of paragraph strings.

Called by `scripts/50_train_evaluate.py` and `scripts/55_training_mix.py`
(rows 0-1 of the results table), by `safedoc.eval.shortcuts.keyword_only` and
`marker_ablation` (which reuses `DEFAULT_KEYWORDS` as the mask list), and by
`scripts/60_demo.py`.

Two jobs. It is the cheap baseline every report should have, and it is a
shortcut diagnostic: if a bag of obvious words scores close to a trained
model, the trained model is probably reading markers rather than meaning.

An IBM study of internal documents that all contained an explicit
confidentiality cue phrase found that trusting the phrase alone gave 57%
precision, so this is expected to be weak. That is the point.

# why: the 57% figure is Park 2010, IBM RC25055 (957 internal documents, 59%
# truly confidential; trusting the cue phrase gives recall 100%, precision
# 57.16%) — see docs/research_notes/prior_work_and_datasets.md and the
# labelling guideline, which uses the same study to forbid deciding a label
# from a marker alone.
# why: measured on the frozen test set (digest c7aa27d9b906, DECISIONS.md
# R-9) the rule lands at recall 0.231, precision 0.731, AP 0.439 — the
# precision champion of the whole table, because it flags almost nothing. It
# is quoted in the report for exactly that reason, so this file's keyword list
# is load-bearing for a reported number and must not be edited casually.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

# Author-typed confidentiality markers. Matched case-insensitively, as whole
# words or whole phrases (see `KeywordRule._pattern`).
#
# why: this list is a deliberately WEAK baseline, not an attempt at a good
# model. It is the set of phrases a sender types in the body of a document
# ("CONFIDENTIAL -- do not forward"), which the build plan distinguishes from
# production stamps: stamps are stripped from `text` by the cleaning step,
# whereas author-typed markers are left in because a real user's documents
# contain them. The list therefore does double duty — the baseline here, and
# the mask list for the marker ablation in `safedoc.eval.shortcuts`, which
# reports the trained models' recall with these words blanked out. Changing
# the list changes both the baseline row and the ablation.
# why: no keyword is a category name from `config.CONFIDENTIAL_CATEGORIES`.
# The rule is meant to capture explicit "this is secret" wording only, so that
# a trained model beating it is evidence the model reads content; a list of
# topic words would blur that comparison.
# why: UNDOCUMENTED - the membership of this tuple is not traceable to any
# note in docs/. Park 2010 motivates "confidential" as a cue phrase, but no
# source in the repo says where "embargoed", "under embargo" or "off the
# record" came from, nor whether anything was dropped after inspecting the
# corpus. A reader needs to know whether this list was ever counted against
# the real exhibits or just written down once.
DEFAULT_KEYWORDS: tuple[str, ...] = (
    "confidential",
    "internal only",
    "internal use only",
    "do not distribute",
    "do not forward",
    "do not share",
    "proprietary",
    "nda",
    "non-disclosure",
    "privileged",
    "attorney-client",
    "trade secret",
    "not for distribution",
    "embargoed",
    "under embargo",
    "off the record",
)


class KeywordRule(ClassifierMixin, BaseEstimator):
    """Flag a paragraph if it contains any keyword.

    Implements the scikit-learn estimator interface so it drops into the same
    evaluation and significance-testing code as the trained models. It has no
    parameters to fit; `fit` only records the classes.
    """

    def __init__(self, keywords: tuple[str, ...] = DEFAULT_KEYWORDS):
        """Store the keyword list.

        Args:
            keywords: Phrases to match, lower-case. Defaults to
                `DEFAULT_KEYWORDS`.
        """
        # why: assigned unvalidated and unmodified, which scikit-learn's
        # estimator contract requires of __init__ — `get_params`/`clone` and
        # the significance-testing code that re-clones estimators both break
        # if a constructor transforms its arguments.
        self.keywords = keywords

    def _pattern(self) -> re.Pattern[str]:
        """Compile the keyword list into one case-insensitive alternation.

        Returns:
            A pattern matching any keyword as a whole word or whole phrase.
        """
        alternatives = "|".join(re.escape(k) for k in self.keywords)
        # why: the lookarounds stop substring hits — without them "nda" fires
        # on "agenda" and "Rwanda", which on exhibit text is a steady stream
        # of false positives. `re.escape` is needed because keywords contain
        # "-" and "."-free but regex-meaningful characters; it also means a
        # keyword can never be written as a regex.
        return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)

    def fit(self, X, y=None):
        """Record the class labels and compile the pattern. Learns nothing.

        Args:
            X: Paragraph texts. Length and content are both ignored.
            y: Ignored; accepted so the rule can be dropped into the same
                `fit(X, y)` call sites as the trained models.

        Returns:
            self, with `classes_` and `pattern_` set.
        """
        # why: `classes_` is hard-coded to [0, 1] rather than taken from `y`
        # because the rule must keep the same column order in
        # `predict_proba` even when fitted on an empty or single-class list —
        # scripts/60_demo.py calls `KeywordRule().fit([])`.
        self.classes_ = np.array([0, 1])
        self.pattern_ = self._pattern()
        return self

    def decision_function(self, X) -> np.ndarray:
        """Number of distinct keywords matched, as a crude score.

        A count rather than a boolean so the rule has a usable
        precision-recall curve instead of a single point.

        Args:
            X: Iterable of paragraph texts; each element is `str()`-ed, so a
                pandas Series or a list of non-strings is tolerated.

        Returns:
            float array of shape (len(X),): the number of DISTINCT keywords
            present in each paragraph, counted case-insensitively, so three
            repeats of "confidential" score 1.
        """
        # why: falls back to compiling on the fly so the method works on an
        # unfitted instance. `getattr(..., None) or ...` and not a plain
        # getattr default: an unfitted clone has no attribute at all, and
        # `safedoc.eval.shortcuts.keyword_only` calls `decision_function`
        # straight after `fit`, but the demo path does not always fit first.
        pattern = getattr(self, "pattern_", None) or self._pattern()
        return np.array(
            [len({m.group(0).lower() for m in pattern.finditer(str(t))}) for t in X],
            dtype=float,
        )

    def predict_proba(self, X) -> np.ndarray:
        """Map the match count to [0, 1] so it can share the metric code.

        Saturating at three matches: beyond that, more keywords say little.

        Args:
            X: Iterable of paragraph texts.

        Returns:
            Array of shape (len(X), 2), columns ordered [P(not confidential),
            P(confidential)] to match `classes_`.

        Note:
            These are not calibrated probabilities, and -- unlike the trained
            arms -- the reported operating point is NOT from RCPS. It is the
            hand-set `ANY_MARKER_THRESHOLD`, meaning "at least one marker
            present". See that constant for why calibrating this rule would
            collapse it into `AllPositive`. (This note claimed RCPS until
            2026-12-09; the harness never did that.)
        """
        counts = self.decision_function(X)
        # why: dividing by 3 and clipping is monotone in the count only up to
        # 3, so it is NOT a harmless rescaling: every paragraph with 3 or more
        # distinct markers collapses to the same score of 1.0 and becomes a
        # tie. Ties at the top of the ranking are where average precision is
        # most sensitive, so the saturation point feeds the reported AP of
        # 0.439 (DECISIONS.md R-9), not just the shape of the curve.
        # why: UNDOCUMENTED - nothing in docs/ records where 3 came from, or
        # whether 2 or 5 was tried. A reader needs to know whether this was
        # chosen on validation data (which would make it a fitted parameter
        # reported as a fixed rule) or just picked.
        p = np.clip(counts / 3.0, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        """Hard predictions at the "any marker at all" operating point.

        Args:
            X: Iterable of paragraph texts.

        Returns:
            int array of 0/1, one per paragraph.

        Note:
            This is a different, fixed operating point from the one the report
            uses. `scripts/50_train_evaluate.py` thresholds `predict_proba`
            instead, so a number obtained from `predict` will not match the
            results table. Kept because scikit-learn's `ClassifierMixin`
            scoring helpers call it.
        """
        return (self.decision_function(X) > 0).astype(int)


#: Models whose operating point is fixed by definition and must never be
#: passed through threshold selection.
#:
#: Calibrating a constant predictor is meaningless and actively misleading:
#: AllNegative emits a score of 0 for every paragraph, so a threshold search
#: that falls back to the minimum candidate produces `0 >= 0`, which flags
#: everything and reports recall 1.000 for the model that predicts nothing.
FIXED_THRESHOLD_MODELS = ("all-positive", "all-negative")

# why: 0.5 is not a tuned value and not the usual "default" threshold. It is
# the midpoint of the only two scores the constant predictors can emit —
# AllPositive returns exactly 1.0 and AllNegative exactly 0.0 — so any value
# strictly inside (0, 1) would give identical predictions. Written as 0.5 for
# readability; do not treat it as an operating point that could be tuned.
FIXED_THRESHOLD = 0.5

# why: KeywordRule's operating point is HAND-SET and deliberately NOT
# calibrated, which is the opposite of what this comment said until
# 2026-12-09. The old text claimed the rule "goes through the same RCPS
# threshold selection on real validation paragraphs as the trained arms"; the
# harness never did that, and the claim was false in a way that mattered.
#
# why: it is hand-set because RCPS cannot be applied to this rule without
# destroying it. The rule matches 3.4% of validation paragraphs, so its
# maximum achievable recall there is 0.208 against an RCPS target of 0.90.
# Asked for 0.90, `rcps_threshold` takes its documented fall-back, returns
# tau = 0.0, and the rule flags every paragraph -- becoming a bit-for-bit
# duplicate of AllPositive (recall 1.000, precision 0.342). Calibrating it
# does not make it a better baseline; it deletes it as a baseline.
#
# why: the declared operating point is "ANY MARKER PRESENT", which is what a
# keyword rule IS -- the thing a user would actually do. Scores are hit counts
# divided by SATURATION (3.0) and clipped, so the smallest non-zero score is
# 1/3; any sentinel strictly inside (0, 1/3) selects "at least one marker".
#
# Consequence for the report, and it must be stated: the keyword row's
# operating point is chosen by hand while every trained arm's is calibrated,
# so an F2 comparison between them carries that difference inside it. The
# threshold-free comparison (average precision) is the one that does not.
ANY_MARKER_THRESHOLD = 0.0001


class AllPositive(ClassifierMixin, BaseEstimator):
    """Flag every paragraph. A trivial baseline that must be reported.

    This is not a joke row. In one of the closest published studies to this
    task — paragraph-level deliberative-process classification — the
    all-positive baseline reached F1 79.3 and beat every trained classifier in
    the table. That happens because F1 and F2 reward recall, and recall is 1.0
    by construction here.

    If a trained model does not clearly beat this row, the project has not
    demonstrated anything, and a report that omits the row while claiming a
    high F2 is indefensible. It costs nothing to compute, so it is always in
    the results table, alongside the slice prevalence that determines its
    precision.
    """

    # why: the F1 79.3 claim is Baron, Sayed & Oard's Table 10 (deliberative-
    # process paragraphs, trivially non-exempt paragraphs excluded), where the
    # All-1s row beats every trained classifier — see
    # docs/research_notes/SafeDocument execution risk triage/
    # scope_triage_effect_sizes.md, which also records the full range (F1 38.7
    # to 79.3 depending on condition and prevalence).
    # why: on this project's frozen test set the row sits at recall 1.000,
    # precision 0.342 — equal to the slice prevalence by construction
    # (DECISIONS.md R-9, digest c7aa27d9b906). Its precision is therefore a
    # restatement of the slice's positive rate and must be read as such.

    def fit(self, X, y=None):
        """Record the class labels. Learns nothing.

        Args:
            X: Ignored.
            y: Ignored.

        Returns:
            self, with `classes_` set to [0, 1].
        """
        # why: fixed [0, 1] rather than np.unique(y) so the probability
        # columns keep their meaning even when fitted on an all-negative
        # training slice.
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return P(confidential) = 1 for every paragraph.

        Args:
            X: Iterable of paragraph texts; only its length is used.

        Returns:
            Array of shape (len(X), 2) whose rows are exactly [0.0, 1.0].

        Note:
            The scores are degenerate, which is why this model is listed in
            `FIXED_THRESHOLD_MODELS` and never passed to threshold selection.
        """
        n = len(X)
        return np.column_stack([np.zeros(n), np.ones(n)])

    def predict(self, X) -> np.ndarray:
        """Flag everything.

        Args:
            X: Iterable of paragraph texts; only its length is used.

        Returns:
            int array of ones, one per paragraph.
        """
        return np.ones(len(X), dtype=int)


class AllNegative(ClassifierMixin, BaseEstimator):
    """Flag nothing. The other trivial corner, reported for completeness.

    Its accuracy equals one minus the prevalence, which is how a reader sees
    at a glance that accuracy is the wrong metric for this problem.
    """

    # why: on the frozen test slice that is accuracy 0.658 with recall 0.000 —
    # the single clearest demonstration available that the 34.2% prevalence
    # (DECISIONS.md R-9) makes accuracy uninformative here.

    def fit(self, X, y=None):
        """Record the class labels. Learns nothing.

        Args:
            X: Ignored.
            y: Ignored.

        Returns:
            self, with `classes_` set to [0, 1].
        """
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return P(confidential) = 0 for every paragraph.

        Args:
            X: Iterable of paragraph texts; only its length is used.

        Returns:
            Array of shape (len(X), 2) whose rows are exactly [1.0, 0.0].

        Note:
            Listed in `FIXED_THRESHOLD_MODELS`. Threshold selection on this
            model is the specific failure mode the comment on that constant
            describes: a scan that falls back to its minimum candidate tests
            `0 >= 0` and reports recall 1.000 for a model that flags nothing.
        """
        n = len(X)
        return np.column_stack([np.ones(n), np.zeros(n)])

    def predict(self, X) -> np.ndarray:
        """Flag nothing.

        Args:
            X: Iterable of paragraph texts; only its length is used.

        Returns:
            int array of zeros, one per paragraph.
        """
        return np.zeros(len(X), dtype=int)
