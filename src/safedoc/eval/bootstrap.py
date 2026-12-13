"""Document-level resampling.

Paragraphs are not independent. They cluster inside a few dozen documents, and
treating them as independent understates the uncertainty badly: on one
reading-comprehension evaluation of language models, ignoring passage-level
clustering understated standard errors by a factor of three.

A simulation run for this project's planning, at its actual shape of data (50
documents of 5-25 paragraphs), found nominal 95% Wilson intervals covering the
truth about 75% of the time, against about 93% for a document-level bootstrap
that was roughly 1.6 times as wide. The headline interval therefore comes from
the document bootstrap; the Wilson interval is reported beside it as the
independence reference, clearly labelled.

What this module produces
-------------------------
Nothing on disk. Every function returns a plain ``dict`` or ``float``; the
caller is what writes a table. The intervals in
``results/tables/headline_results.{csv,md}`` and
``results/tables/training_mix_intervals.{csv,md}`` are built from
``document_bootstrap`` output.

What it reads
-------------
No files. ``document_bootstrap`` takes a schema-conformant DataFrame already in
memory and needs three columns: the document key (``doc_id`` by default), and
whatever columns the statistic you pass in reads. The ``make_*`` factories here
all read ``label`` (0/1) and ``score`` (float, higher = more confidential).

Who calls it
------------
* ``scripts/50_train_evaluate.py`` -- headline intervals (``n_resamples=2000``).
* ``scripts/55_training_mix.py`` -- the training-mix intervals
  (``n_resamples=5000``).
* ``safedoc.eval.metrics.category_intervals`` and
  ``safedoc.eval.metrics.rcps_threshold`` -- per-category intervals and the
  RCPS lower bound.
* ``safedoc.labeling.agreement.agreement_report`` -- the interval on Cohen's
  kappa, which clusters for the same reason.
* ``safedoc.eval.significance.minimum_detectable_difference`` -- calls
  ``wilson_interval`` only.
* ``tests/test_eval_statistics.py``.

Decisions baked in that a reader would otherwise have to guess
--------------------------------------------------------------
* **Percentile**, not BCa or basic. Hesterberg warns that percentile intervals
  run narrow at small samples, so this is the optimistic end of the available
  methods; it was chosen because BCa's jackknife would have to be
  leave-one-document-out to be correct here, and that was not written.
  # why: UNDOCUMENTED - was BCa considered and rejected for the cluster case,
  # or simply not reached? The research note says both methods ran in the
  # sandbox (evaluation_and_statistics.md, "Using scipy.stats.bootstrap for
  # clusters"), so the choice looks deliberate but no decision records it.
* **Documents are drawn with replacement, all of them, in one pool.** The
  research note's advice to resample *within slice* for any pooled number is
  not implemented: callers hand this function one slice at a time instead,
  which satisfies the same requirement by construction. Pass it a
  multi-slice frame and the interval is wrong.
* **A resample that makes the statistic undefined is dropped, not treated as
  0.** See ``document_bootstrap``'s ``n_valid``.
* ``seed=441`` on every entry point, mirroring ``safedoc.config.SEED``.
  # why: written as a literal rather than imported from config, so changing
  # config.SEED does NOT change these defaults. Any re-run that wants to match
  # a published interval must pass the seed the table was made with.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import binomtest

N_RESAMPLES = 10_000
"""Hesterberg's routine-use figure, and one more than SciPy's default.

Hesterberg (The American Statistician 69(4):371-386, 2015) recommends 10^4
resamples for routine use, calls 1,000 adequate only for rough work, and puts
the figure needed for a p-value within 10% of its true value at about 15,000.
The governing principle is that two analysts must not get visibly different
answers from Monte Carlo noise alone. Recorded as decision F-4 in
``docs/DECISIONS.md``.

# why: this default is NOT what produced the reported tables. Every production
# caller overrides it downwards for runtime -- scripts/50_train_evaluate.py
# passes 2000, scripts/55_training_mix.py passes 5000, and rcps_threshold
# defaults to 2000 because it bootstraps once per candidate threshold. The
# SUPERSEDED: the R-9 headline table was a 5,000-resample interval until
# document_bootstrap was rewritten to resample row indices rather than rebuild
# a frame per draw (10,000 resamples in 2.6s, verified identical at a fixed
# seed). 55_training_mix.py now passes N_RESAMPLES, so the headline intervals
# are 10,000-resample intervals. Quote the caller's number, never this one.
"""


def wilson_interval(successes: int, total: int, *, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval. The independence reference, not the headline.

    Wilson rather than Wald: the plain Wald interval behaves erratically at
    these sample sizes. (Note that statsmodels' ``proportion_confint``
    defaults to Wald, which is why this goes through SciPy explicitly.)

    Args:
        successes: Count of events, e.g. true positives. Cast to ``int``.
        total: Count of trials, e.g. all positives. Cast to ``int``.
        confidence: Two-sided coverage. 0.95 for a reported interval; callers
            pass 0.90 to read a one-sided 95% lower bound off ``low``.

    Returns:
        ``(low, high)``. ``(nan, nan)`` when ``total == 0`` -- an empty slice
        bounds nothing, and returning ``(0, 1)`` would read as a measurement.

    Raises:
        ValueError: from ``binomtest`` if ``successes > total``.
    """
    # why: no clustering correction here, by design. This is the labelled
    # "what if paragraphs were independent" reference that the document
    # bootstrap is reported against (F-4). Callers that want a clustered
    # binomial bound pass an ALREADY-SHRUNK effective n -- that is what
    # significance.minimum_detectable_difference does.
    if total == 0:
        return (float("nan"), float("nan"))
    ci = binomtest(int(successes), int(total)).proportion_ci(
        confidence_level=confidence, method="wilson"
    )
    return (float(ci.low), float(ci.high))


def document_bootstrap(
    df: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    doc_col: str = "doc_id",
    n_resamples: int = N_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 441,
) -> dict:
    """Percentile bootstrap that resamples whole documents, not paragraphs.

    Each resample draws documents with replacement and keeps every paragraph of
    a drawn document together, so the within-document correlation survives into
    the interval.

    Returns the point estimate, the interval, and the number of resamples that
    produced a defined statistic (a resample can contain no positives, which
    makes recall undefined; those are dropped and counted).

    Args:
        df: Rows to resample. Must carry `doc_col`, plus whatever columns
            `statistic` reads. Pass ONE slice: documents are pooled, not
            stratified, so a multi-slice frame produces a meaningless
            interval.
        statistic: Takes a DataFrame of the same shape and returns a float.
            May return ``nan`` or ``None`` when undefined; see `n_valid`.
            Must not mutate the frame it is given.
        doc_col: The cluster key. ``doc_id`` is the right unit here;
            ``group_id`` is the anti-leakage key for splitting and is a
            different thing.
        n_resamples: Draws. See `N_RESAMPLES` on why the default is not what
            the reported tables used.
        confidence: Two-sided coverage of the percentile interval.
        seed: Fixed so a re-run reproduces the published interval exactly.

    Returns:
        A dict with ``point``, ``low``, ``high``, ``n_valid`` (resamples that
        gave a finite statistic) and ``n_documents``. It also carries ``se``,
        the standard deviation of the draws -- **but only when at least one
        draw was valid**. On the all-undefined path the ``se`` key is absent,
        so read it with ``.get("se")``.

    Raises:
        KeyError: if `doc_col` is missing.
    """
    # why: n_valid is a diagnostic, not noise. A recall interval built from
    # 9,000 of 10,000 draws means a tenth of the resamples contained no
    # positive paragraph at all, which says the slice is too thin for the
    # interval to be taken at face value. Check it before quoting an interval.
    rng = np.random.default_rng(seed)
    docs = df[doc_col].unique()
    n_docs = len(docs)

    # Resample by row INDEX, not by concatenating frames. The obvious
    # implementation rebuilds a DataFrame on every draw, and at 10,000 draws
    # over a few hundred documents that dominates the entire evaluation --
    # measured at minutes per metric, and there are dozens of metrics. Taking
    # one positional slice instead is the same computation without the
    # per-draw allocation.
    # why: reset_index returns a new frame, so rebinding `df` here leaves the
    # caller's frame untouched. It is required, not cosmetic: `df.take` below
    # is POSITIONAL, and the frames handed in are usually boolean-masked
    # subsets whose index has holes.
    df = df.reset_index(drop=True)
    positions = {d: g.to_numpy() for d, g in df.groupby(doc_col).groups.items()}
    # why: groupby sorts its keys while `docs` is in order of first appearance,
    # so the two orderings differ. `index_of` is the bridge: rng.integers draws
    # into `docs`, and this maps that back to the right block. Dropping the
    # indirection and indexing `blocks` directly would silently resample the
    # wrong documents -- same count, same shape, wrong answer.
    doc_order = list(positions)
    index_of = {d: i for i, d in enumerate(doc_order)}
    blocks = [positions[d] for d in doc_order]

    # why: the point estimate is computed on the data, NOT as the mean of the
    # draws. A percentile bootstrap interval is allowed to sit off-centre from
    # the point estimate, and averaging the draws instead would quietly
    # introduce the bootstrap's own bias into the headline number.
    point = statistic(df)
    draws: list[float] = []
    for _ in range(n_resamples):
        # why: each resample draws n_docs documents, matching the observed
        # document count. Hesterberg's rule is to resample the way the sample
        # was drawn; the sample is a set of documents, so the draw size is the
        # document count and never the paragraph count.
        chosen = rng.integers(0, n_docs, size=n_docs)
        take = np.concatenate([blocks[index_of[docs[i]]] for i in chosen])
        value = statistic(df.take(take))
        if value is not None and np.isfinite(value):
            draws.append(float(value))

    if not draws:
        return {"point": point, "low": float("nan"), "high": float("nan"),
                "n_valid": 0, "n_documents": int(n_docs)}

    alpha = (1 - confidence) / 2
    low, high = np.percentile(draws, [100 * alpha, 100 * (1 - alpha)])
    return {
        "point": float(point),
        "low": float(low),
        "high": float(high),
        "n_valid": len(draws),
        "n_documents": int(n_docs),
        "se": float(np.std(draws, ddof=1)),
    }


# --- Statistics to pass in ---------------------------------------------------
#
# Each factory closes over the threshold and returns a function of one
# DataFrame, which is the contract `document_bootstrap` expects.
#
# why: the threshold is captured at factory time rather than re-read from the
# frame on every draw. That is what keeps the operating point FROZEN across all
# 10,000 resamples. A statistic that re-derived its own threshold per draw
# would be bootstrapping the threshold-selection step too, and the resulting
# interval would answer a different question from the reported one (F-5: the
# threshold is fixed on validation data and then applied, never re-chosen).


def make_recall(threshold: float) -> Callable[[pd.DataFrame], float]:
    """Build a recall statistic at a fixed threshold.

    Args:
        threshold: Score at or above which a paragraph counts as flagged.

    Returns:
        A function of a DataFrame with ``label`` and ``score`` columns,
        returning recall, or ``nan`` when the frame holds no positives.
    """

    def recall(d: pd.DataFrame) -> float:
        """Recall on `d`, or ``nan`` if it has no positive paragraphs."""
        pos = d["label"].astype(int) == 1
        n_pos = int(pos.sum())
        if n_pos == 0:
            return float("nan")
        return float(((d["score"] >= threshold) & pos).sum() / n_pos)
    return recall


def make_precision(threshold: float) -> Callable[[pd.DataFrame], float]:
    """Build a precision statistic at a fixed threshold.

    Args:
        threshold: Score at or above which a paragraph counts as flagged.

    Returns:
        A function of a DataFrame with ``label`` and ``score`` columns,
        returning precision, or ``nan`` when nothing was flagged.

    # why: ``nan`` rather than 0.0 for an empty flag set. Both conventions
    # exist -- scikit-learn's ``zero_division`` default would say 0.0 -- but a
    # resample where the model flagged nothing carries no information about
    # precision, and scoring it 0.0 would drag the lower bound down with
    # draws that measured nothing. document_bootstrap drops them and counts
    # them in n_valid instead.
    """

    def precision(d: pd.DataFrame) -> float:
        """Precision on `d`, or ``nan`` if nothing was flagged."""
        flagged = d["score"] >= threshold
        n_flagged = int(flagged.sum())
        if n_flagged == 0:
            return float("nan")
        return float((flagged & (d["label"].astype(int) == 1)).sum() / n_flagged)
    return precision


def make_fbeta(threshold: float, beta: float = 2.0) -> Callable[[pd.DataFrame], float]:
    """Build an F-beta statistic at a fixed threshold.

    Args:
        threshold: Score at or above which a paragraph counts as flagged.
        beta: Weight on recall. 2.0 is the project's summary metric and the
            one metric in the pre-declared comparisons (F-4); F2 weights
            recall four times precision, which matches a recall-first task
            where a missed confidential paragraph is the expensive error.

    Returns:
        A function of a DataFrame returning F-beta, or ``nan`` if either
        component is undefined on that frame.
    """
    # why: imported inside the function, not at module scope. metrics.py
    # imports bootstrap (category_intervals, rcps_threshold), so a top-level
    # import here would close a circular-import loop at interpreter start.
    from safedoc.eval.metrics import fbeta

    r_fn, p_fn = make_recall(threshold), make_precision(threshold)

    def score(d: pd.DataFrame) -> float:
        """F-beta on `d`, or ``nan`` if recall or precision is undefined."""
        r, p = r_fn(d), p_fn(d)
        if not (np.isfinite(r) and np.isfinite(p)):
            return float("nan")
        return fbeta(p, r, beta=beta)
    return score


def make_false_positive_rate(threshold: float) -> Callable[[pd.DataFrame], float]:
    """Build a false-alarm-rate statistic at a fixed threshold.

    Args:
        threshold: Score at or above which a paragraph counts as flagged.

    Returns:
        A function of a DataFrame returning FP / (FP + TN), or ``nan`` when
        the frame holds no negatives.

    # why: this is the one rate in the module that does NOT move with class
    # prevalence, so unlike precision it is comparable across the slices. It
    # is the metric for the all-negative public slice, where recall and
    # precision are both undefined.
    """

    def fpr(d: pd.DataFrame) -> float:
        """False-positive rate on `d`, or ``nan`` if it has no negatives."""
        neg = d["label"].astype(int) == 0
        n_neg = int(neg.sum())
        if n_neg == 0:
            return float("nan")
        return float(((d["score"] >= threshold) & neg).sum() / n_neg)
    return fpr


def make_average_precision() -> Callable[[pd.DataFrame], float]:
    """Build a threshold-free average-precision statistic.

    Takes no threshold: AP integrates over all of them, which is why it is the
    number quoted when two models' scores are on different scales.

    Returns:
        A function of a DataFrame returning average precision, or ``nan`` when
        the frame is single-class.

    # why: the explicit ``nunique() < 2`` guard looks redundant but is
    # load-bearing. On scikit-learn 1.9.1 average_precision_score returns 0.0
    # on an all-negative frame instead of raising, and 0.0 is a legitimate AP
    # value, so without this guard a document resample that happened to draw
    # only negative documents would enter the percentile calculation as a real
    # zero and drag the lower bound to the floor.
    #
    # why: a random scorer's AP equals the positive fraction, so AP is not
    # comparable across slices with different prevalence (see metrics.py).
    """
    from sklearn.metrics import average_precision_score

    def ap(d: pd.DataFrame) -> float:
        """Average precision on `d`, or ``nan`` if it is single-class."""
        y = d["label"].astype(int)
        if y.nunique() < 2:
            return float("nan")
        return float(average_precision_score(y, d["score"]))
    return ap


def rule_of_three_upper_bound(n: int) -> float:
    """Upper bound on a rate when zero events were observed in `n` trials.

    Zero false alarms in 300 all-negative paragraphs does not mean the rate is
    zero; it bounds it at about 1%. Worth printing beside any clean public
    slice so the result is not over-read.

    Args:
        n: Number of trials observed with zero events, e.g. the count of
            negative paragraphs on the public slice.

    Returns:
        The approximate 95% upper bound on the event rate, or ``nan`` for
        ``n <= 0``.
    """
    # why: 3.0 is the numerator of the "rule of three" -- with no events in n
    # independent trials, 0 to 3/n is an approximate 95% interval for the rate
    # (Hanley & Lippman-Hand 1983; good for n above about 30). It is not a
    # tunable constant.
    #
    # why: "independent trials" is the catch, and this project's paragraphs are
    # not independent. The bound is therefore OPTIMISTIC on a clustered slice,
    # in the same direction as the Wilson interval and for the same reason. It
    # is reported as the loosest honest statement available when the count is
    # exactly zero and a bootstrap has no variation to resample.
    return 3.0 / n if n > 0 else float("nan")


def nested_cluster_bootstrap(
    df: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    outer_col: str,
    inner_col: str,
    n_resamples: int = N_RESAMPLES,
    confidence: float = 0.95,
    seed: int = 441,
) -> dict:
    """Two-stage percentile bootstrap: resample outer clusters, then inner ones.

    Draws `n_outer` outer clusters with replacement and then, within each one
    drawn, redraws its own inner clusters with replacement, keeping every row
    of a drawn inner cluster together.

    Args:
        df: Rows to resample. Must carry `outer_col` and `inner_col`, plus
            whatever columns `statistic` reads. Pass ONE slice.
        statistic: Takes a DataFrame of the same shape, returns a float. May
            return ``nan`` or None when undefined; such draws are dropped and
            counted. Must not mutate the frame it is given.
        outer_col: The upper cluster key (e.g. ``company_id``).
        inner_col: The lower cluster key nested inside it (e.g. ``doc_id``).
        n_resamples: Draws.
        confidence: Two-sided coverage of the percentile interval.
        seed: Fixed so a re-run reproduces the published interval exactly.

    Returns:
        ``point``, ``low``, ``high``, ``n_valid``, ``n_outer``, ``n_inner``,
        and ``se`` when at least one draw was valid.

    Raises:
        KeyError: if `outer_col` or `inner_col` is missing.
    """
    # why: this exists because NEITHER single-level choice is right for the
    # EDGAR slice, and picking either one is wrong in a direction that
    # matters. That slice is 12 companies x 3 sections (Items 1, 1A and 7) of
    # one 10-K each. Clustering on the SECTION treats three parts of one
    # filing as independent. Clustering on the COMPANY is worse than it looks:
    # because a company block always contains all three section types, every
    # draw reproduces the full section mix and the interval gets NARROWER than
    # the section-level one -- measured at 0.80x its width, which would mean
    # publishing a tighter headline interval after an audit asked for a more
    # conservative one.
    # why: the variance lives at the SECTION level, which is why. Section type
    # drives the flag rate (the served arm flags 0.512 of Item 7, 0.391 of
    # Item 1A, 0.214 of Item 1), so between-section variance is 0.097 of the
    # total against 0.021 between companies. Only a two-stage draw lets a
    # resample be mostly MD&A while still treating companies as the
    # independent units. Measured at 1.18x the section-level width.
    # why: those three rates are DATED 2026-12-10, pre-R-39, and are kept at
    # their measured values on purpose -- they are the evidence that MOTIVATED
    # the two-stage draw, not a description of the current run. A figure that
    # motivated a change is not superseded by it. The served arm's live EDGAR
    # flag rate is 0.349 (`false_alarm_public.csv` at 593e31d); the section
    # ordering it rests on has not been re-measured, so do not quote these
    # three as current, and re-measure before using them for anything new.
    # why: percentile-bootstrap coverage is poor at 12 or 36 clusters whatever
    # the estimator, so this buys the right point of comparison, not
    # precision. Quote it with that caveat attached.
    #
    # why: AND THE RATIONALE ABOVE DEFENDS THIS CHOICE ON THE WRONG GROUNDS.
    # Added 2026-12-11 after an external review simulated the design the
    # comment describes. The three items are FIXED BY PROTOCOL, not sampled:
    # the stage-2 sampling fraction is 3 of 3, so resampling sections within a
    # drawn company injects section-mix variance that no repetition of the
    # actual data collection would produce, and there is no finite-population
    # correction to remove it. Under simulation, bootstrap SE over true
    # sampling SD came out at 1.45 for this two-stage draw (percentile coverage
    # 0.992) against 0.92 for a one-stage company draw (coverage 0.875). So the
    # company-level interval is not suspiciously narrow because it reproduces
    # the section mix -- it is narrow because the section mix is not random.
    # Rejecting it FOR BEING NARROWER, as the first why-block above does, is
    # choosing an estimator by the width of its answer.
    #
    # why: kept anyway, and deliberately. The intervals this produces are
    # roughly 1.45x the design-based width and over-cover rather than
    # under-cover, which is a defensible thing to publish the night before a
    # deadline; switching would move every EDGAR interval in
    # false_alarm_public and false_alarm_matched_recall for no gain in
    # correctness of the point estimates, which are untouched either way. What
    # changes is the claim: these are conservative two-stage intervals that
    # treat each filing's three items as a sample from that company's filing,
    # the design-based company-level interval is about 1.5x narrower, and at 12
    # clusters NEITHER choice is nominal 95%. Say that rather than that this
    # one is the conservative answer an audit asked for.
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)

    # Positions of every row, grouped inner-cluster by inner-cluster, and the
    # inner clusters grouped under their outer cluster.
    inner_positions = {k: g.to_numpy()
                       for k, g in df.groupby(inner_col).groups.items()}
    outer_to_inner: dict = {}
    for inner, outer in df.groupby(inner_col)[outer_col].first().items():
        outer_to_inner.setdefault(outer, []).append(inner_positions[inner])
    outers = list(outer_to_inner)
    n_outer = len(outers)

    point = statistic(df)
    draws: list[float] = []
    for _ in range(n_resamples):
        chosen_outer = rng.integers(0, n_outer, size=n_outer)
        take_blocks = []
        for oi in chosen_outer:
            inners = outer_to_inner[outers[oi]]
            # why: the inner draw size is that outer cluster's OWN inner
            # count, not a global constant. Companies may contribute
            # different numbers of sections, and resampling the way the
            # sample was drawn means preserving each one's size.
            picks = rng.integers(0, len(inners), size=len(inners))
            take_blocks.extend(inners[p] for p in picks)
        value = statistic(df.take(np.concatenate(take_blocks)))
        if value is not None and np.isfinite(value):
            draws.append(float(value))

    n_inner = int(df[inner_col].nunique())
    if not draws:
        return {"point": point, "low": float("nan"), "high": float("nan"),
                "n_valid": 0, "n_outer": int(n_outer), "n_inner": n_inner}

    alpha = (1 - confidence) / 2
    low, high = np.percentile(draws, [100 * alpha, 100 * (1 - alpha)])
    return {"point": float(point), "low": float(low), "high": float(high),
            "n_valid": len(draws), "n_outer": int(n_outer),
            "n_inner": n_inner, "se": float(np.std(draws, ddof=1))}
