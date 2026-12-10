"""Diagnostics for the ways this project could produce a meaningless number.

The structural problem is that source predicts label. Every EDGAR paragraph is
negative; positives exist only in synthetic and internal documents. A model can
therefore score well by learning "sounds internal" or "sounds LLM-written"
rather than anything about confidentiality, and the all-negative public slice
rewards exactly that.

Worse, three confounds all point the same way across our train/test boundary:
text quality (OCR-noisy exhibits versus clean EDGAR text), industry and era
(consulting and pharma in training, tech in test), and label provenance
(generator and LLM labels in training, adjudicated human labels in test). A
single headline number cannot say which of the four things it measured.

These probes are cheap and most must be run BEFORE the test set is frozen,
while the slice design can still be changed. A strong crippled baseline proves
a problem; a weak one proves nothing, because artifacts can hide in feature
combinations.

What this module produces
-------------------------
Dicts and DataFrames. Through ``scripts/56_shortcut_battery.py``:

    results/tables/shortcut_battery.{csv,md}   one row per probe (run_battery)
    results/tables/marker_ablation.{csv,md}    marker_ablation
    results/logs/shortcut_battery.json         provenance for both

What it reads
-------------
A DataFrame with ``text``, ``label``, ``group_id`` and (for
``source_probe``) ``source``; ``text_quality_by_slice`` also needs ``slice``.
The calling script reads ``data/processed/paragraphs_exhibits.parquet``,
``paragraphs_ucsf.parquet`` and ``synthetic_train.parquet``.

Who calls it
------------
``scripts/56_shortcut_battery.py`` only. Nothing in ``src/`` imports it.

Decisions baked in
------------------
* **Run on ``val_real``, never on the frozen test slice.** The probes are
  actionable only while the slice design can still change, and
  ``length_only`` and ``label_shuffle_control`` both refit on the rows they
  score. The test slice is frozen at digest ``c7aa27d9b906`` (R-9).
* **Every probe that fits a model fits it under group-disjoint folds**
  (``models.splits.grouped_folds`` on ``group_id``), so a probe cannot score
  well by memorising a document it also tests on.
* **Diagnostic only.** Nothing here filters or reweights the training set; see
  ``source_probe``.
* **Measured, not assumed.** The OCR patterns below were counted on 51,091
  tokens of real exhibit text, which changed which features the proxy uses.

# why: these probes are a false-negative risk, not a false-positive one. They
# can show that a shortcut EXISTS; a clean result does not show that none
# does, because an artifact can live in a feature combination no single
# crippled baseline exposes. Report a clean battery as "these specific
# shortcuts were tested for and not found", never as "no shortcut".
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from safedoc.config import SEED
from safedoc.models.splits import grouped_folds
from safedoc.text.clean import strip_redaction_placeholders

# --- Text quality ------------------------------------------------------------

# Patterns measured on 51,091 tokens of real extracted exhibit text, not
# assumed. An earlier version of this module looked for "Windovvs" and
# "goog1e" on the strength of a single reported sample; those forms occur 1
# and 3 times respectively in the corpus, while spurious intra-word spaces
# occur 561 times and digits inside alphabetic words 96 times. Measuring first
# changed which features this proxy is built on.
_DIGIT_IN_WORD = re.compile(r"\b[A-Za-z]+[0-9][A-Za-z]+\b")
# why: this pattern fires on ordinary English as well as on OCR damage. It
# matches a one- or two-letter capitalised fragment, a space, then a word --
# so it catches "J eff" and "D isplay", but equally "I agree", "A few" and
# "My dear". Verified on pinned Python: all five match. The resulting rate is
# therefore an inflated COMPARATIVE proxy, usable for "is the exhibit slice
# noisier than the EDGAR slice" and not as an absolute character-error rate.
# Any report sentence built on it must be a between-slice comparison.
_INTRA_WORD_SPACE = re.compile(r"\b[A-Z][a-z]? [a-z]{3,}\b")
_DOUBLED_GLYPH = re.compile(r"\b\w*([a-zA-Z])\1{2,}\w*\b")
_VV_FOR_W = re.compile(r"\b\w*vv\w*\b")
_WELDED_WORD = re.compile(r"\b[a-z]+[A-Z][a-z]+\b")


def ocr_noise_proxy(texts: list[str]) -> dict:
    """A character-error-rate proxy, so text quality is measured not assumed.

    Exhibit text comes from a PDF text layer of varying quality; EDGAR text is
    born-digital and clean. If that difference alone separates the slices, a
    model can appear to detect confidentiality while actually detecting scan
    quality.

    The dominant real artifacts, in measured order of frequency, are spurious
    intra-word spaces ("J eff", "d isplay", "Produ.ced"), digits substituted
    inside words, welded words ("PlaygroundGames") and doubled glyphs
    ("SSaarraahh"). They concentrate in headers, email addresses and case
    numbers rather than in body prose, which is a useful finding in itself:
    body text is substantially cleaner than the raw rate suggests.

    Reported per slice as a quantity, with the gap stated in the report.

    Args:
        texts: Paragraph or document strings. Empty ones are skipped.

    Returns:
        A dict of ``<feature>_mean`` floats -- the MEAN ACROSS TEXTS of each
        per-text rate, not a corpus-wide rate, so every text counts equally
        whatever its length. ``{}`` for an input with no tokens at all.

    # why: rates are per 100 tokens, so the numbers are comparable across
    # slices of different size. The 100 is a scale factor, not a threshold.
    #
    # why: R-1 measured the outcome -- the slices turned out separable by
    # SUBJECT MATTER, not by text quality. So this proxy did its job by
    # ruling a confound out, and the headline shortcut risk lies elsewhere.
    """
    rows = []
    for t in texts:
        text = str(t)
        tokens = text.split()
        if not tokens:
            continue
        n = len(tokens)
        rows.append({
            "intra_word_space_per_100_tokens": 100 * len(_INTRA_WORD_SPACE.findall(text)) / n,
            "digit_in_word_per_100_tokens": 100 * len(_DIGIT_IN_WORD.findall(text)) / n,
            "welded_word_per_100_tokens": 100 * len(_WELDED_WORD.findall(text)) / n,
            "doubled_glyph_per_100_tokens": 100 * len(_DOUBLED_GLYPH.findall(text)) / n,
            "vv_for_w_per_100_tokens": 100 * len(_VV_FOR_W.findall(text)) / n,
            "alpha_ratio": sum(c.isalpha() or c.isspace() for c in text) / max(len(text), 1),
            "mean_token_len": float(sum(len(x) for x in tokens) / n),
        })
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    return {f"{c}_mean": float(df[c].mean()) for c in df.columns}


def text_quality_by_slice(df: pd.DataFrame) -> pd.DataFrame:
    """OCR-noise proxy for each slice, as a table for the report.

    Args:
        df: Needs ``slice`` and ``text`` columns.

    Returns:
        One row per slice: ``slice``, ``n_paragraphs``, and the
        `ocr_noise_proxy` means. A slice whose texts are all empty
        contributes a row with the count only.

    Raises:
        KeyError: if ``slice`` or ``text`` is missing.
    """
    # why: not called by scripts/56_shortcut_battery.py, which runs
    # `run_battery` and `marker_ablation` only. The text-quality comparison
    # behind R-1 was produced outside this function, so the table it builds
    # is not a published artifact.
    rows = []
    for name, group in df.groupby("slice"):
        stats = ocr_noise_proxy(group["text"].astype(str).tolist())
        rows.append({"slice": name, "n_paragraphs": len(group), **stats})
    return pd.DataFrame(rows)


# --- Probes ------------------------------------------------------------------

def source_probe(df: pd.DataFrame, *, target: str = "source", seed: int = SEED) -> dict:
    """Can a classifier tell which SOURCE a paragraph came from?

    Run this before the freeze. If source is near-perfectly predictable from
    surface features, any label model trained across sources has an easy
    shortcut available, and the slice design should change while changing it
    is still legitimate.

    Diagnostic only. Do NOT filter the training set with this: the one study
    that filtered using such a discriminator ended at macro-F1 0.26.

    Args:
        df: Needs ``text``, ``group_id`` and the `target` column.
        target: The column to predict. ``source`` by default; any categorical
            column works, which is how the same probe can be pointed at
            ``slice``.
        seed: Fixed for the pipeline and the folds.

    Returns:
        ``{"auc": ..., "note": ..., "classes": ...}``, or
        ``{"auc": None, "note": ...}`` when only one value of `target` is
        present. ``classes`` lists every distinct value found.

    # why: the probe is BINARY even when `target` has three or more values.
    # It predicts `y == y[0]` -- is this row's source the same as the FIRST
    # ROW'S source -- so with three sources it is a one-vs-rest probe against
    # whichever source happens to sit at row 0. The AUC therefore depends on
    # the frame's row order, and re-sorting the input changes the number.
    # `classes` in the output is what lets a reader see how many values were
    # collapsed. UNDOCUMENTED - whether one-vs-rest-on-row-0 was intended or
    # is an artifact of a two-source frame at the time of writing; with the
    # usual EDGAR/exhibits/synthetic trio it is not the "which source" test
    # the docstring describes. Read a high AUC as "row 0's source is
    # separable from the rest", which is still actionable, and do not compare
    # AUCs across differently-ordered frames.
    #
    # why: the Torralba & Efros "Name That Dataset" result is the reason this
    # probe exists at all -- data sources carry signatures a model can learn
    # (39% vs 8% chance across 12 image datasets; 84.7% vs 33.3% in a 2024
    # replication). A near-1.0 AUC here is the expected finding, not a
    # surprise; what matters is whether the slice design leaves it exploitable.
    """
    texts = df["text"].astype(str).tolist()
    y = df[target].astype(str).to_numpy()
    if len(np.unique(y)) < 2:
        return {"auc": None, "note": f"only one {target} present"}

    pipe = _lexical_pipe(seed)
    # why: `df.assign(label=...)` overrides the real label with the probe's
    # binary source target, because grouped_folds stratifies on `label`. The
    # folds are therefore stratified on SOURCE, which is what this probe
    # needs; the frame handed in is not modified (assign returns a copy).
    #
    # why: n_splits=4 here and in every other fitting probe, against
    # grouped_folds' own default of 5. UNDOCUMENTED - no decision records it.
    # Four group-disjoint folds leave more documents per fold on a slice of a
    # few dozen, which is the plausible reason, but it is not written down,
    # and it means these AUCs are not directly comparable to any 5-fold
    # number elsewhere in the project.
    folds = list(grouped_folds(df.assign(label=(y == y[0]).astype(int)), n_splits=4, seed=seed))
    proba = cross_val_predict(pipe, texts, (y == y[0]).astype(int), cv=folds,
                              method="predict_proba")[:, 1]
    return {
        "auc": float(roc_auc_score((y == y[0]).astype(int), proba)),
        "note": "1.0 means the source is perfectly separable from text alone",
        "classes": sorted(set(y)),
    }


def length_only(df: pd.DataFrame, *, seed: int = SEED) -> dict:
    """Does paragraph length alone predict the label?

    A crippled baseline. If length carries most of the signal, the positives
    and negatives differ in form rather than content.

    Args:
        df: Needs ``text``, ``label`` and ``group_id``.
        seed: Fixed for the estimator and the folds.

    Returns:
        ``{"auc": ..., "auc_rank_wordcount": ...}`` -- the cross-validated
        ROC-AUC of a logistic model on two features only (log character count
        and log word count), and beside it the threshold-free AUC of ranking
        by raw word count, which needs no model at all. The two should agree
        closely; a large gap means the probe's ESTIMATOR is failing rather
        than its feature being weak, which is the defect fixed below.

    Raises:
        ValueError: from scikit-learn if a fold ends up single-class, which a
            small slice with few positives can produce.

    # why: ROC-AUC rather than average precision, for every probe in this
    # module. ROC-AUC's chance level stays at 0.5 whatever the class balance,
    # so one number is readable across probes and slices with different
    # prevalence; AP's chance level is the positive fraction and would have to
    # be compared against a different baseline each time. The report's
    # headline metrics make the opposite trade for the opposite reason.
    #
    # why: no `max_iter`/regularisation tuning, and `max_iter=1000` only to
    # stop a convergence warning. A crippled baseline is meant to be weak;
    # tuning it would blur what it measures.
    """
    # why: LOG1P, not the raw counts this probe used until 2026-12-09. The
    # bug was a mis-specified link function, not a weak feature: word count
    # here spans 12 to 59,399 and character count runs into the hundreds of
    # thousands, while the relationship to the label is monotone in LOG
    # length. A linear logit on the raw scale cannot express that, and because
    # LogisticRegression applies L2 at C=1.0 to unscaled features it also
    # penalises the very small coefficient such a fit would need. The probe
    # therefore under-measured the shortcut it exists to detect, reporting AUC
    # 0.610 where ranking the same variable directly gives 0.730.
    # why: this matters beyond one cell. `length_only` is the shortcut
    # battery's own CONTROL -- the probe expected to fire -- so a control that
    # under-reads makes the battery's clean verdict (DECISIONS.md R-13) weaker
    # than it was stated to be for this probe. Found by session cf; recorded
    # in R-13 rather than silently corrected.
    # why: the rank AUC below is reported alongside permanently, as a guard
    # against this class of bug recurring. It is model-free, so if the fitted
    # probe ever again falls far below it, the estimator is at fault.
    # why: R-39. Length is a FEATURE, so the project's feature-extraction
    # contract applies to it: `[REDACTED]` is stripped before counting, the
    # same as for every other family. Counting it would let the leak into the
    # one baseline this battery uses as its control, through the back door --
    # the token marks positives (4.58x label-lift on val_real) AND adds to the
    # word count, so the two effects point the same way.
    # why: the measured size of that leak is +0.0005 AUC (0.7935 raw against
    # 0.7930 stripped on val_real's 873 labelled rows; 29 carry the token,
    # gaining 4.38 words on a mean of 504, one row has 26 occurrences). So
    # this is done for UNIFORMITY, not because it moves the number -- recorded
    # with the figure so nobody re-opens the question wondering if it mattered.
    text = df["text"].astype(str).map(strip_redaction_placeholders)
    X = np.column_stack([
        np.log1p(text.str.len().to_numpy(dtype=float)),
        np.log1p(text.str.split().str.len().to_numpy(dtype=float)),
    ])
    y = df["label"].astype(int).to_numpy()
    folds = list(grouped_folds(df, n_splits=4, seed=seed))
    proba = cross_val_predict(
        LogisticRegression(max_iter=1000, random_state=seed), X, y, cv=folds,
        method="predict_proba")[:, 1]
    words = text.str.split().str.len().to_numpy(dtype=float)
    return {"auc": float(roc_auc_score(y, proba)),
            "auc_rank_wordcount": float(roc_auc_score(y, words))}


def keyword_only(df: pd.DataFrame) -> dict:
    """How far does a bag of obvious confidentiality words get?

    Args:
        df: Needs ``text`` and ``label``.

    Returns:
        ``{"auc": ..., "coverage": ...}``. ``coverage`` is the fraction of
        ALL paragraphs the rule matched at all, positive or not, which is
        what says whether a high precision came from genuine selectivity or
        from flagging almost nothing. ``auc`` is None on a single-class slice.

    # why: no cross-validation and no folds, unlike the other probes. The
    # keyword rule has nothing fitted -- `fit` only stores the pattern -- so
    # there is nothing for a fold to leak. Scoring it in-sample is exact.
    #
    # why: R-9 measured this rule as the project's PRECISION champion at
    # 0.731 on the frozen test set, the closest anything came to the 0.75
    # target, at recall 0.231. Read `coverage` alongside: it reaches that
    # precision by flagging almost nothing.
    """
    from safedoc.models.keyword import KeywordRule

    rule = KeywordRule().fit(df["text"].astype(str).tolist())
    score = rule.decision_function(df["text"].astype(str).tolist())
    y = df["label"].astype(int).to_numpy()
    return {
        "auc": float(roc_auc_score(y, score)) if len(np.unique(y)) > 1 else None,
        "coverage": float((score > 0).mean()),
    }


def label_shuffle_control(df: pd.DataFrame, *, seed: int = SEED) -> dict:
    """Shuffle labels within groups. Performance must collapse to chance.

    If it does not, the evaluation harness itself is leaking — a fold is
    seeing its own test rows, or a fitted object escaped the pipeline.

    Args:
        df: Needs ``text``, ``label`` and ``group_id``.
        seed: Seeds both the permutation and the folds, so the control is
            reproducible.

    Returns:
        ``{"auc": ..., "passes": bool, "note": ...}``.

    # why: despite the docstring's "within groups", the permutation is
    # GLOBAL -- `rng.permutation` over the whole label column, with no
    # grouping. That is the stronger control for the leakage question being
    # asked (any above-chance AUC now means the harness saw labels it should
    # not have), but it also destroys the class balance per document, so this
    # does NOT test whether document-level structure alone predicts the label.
    # Treat the summary line as describing intent, and the code as the
    # authority.
    #
    # why: this is the one probe that MUST come back negative. The others
    # report a quantity to interpret; a failure here invalidates every other
    # number in the project, so it is the first thing to check when a result
    # looks too good.
    """
    rng = np.random.default_rng(seed)
    shuffled = df.copy()
    shuffled["label"] = rng.permutation(df["label"].astype(int).to_numpy())
    texts = shuffled["text"].astype(str).tolist()
    y = shuffled["label"].to_numpy()
    folds = list(grouped_folds(shuffled, n_splits=4, seed=seed))
    proba = cross_val_predict(_lexical_pipe(seed), texts, y, cv=folds,
                              method="predict_proba")[:, 1]
    auc = float(roc_auc_score(y, proba))
    return {
        "auc": auc,
        # why: the band is +/-0.08 around 0.5 and it is a judgement, not a
        # derived tolerance. UNDOCUMENTED - no decision or research note gives
        # a source for 0.42/0.58, and the width is NOT a confidence interval
        # for AUC at this sample size: a few hundred paragraphs over four
        # folds can swing a true-0.5 AUC by more than 0.08 by chance, so a
        # single failure outside the band is a prompt to re-run with another
        # seed before concluding the harness leaks. The band is also
        # two-sided, so a markedly BELOW-chance AUC fails it too, which is
        # correct -- systematic anti-correlation is just as much a sign of a
        # wiring fault as correlation.
        "passes": bool(0.42 <= auc <= 0.58),
        "note": "AUC must sit near 0.5; anything higher means the harness leaks",
    }


def marker_ablation(df: pd.DataFrame, model, *, threshold: float) -> dict:
    """Score with author-typed confidentiality words masked out.

    Those words are a legitimate signal in real use — a user's documents do
    contain them — but they leak the label in evaluation, and they are weaker
    evidence than they look: trusting such a phrase alone gave 57% precision in
    one study of internal documents. The honest treatment is to report both.

    Args:
        df: Needs ``text`` and ``label``. Scored as handed in -- no folds,
            because `model` is already fitted.
        model: A FITTED estimator exposing
            ``predict_proba(list[str]) -> array[n, 2]``. It is called twice,
            once on the original text and once on the masked text.
        threshold: The model's frozen operating point.

    Returns:
        ``recall_with_markers``, ``recall_markers_masked``, ``recall_drop``
        (the first minus the second) and ``n_paragraphs_affected`` (how many
        paragraphs the mask actually changed, positive or negative). Recall is
        ``nan`` on a slice with no positives.

    # why: the drop is reported, never subtracted off the headline. The
    # marker-free recall is not "the real number" -- a deployed user's
    # documents do contain these words, so the unmasked recall is the one
    # that describes real use. The pair together bound how much of the result
    # rests on author-typed cues.
    """
    from safedoc.models.keyword import KeywordRule

    # why: the pattern is BORROWED from `KeywordRule._pattern()`, never
    # rebuilt. An earlier version joined the keywords with no word boundaries,
    # while the rule that supplies the vocabulary wraps every alternative in
    # `(?<!\w)...(?!\w)`. The ablation therefore masked substrings of
    # unrelated words -- "agenda" -> "age[MASKED]", "Monday" -> "Mo[MASKED]y",
    # "Rwanda" -> "Rwa[MASKED]", all from the three-letter keyword "nda" --
    # which made `recall_drop` an upper bound on marker dependence rather than
    # an estimate of it, and made `n_paragraphs_affected` overcount every
    # paragraph that merely said "agenda".
    #
    # why: sharing the baseline's own pattern is what keeps the two in step.
    # The keyword list does double duty as the baseline's vocabulary and this
    # ablation's mask list, so a second copy of the matching rule would drift
    # from it silently.
    pattern = KeywordRule()._pattern()
    masked = df["text"].astype(str).str.replace(pattern, "[MASKED]", regex=True)
    y = df["label"].astype(int).to_numpy()

    def _recall(texts):
        """Recall of `model` over `texts`, scored against the outer `y`.

        Args:
            texts: Paragraph strings in the SAME ORDER as `y`; the positional
                correspondence is what makes the comparison paired.

        Returns:
            Recall at the outer `threshold`, or ``nan`` if `y` has no
            positives.
        """
        # why: `[MASKED]` is left in place rather than deleting the span. It
        # keeps the surrounding sentence intact and the paragraph length
        # roughly unchanged, so the ablation isolates the marker's lexical
        # contribution instead of also shortening the text -- which
        # `length_only` shows is itself a weak signal.
        score = model.predict_proba(list(texts))[:, 1]
        pred = (score >= threshold).astype(int)
        pos = y == 1
        return float((pred[pos] == 1).mean()) if pos.any() else float("nan")

    original, after = _recall(df["text"].astype(str)), _recall(masked)
    return {
        "recall_with_markers": original,
        "recall_markers_masked": after,
        "recall_drop": float(original - after),
        "n_paragraphs_affected": int((df["text"].astype(str) != masked).sum()),
    }


def _lexical_pipe(seed: int):
    """The shared probe classifier: word/bigram TF-IDF into logistic regression.

    Args:
        seed: ``random_state`` for the estimator.

    Returns:
        An unfitted ``sklearn.pipeline.Pipeline``.

    # why: one pipeline shared by `source_probe` and `label_shuffle_control`,
    # so the leakage control and the source probe differ ONLY in their target.
    # If the control came back at chance with a different model from the one
    # the probe used, it would not have controlled the probe.
    #
    # why: a Pipeline rather than vectorising up front. The vectoriser is
    # fitted INSIDE each cross_val_predict fold, so a fold's vocabulary and
    # IDF weights are never learned from its own test rows. Fitting the
    # vectoriser on the full corpus first is the classic way to leak here, and
    # it would quietly raise every probe's AUC.
    #
    # why: this is NOT the project's TF-IDF model. It uses scikit-learn's
    # default tokenizer, whereas the reported tfidf+lr arm uses the
    # money-aware tokenizer of decision P-5, because sklearn's default turns
    # "Revenue of $4.5 million, up 12%" into tokens containing neither `$4.5`
    # nor `12%`. A probe AUC from here is not comparable to a model AUC from
    # the results table.
    """
    from sklearn.pipeline import Pipeline

    return Pipeline([
        # why: min_df=2 drops hapax terms, which is what stops the probe
        # winning on a single document-unique token such as a company name
        # the entity masker missed. ngram_range=(1, 2) because the markers
        # this project cares about are phrases ("internal use only"), not
        # single words. sublinear_tf dampens repeated boilerplate, which
        # litigation exhibits are full of.
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(max_iter=1000, random_state=seed)),
    ])


def run_battery(df: pd.DataFrame, *, seed: int = SEED) -> pd.DataFrame:
    """Every probe that can run before a model exists. Run pre-freeze.

    Args:
        df: One frame satisfying every probe's needs: ``text``, ``label``,
            ``source``, ``group_id``.
        seed: Passed to every probe that takes one.

    Returns:
        One row per probe, with a ``probe`` column and the union of the
        probes' keys -- so cells are NaN where a probe does not report that
        key (only `keyword_only` returns ``coverage``, only
        `label_shuffle_control` returns ``passes``). Written to
        ``results/tables/shortcut_battery.{csv,md}``.

    Raises:
        Whatever the individual probes raise; there is no per-probe
        error handling, so one failure loses the whole battery.

    # why: `marker_ablation` is deliberately absent. It needs a FITTED model,
    # which is exactly what "before a model exists" excludes, so
    # scripts/56_shortcut_battery.py calls it separately and writes it to its
    # own table.
    #
    # why: the order is the reading order of the report's probe table, not an
    # execution dependency -- the four are independent.
    """
    results = [
        {"probe": "source_probe", **source_probe(df, seed=seed)},
        {"probe": "length_only", **length_only(df, seed=seed)},
        {"probe": "keyword_only", **keyword_only(df)},
        {"probe": "label_shuffle_control", **label_shuffle_control(df, seed=seed)},
    ]
    return pd.DataFrame(results)
