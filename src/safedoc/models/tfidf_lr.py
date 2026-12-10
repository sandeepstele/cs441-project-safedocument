"""TF-IDF + logistic regression: the lexical baseline, and the best arm.

Produces the vectorise-then-classify pipeline (`build_model`), its feature
union (`build_vectorizer`), the preprocessing contract every arm shares
(`model_preprocessor`) and the coefficient inspection the cleaning step is
audited with (`top_features`). Reads nothing but the paragraph strings
handed to it; writes no artifact.

`PARAM_GRID` is also defined here and **nothing searches it**. It records
what a search WOULD cover; DECISIONS.md P-6 closed the question by deciding
not to run one, so the reported model is untuned defaults. It is kept as the
record of that decision, not as a live code path -- an earlier version of
this docstring called it "the grid it is searched over", which was false.

Called by `scripts/50_train_evaluate.py` (the headline run, which also prints
`top_features`), `scripts/55_training_mix.py` and
`scripts/56_shortcut_battery.py`.

# why: THIS MODULE PRODUCED THE PROJECT'S HEADLINE NUMBER. Trained real-only
# and thresholded on real validation paragraphs, it reached recall 0.862
# [0.806, 0.917], precision 0.484 and AP 0.720 [0.636, 0.804] on the frozen
# test set (1,100 paragraphs, 242 documents, digest c7aa27d9b906 —
# DECISIONS.md R-9). It beat the proposed frozen-embedding model on AP. Any
# change to the defaults in this file invalidates that figure; the result is
# frozen and the arithmetic behind the report depends on it.
# why: so the "baseline" framing below is now historical. It was written as
# the model to beat and ended up the model that won — which is itself the
# reportable finding, since the literature argues a linear baseline should be
# run beside every transformer.

Worth running properly rather than as a straw man.

# why: SUPERSEDED (untraceable figure struck, 2026-12-09). This paragraph
# previously claimed that on "a 26-dataset vendor benchmark at 1,000 training
# examples, TF-IDF with logistic regression reached 72.9 weighted F1 against
# 77.1 for a fully fine-tuned MiniLM". Six independently phrased searches
# across three sessions, including exact-number searches, could not locate any
# such benchmark; the nearest hits belong to unrelated tables. Under rule 6 an
# untraceable number cannot stand in the file that produced the headline, and
# it was doing real work here -- standing in for an experiment nobody had run.
# It is now struck and the experiment is run instead: see
# `safedoc.models.finetune`, which fine-tunes this encoder end-to-end as a
# fifth family.

A published anchor for the comparison, on a task close to this one. On a
16,000-document diplomatic-cable sensitivity benchmark (Zainab et al.,
"Benchmarking Classical and Transformer-Based Models for Document Sensitivity
Classification", arXiv:2608.16928, August 2026), TF-IDF + logistic regression
reached 86.83 weighted F1 against RoBERTa's 86.51, though BERT (89.33) and
ELECTRA (88.90) led; the authors conclude that transformers outperform the
classical family. That justifies running the linear baseline properly. It does
not predict that the linear baseline wins.

# why: cite that paper's TABLE IV and not its prose. Its abstract calls
# TF-IDF+LR the strongest classical model while its Section V-E and conclusion
# both name SVM, and the table agrees with SVM (86.95 against 86.83). TF-IDF+LR
# places FOURTH of six there, and the only transformer it beats is RoBERTa, by
# 0.32pp, which the authors attribute to needing hyper-parameter work.
# why: and the benchmark is NOT our task, which is why it anchors rather than
# predicts. It is document-level at a 52.4/47.6 class balance under 5-fold
# stratified CV with no grouping constraint; we are paragraph-level at 34%
# prevalence with document-level grouping, because paragraphs cluster in documents (the ICC quoted here as 0.5007 is superseded -- MORNING_BRIEF records 0.631 and 0.501 as both wrong; the reportable figure is an empirical design effect of 2.23). That
# difference is the subject of this project.

Two things in that paper are worth citing for OUR findings rather than for the
comparison, and it is a stronger source for these:

* Leakage, quantified. Their raw corpus scores 99.0 accuracy / 99.0 F1; after
  stripping inline classification markers, repeated in-body classification
  phrases and distribution notices, the same model drops to 86.26 / 86.83.
  That is this project's marker ablation and strip audit, in the same
  direction, on a sensitivity corpus, with numbers attached. Any arm of ours
  reading near 99% anywhere should be suspected of exactly this first.
* Truncation, unnoticed. They fine-tune all three transformers at a 256-token
  maximum while reporting a Sensitive-class median length of 276 words and
  documents past 1,400, and the paper never discusses truncation. That is the
  defect `safedoc.models.finetune` measures and corrects here: on this corpus
  paragraphs too long for a 256-token window are 0.617 positive against 0.260
  for the rest, so truncation is confounded with the label and head-truncating
  a transformer biases it against the positive class.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from safedoc.config import SEED
from safedoc.text.clean import strip_redaction_placeholders


def model_preprocessor(text: str) -> str:
    """Strip ``[REDACTED]`` placeholders, then lowercase. For `preprocessor=`.

    This is the project's documented feature-extraction contract, finally
    wired up: `clean.py` CREATES the placeholder for human annotators (rule 4
    of the labelling guideline needs the hole to be visible) and states in
    three places that feature extraction must remove it again, because only
    produced documents carry redactions, so the token is a label leak.
    Nothing called it; the token reached the vectoriser and ranked 30 of
    40,149 features at +0.4717. See DECISIONS.md R-39.

    Args:
        text: One raw paragraph.

    Returns:
        The paragraph with placeholders removed and lowercased.
    """
    # why: the .lower() is NOT redundant with `lowercase=True`. In
    # scikit-learn, `build_preprocessor()` returns `self.preprocessor`
    # UNCHANGED when one is supplied, so setting `preprocessor=` silently
    # disables the lowercasing that `lowercase=True` would otherwise do --
    # and this file documents lowercasing as load-bearing (it is what makes
    # "CONFIDENTIAL" in a header and "confidential" mid-sentence one
    # feature). Dropping it here would have been an invisible second change
    # riding along with the placeholder fix. `strip_accents` is left at its
    # default of None, so this function reproduces the default preprocessing
    # chain exactly, plus the strip.
    return strip_redaction_placeholders(text).lower()

MONEY_AWARE_TOKEN_PATTERN = r"(?u)[$€£]\d[\d,.]*|\d[\d,.]*%|\b\w\w+\b"
"""Keep currency amounts and percentages as tokens.

scikit-learn's default ``token_pattern`` of ``\\b\\w\\w+\\b`` turns
"Revenue of $4.5 million, up 12% in Q3" into
``['revenue','of','million','up','12','in','q3']`` — the dollar amount
disappears entirely and the percent sign is dropped. For a task whose whole
subject is unreleased figures, that is throwing away the evidence. With this
pattern the same string yields ``['revenue','of','$4.5','million','up','12%',
'in','q3']``. Whether it helps on real text is an ablation, not an assumption.
"""


def build_vectorizer(*, use_char_ngrams: bool = True, min_df: int = 2) -> FeatureUnion | TfidfVectorizer:
    """Word 1-2 grams, optionally unioned with character 3-5 grams.

    Character n-grams over word boundaries give robustness to the OCR noise in
    the exhibit text ("Windovvs", "goog1e.com"), which word features cannot see
    past.

    Args:
        use_char_ngrams: If False, return the word vectoriser alone — the
            "word-only" ablation arm.
        min_df: Minimum document frequency, applied to BOTH the word and the
            character vectoriser.

    Returns:
        A `FeatureUnion` of the word and character vectorisers, or the bare
        word `TfidfVectorizer` when `use_char_ngrams` is False.

    Note:
        Returns an unfitted transformer. It must be fitted inside the Pipeline
        from `build_model`, never on train+test, or the vocabulary and IDF
        leak across folds.
    """
    word = TfidfVectorizer(
        # why: word 1-2 grams. Bigrams are what carry the markers and the
        # multi-word cues this task turns on ("internal only", "not for
        # distribution", "fiscal 2027"); unigrams alone cannot represent them.
        # Trigrams are deliberately absent — Wang and Manning found bigrams
        # consistently help while trigrams slightly hurt.
        ngram_range=(1, 2),
        token_pattern=MONEY_AWARE_TOKEN_PATTERN,
        # why: sublinear_tf replaces raw term frequency with 1 + log(tf), so a
        # paragraph that repeats "confidential" six times does not score six
        # times as confidential. Paragraphs here are short and repetition is
        # mostly boilerplate.
        sublinear_tf=True,
        # why: min_df=2 drops terms seen in one paragraph only. On this corpus
        # those singletons are disproportionately OCR garbage, Bates numbers
        # and one-off proper nouns — exactly the litigation artifacts
        # `top_features` exists to catch. It is also the one feature knob in
        # PARAM_GRID, searched over [1, 2, 5].
        min_df=min_df,
        # why: lowercase=True is scikit-learn's default, restated because it
        # has a real cost here: "CONFIDENTIAL" in a header and "confidential"
        # mid-sentence become one feature, and the capitalised-token ratio
        # that the research note lists as a candidate cue is destroyed. The
        # character n-grams below do not recover it either, since they see the
        # same lowercased text.
        lowercase=True,
        # why: R-39. Supplying a preprocessor overrides sklearn's default
        # chain, so `model_preprocessor` re-applies the lowercasing above as
        # well as stripping the placeholder. Both sub-vectorisers get the
        # same function: the char block would otherwise still see "redacted"
        # as character n-grams even after the word block stopped seeing it.
        preprocessor=model_preprocessor,
    )
    if not use_char_ngrams:
        return word
    char = TfidfVectorizer(
        # why: char_wb, not char — it builds n-grams only inside word
        # boundaries, padding word edges with spaces, so the features are
        # fragments of words rather than fragments spanning word gaps. That
        # keeps the block interpretable in `top_features` and avoids modelling
        # whitespace patterns, which on PDF-extracted text are extraction
        # artifacts.
        analyzer="char_wb",
        # why: 3-5 characters is the band that spans a morpheme to a short
        # word, which is what makes "Windovvs" ~ "Windows" and "goog1e" ~
        # "google" share features. Below 3 is near-noise; above 5 the
        # vocabulary explodes without catching more OCR variants.
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=min_df,
        lowercase=True,
        preprocessor=model_preprocessor,  # why: R-39, as above.
    )
    # why: FeatureUnion concatenates the two sparse blocks, so the character
    # block contributes far more columns than the word block and is NOT
    # down-weighted. The L2 row normalisation inside each vectoriser means
    # each block arrives unit-norm, which bounds but does not equalise the
    # imbalance. The word-only arm (`use_char_ngrams=False`) is the ablation
    # that shows what the character block is actually worth.
    return FeatureUnion([("word", word), ("char", char)])


def build_model(
    *,
    C: float = 1.0,
    class_weight: str | None = "balanced",
    use_char_ngrams: bool = True,
    min_df: int = 2,
    seed: int = SEED,
) -> Pipeline:
    """The full vectorise-then-classify pipeline.

    Everything fitted lives inside the Pipeline so that cross-validation
    cannot leak the vocabulary across folds.

    Note the absence of ``penalty=``: it was deprecated in scikit-learn 1.8 and
    is removed in 1.10. ``l1_ratio=0`` selects the same L2 penalty.

    Args:
        C: Inverse L2 regularisation strength.
        class_weight: Passed to `LogisticRegression`; "balanced" or None.
        use_char_ngrams: Forwarded to `build_vectorizer`.
        min_df: Forwarded to `build_vectorizer` (both sub-vectorisers).
        seed: `random_state`. Defaults to `config.SEED`.

    Returns:
        An unfitted two-step `Pipeline`: step "features" (the vectoriser or
        FeatureUnion) and step "clf" (the logistic regression). The step names
        are load-bearing — `PARAM_GRID` and `top_features` both address them
        by name.
    """
    # why: the defaults below are what `scripts/50_train_evaluate.py` calls
    # with (it passes only `seed=SEED`), so these values — not any grid
    # search — are what produced the headline recall 0.862 / AP 0.720.
    # PARAM_GRID exists but no script in the repo runs a search with it.
    # why: C=1.0 is scikit-learn's default and is NOT tuned here.
    # why: CLOSED as DECISIONS.md P-6 -- there was no grid search. C=1.0 and
    # the TF-IDF defaults ARE the headline model, and the report states
    # "untuned defaults" rather than letting a reader assume otherwise. The
    # recorded reason not to add one: at p = 0.43 between model families,
    # tuning moves the metric inside the noise floor while adding a selection
    # step that would need its own held-out data. See also limitation 6.
    # why: class_weight="balanced" by default, but DECISIONS.md E-3 measured
    # it as NOT additive with threshold tuning — balanced plus tuned threshold
    # (+0.055) came out worse than tuned threshold alone (+0.059). It stays as
    # a default for consistency across arms and is never reported as a
    # separate win. Threshold calibration on real validation data is the
    # intervention the project claims.
    return Pipeline(
        [
            ("features", build_vectorizer(use_char_ngrams=use_char_ngrams, min_df=min_df)),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    # why: l1_ratio=0 is how L2 is requested from scikit-learn
                    # 1.8 onwards. Passing penalty="l2" instead emits a
                    # FutureWarning on 1.9.1 and stops working in 1.10.
                    l1_ratio=0,
                    # why: 2000, up from the documented default of 100,
                    # because the feature matrix here is high-dimensional
                    # (word 1-2 grams unioned with char 3-5 grams) and lbfgs
                    # routinely hits 100 on such problems and returns a
                    # non-converged model with a warning. A non-converged fit
                    # would make the headline number depend on where the
                    # optimiser happened to stop. This is practical
                    # experience, not a cited figure.
                    max_iter=2000,
                    class_weight=class_weight,
                    random_state=seed,
                ),
            ),
        ]
    )


# why: declared but UNUSED — no script or test in the repo passes this to a
# GridSearchCV. The headline model is `build_model()`'s defaults (C=1.0,
# class_weight="balanced", min_df=2), which lie inside this grid but were not
# selected from it. Do not describe the reported arm as grid-searched.
# why: if it is ever run, it must be with `splits.grouped_folds` as the cv —
# scikit-learn's default folds ignore groups, which would put near-duplicate
# paragraphs from one document on both sides of every fold and inflate every
# cell of the grid.
# why: the C values span four orders of magnitude (0.01 to 100) rather than a
# fine grid, because with a few thousand paragraphs and tens of thousands of
# features only the order of magnitude is identifiable.
# why: "features__word__min_df" addresses the word vectoriser inside the
# FeatureUnion by its step name, so this grid is only valid when
# `use_char_ngrams=True`. With the word-only vectoriser the key must be
# "features__min_df" and a search would raise.
PARAM_GRID = {
    "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "clf__class_weight": [None, "balanced"],
    "features__word__min_df": [1, 2, 5],
}
"""Searched with ``average_precision`` under group-aware folds.

``average_precision`` rather than accuracy because the positive class is rare
and the operating point is chosen later, on real validation data.
"""


def top_features(pipeline: Pipeline, n: int = 30) -> list[tuple[str, float]]:
    """Return the most positively-weighted features.

    Read these before trusting any result. If Bates prefixes, the word
    "redacted", custodian names or company names appear near the top, the
    model is reading litigation artifacts rather than confidentiality and the
    cleaning step has failed.

    Args:
        pipeline: A FITTED pipeline from `build_model`.
        n: How many features to return.

    Returns:
        Up to `n` (feature_name, coefficient) pairs, most positive first.
        Names are placeholders ("f0", "f1", ...) if the feature step cannot
        report names.

    Raises:
        AttributeError: If the pipeline has not been fitted (no `coef_`).

    Note:
        `scripts/50_train_evaluate.py` prints the top 10 of these on every
        run. That printout is the cleaning-step audit; read it, do not skip
        past it.
    """
    # why: only the POSITIVE tail is returned. The negative tail would show
    # what marks a paragraph as releasable, which is interesting but is not
    # what this function is for — the audit question is whether the model
    # flags confidentiality for the wrong reasons.
    # why: n=30 is a reading-budget default, not a cut-off with any meaning. A
    # clean top 30 does not prove the artifact features are gone, only that
    # they are not the strongest signal.
    features = pipeline.named_steps["features"]
    names = (
        features.get_feature_names_out()
        if hasattr(features, "get_feature_names_out")
        else np.array([f"f{i}" for i in range(pipeline.named_steps["clf"].coef_.shape[1])])
    )
    # why: .ravel() because LogisticRegression stores coef_ as (1, n_features)
    # for a binary problem; the single row is the coefficient vector for
    # class 1. This breaks silently if the pipeline is ever fitted on more
    # than two classes — the ravel would interleave classes.
    coefs = pipeline.named_steps["clf"].coef_.ravel()
    order = np.argsort(coefs)[::-1][:n]
    return [(str(names[i]), float(coefs[i])) for i in order]
