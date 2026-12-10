"""Frozen sentence embeddings + MLP head: the proposed model.

Produces paragraph embeddings and the seed-averaged MLP head trained on them:
`encode` (the only function in this package that writes to disk — it caches
`.npy` arrays under `config.EMBED_CACHE`, i.e. `.cache/embeddings/`),
`SeedAveragedMLP`, and `class_weights` for the per-sample weighting.

Reads the Hugging Face encoder named in `ENCODERS` (downloaded and cached by
sentence-transformers) and nothing else; paragraph text arrives as a list of
strings from the caller.

Called by `scripts/50_train_evaluate.py` (the `embed+mlp` rows),
`scripts/55_training_mix.py` (synthetic / mixed / real-only arms) and
`safedoc.app.demo`.

# why: on the frozen test set this arm did NOT win. The headline is
# tfidf+lr trained real-only at recall 0.862 / AP 0.720; embed+mlp real-only
# reached recall 0.987 but AP 0.698 (DECISIONS.md R-9, digest c7aa27d9b906).
# The two families differ by 0.02-0.04 AP with heavily overlapping intervals,
# which at this sample size is nothing (U-3). "The proposed model" in the
# docstring above means the model the proposal committed to, not the model
# that measured best.

The encoder stays frozen rather than fine-tuned, for three reasons. A vendor
benchmark put a fully fine-tuned MiniLM only 0.8 points ahead of a frozen
static embedding with logistic regression at 1,000 training examples; an
earlier study could not separate feature extraction from fine-tuning on
classification tasks at all; and fine-tuning brings seed-to-seed variance that
needs a long warm-up schedule to tame.

The project-specific argument matters more. Training text is largely
LLM-written and test text is real. A frozen encoder leaves only a small head
free to memorise generator artifacts, which is the safer position under that
shift. No study compares frozen and fine-tuned encoders under exactly this
shift, so this is reasoning rather than evidence, and it is stated as such in
the report.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neural_network import MLPClassifier

from safedoc.config import EMBED_CACHE, SEED
from safedoc.text.clean import strip_redaction_placeholders

# why: all-MiniLM-L6-v2 is the committed encoder for one reason only — the
# project proposal named it (DECISIONS.md P-4). It is 384-d, 22.7M parameters,
# about 80 MB, Apache-2.0, truncates at 256 word pieces, and runs on a
# CPU-only laptop, which suits the local-only premise. It is NOT the strongest
# option: see the attribute docstring below.
# why: the three entries share 384 dimensions deliberately, so the encoder can
# be swapped without touching `SeedAveragedMLP`'s input layer and the ablation
# costs an hour rather than a redesign.
# why: paragraphs longer than ~256 word pieces lose their tail in all three
# encoders. No module here splits or pools long paragraphs, so a long
# paragraph is scored from its opening only — an unmeasured limitation.
ENCODERS: dict[str, str] = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
    "e5-small": "intfloat/e5-small-v2",
}
"""Candidate encoders, all 384-dimensional so the head is unchanged.

all-MiniLM-L6-v2 is the model named in the proposal and is kept as the
proposed model. On the MTEB classification average it scores 63.05, against
74.14 for bge-small-en-v1.5 — an 11-point gap on a protocol (logistic
regression on frozen embeddings) that is exactly ours. Those tasks are
sentiment, intent and topic rather than confidentiality, so the ranking is
confirmed on our own validation data before anything is claimed.

e5-small-v2 requires a "query: " prefix on every input when its embeddings
feed a classifier; `encode` below applies it automatically.
"""

# why: the 63.05 / 74.14 MTEB figures quoted above could NOT be confirmed from
# a primary source, and MTEB-to-new-task rank correlation is only tau = 0.69
# (DECISIONS.md E-2). The encoder swap is therefore unmeasured: run it as a
# side experiment and report whatever happens. The report must not lean on it,
# and U-3 says the effect is below this test set's noise floor anyway.

# why: e5 models lose accuracy without their task prefix; the e5-small-v2 FAQ
# prescribes "query: " specifically for the linear-probe / frozen-embedding
# protocol this module uses. bge-small-en-v1.5 needs no instruction (its
# README says v1.5 embeddings can be produced without one) and MiniLM has no
# prefix concept, so both are absent from this map rather than mapped to "".
_NEEDS_PREFIX = {"e5-small": "query: "}


def _cache_key(model_name: str, texts: list[str]) -> str:
    """Hash an encoder name together with the exact text list.

    Args:
        model_name: Full Hugging Face model id, e.g.
            "sentence-transformers/all-MiniLM-L6-v2".
        texts: The paragraphs, in order.

    Returns:
        24 hex characters identifying this (encoder, text list) pair.
    """
    h = hashlib.sha256()
    h.update(model_name.encode())
    for t in texts:
        # why: the NUL byte is a separator, not padding. Without it
        # ["ab", "c"] and ["a", "bc"] hash identically, and two different
        # paragraph lists would share one cache file. NUL is safe because it
        # cannot occur in the UTF-8 encoding of any real paragraph.
        h.update(b"\x00")
        # why: errors="replace" rather than "strict" so a paragraph carrying
        # an unpaired surrogate from PDF extraction cannot abort a whole
        # encoding run. Two texts differing only in such a character would
        # collide, which is acceptable for a cache key.
        h.update(t.encode("utf-8", "replace"))
    # why: truncated to 24 hex characters (96 bits) to keep filenames short.
    # Collision risk at a few thousand distinct text lists is negligible, but
    # note the consequence if one ever happened: a stale cache file would be
    # loaded as if it were this run's embeddings, silently. The key covers the
    # encoder and the text, NOT the sentence-transformers version, so delete
    # `.cache/embeddings/` after a library upgrade.
    return h.hexdigest()[:24]


def encode(
    texts: list[str],
    *,
    encoder: str = "minilm",
    batch_size: int = 64,
    cache: bool = True,
    device: str | None = None,
    strip_placeholders: bool = True,
) -> np.ndarray:
    """Embed paragraphs, caching by (encoder, exact text list).

    Embeddings are computed once and reused: a few thousand paragraphs take
    minutes at worst on CPU. Caching also pins the vectors for the whole run,
    which matters because mixing CPU-computed and GPU-computed embeddings
    introduces small numeric differences that an identical seed will not
    remove.

    Args:
        texts: Paragraphs to embed, in order. The cache key covers the whole
            list, so re-encoding a subset is a cache miss.
        encoder: Key into `ENCODERS` ("minilm", "bge-small", "e5-small").
        batch_size: Sentences per forward pass.
        cache: If False, always recompute and write nothing.
        device: Passed to `SentenceTransformer`; None lets
            sentence-transformers choose (GPU if visible, else CPU).
        strip_placeholders: Remove `[REDACTED]` before encoding, which is the
            documented feature-extraction contract (R-39). Default True.
            Pass False only to study the placeholder's effect deliberately;
            it changes the cache key, so the two settings never share
            cached vectors.

    Returns:
        float32 array of shape (len(texts), 384), L2-normalised rows.

    Raises:
        ValueError: If `encoder` is not a key of `ENCODERS`.

    Writes:
        `.cache/embeddings/{encoder}_{24-hex-key}.npy` (that is
        `config.EMBED_CACHE`, created at import of `safedoc.config`), unless
        `cache=False`.

    Note:
        The cache file carries no provenance sidecar — no commit, no library
        version, no timestamp. It is a speed cache, not a reportable artifact;
        no number in the report should be traced to it.
    """
    if encoder not in ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r}; choose from {sorted(ENCODERS)}")

    # why: DECISIONS.md R-39. `clean.py` creates `[REDACTED]` for human
    # annotators and states in three places that feature extraction must
    # remove it again -- only produced documents carry redactions, so the
    # token is a label leak and, worse, a SOURCE-identity cue (its label-lift
    # reverses by corpus: 4.58x in exhibits, 0.28x in UCSF). Nothing called
    # the stripper. It is applied HERE, above `_cache_key`, so the cache key
    # is computed from the text the encoder actually sees: stripped and
    # unstripped inputs therefore occupy different cache entries instead of
    # one silently serving the other. Applied in `encode` rather than at each
    # call site because this is the single entry point every embedding
    # consumer goes through, which is what keeps the cleaning identical
    # across model families -- the property clean.py's docstring says makes
    # the model comparison a comparison of models.
    if strip_placeholders:
        texts = [strip_redaction_placeholders(t) for t in texts]

    model_name = ENCODERS[encoder]
    path: Path | None = None
    if cache:
        path = EMBED_CACHE / f"{encoder}_{_cache_key(model_name, texts)}.npy"
        if path.exists():
            return np.load(path)

    from sentence_transformers import SentenceTransformer

    prefix = _NEEDS_PREFIX.get(encoder, "")
    # why: no `revision=` pin on the Hub model. If the upstream checkpoint is
    # re-uploaded, embeddings change while the cache key does not notice,
    # because the key hashes the model NAME only. Pinning a revision was
    # listed as an open question in the library research note and never
    # resolved.
    model = SentenceTransformer(model_name, device=device)
    vectors = model.encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        # why: normalise here rather than with a StandardScaler downstream, so
        # the cached vectors are already unit-length and every consumer
        # (MLP head, any cosine similarity, the demo) sees the same geometry.
        normalize_embeddings=True,
        # why: 500 is a UI threshold, not a modelling one — it keeps a
        # progress bar out of unit-test and demo output while still showing
        # one for a full training run of a few thousand paragraphs.
        show_progress_bar=len(texts) > 500,
    )
    # why: cast to float32 explicitly. Sentence-transformers already returns
    # float32, but from scikit-learn 1.9 lbfgs logistic regression trains at
    # float32 precision on float32 input, so pinning the dtype here is what
    # makes the numbers reproducible across versions. Cast to float64 before
    # fitting only if a result must match one produced on an older
    # scikit-learn.
    vectors = np.asarray(vectors, dtype=np.float32)
    if path is not None:
        np.save(path, vectors)
    return vectors


class SeedAveragedMLP(ClassifierMixin, BaseEstimator):
    """An ensemble of MLP heads differing only in their random seed.

    Averaging three to five heads costs seconds, supplies the seed-variance
    figure the report needs, and is the one method that held up across a
    distribution-shift benchmark, where an ensemble of about five networks was
    the most robust approach tested.

    MLPClassifier has no `class_weight` parameter, so imbalance and the
    up-weighting of scarce hand-labelled real paragraphs are both handled
    through `sample_weight` in `fit`.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (256,),
        alpha: float = 1e-4,
        learning_rate_init: float = 1e-3,
        max_iter: int = 300,
        n_seeds: int = 5,
        seed: int = SEED,
        early_stopping: bool = True,
    ):
        """Store the head's hyper-parameters. Nothing is validated or fitted.

        Args:
            hidden_layer_sizes: Passed to every `MLPClassifier`.
            alpha: L2 penalty on the head's weights.
            learning_rate_init: Adam's initial step size.
            max_iter: Maximum epochs per head.
            n_seeds: Number of heads to train and average.
            seed: Base `random_state`; head i uses `seed + i`.
            early_stopping: Passed to every `MLPClassifier`; when True
                scikit-learn holds out 10% of the training data internally.
        """
        # why: a single 256-unit hidden layer on 384-d input, i.e. a head with
        # roughly 98k weights trained on a few thousand paragraphs. Kept small
        # and heavily regularised on purpose: under synthetic-train /
        # real-test shift the head is the ONLY component free to memorise
        # generator artifacts (P-3), so capacity here is a risk, not a feature.
        # why: UNDOCUMENTED - nothing in docs/ records a search over
        # hidden_layer_sizes, alpha=1e-4, learning_rate_init=1e-3 or
        # max_iter=300. alpha and the learning rate are scikit-learn's own
        # defaults, so only (256,), 300 and n_seeds were chosen here. A reader
        # needs to know whether (256,) and 300 were tuned on val_real or
        # simply picked, because the report presents this arm as the proposed
        # model.
        # why: n_seeds=5 is not arbitrary — a distribution-shift benchmark
        # found small deep ensembles of about five members the most robust of
        # every method tested, and five heads are also what DECISIONS.md P-3
        # commits to and what supplies the seed-variance figure the report
        # needs. Five costs seconds on cached embeddings.
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.n_seeds = n_seeds
        self.seed = seed
        self.early_stopping = early_stopping

    def fit(self, X, y, sample_weight=None):
        """Train `n_seeds` heads on the same data, differing only in seed.

        Args:
            X: Embedding matrix, shape (n, 384), from `encode`.
            y: Binary labels, shape (n,).
            sample_weight: Per-sample weights, typically from
                `class_weights`. Passed straight to every head.

        Returns:
            self, with `classes_` and `estimators_` set.
        """
        # why: `classes_` comes from `y` here (unlike the keyword baselines,
        # which hard-code [0, 1]) because `predict_proba` delegates to the
        # underlying MLPClassifiers, whose column order follows their own view
        # of the labels. Fitting this head on single-class data would produce
        # a one-column probability array and break `predict`.
        self.classes_ = np.unique(y)
        self.estimators_ = []
        for offset in range(self.n_seeds):
            mlp = MLPClassifier(
                hidden_layer_sizes=self.hidden_layer_sizes,
                alpha=self.alpha,
                learning_rate_init=self.learning_rate_init,
                max_iter=self.max_iter,
                # why: seed + offset, so the ensemble is a deterministic
                # function of one project-wide seed. Each head differs only in
                # weight initialisation, batch order and the early-stopping
                # holdout split; the data are identical, which is what makes
                # `seed_spread` a measure of optimisation variance rather than
                # of data variance.
                random_state=self.seed + offset,
                early_stopping=self.early_stopping,
                # why: 15 epochs of patience, up from scikit-learn's default
                # of 10, because early stopping here watches a 10% internal
                # holdout of a few thousand paragraphs — a validation curve
                # that noisy stops too early at the default and the heads then
                # disagree for the wrong reason.
                # why: that internal holdout is a RANDOM split, so it is not
                # group-aware. Related paragraphs can sit on both sides of it,
                # which means the early-stopping signal is mildly optimistic.
                # Acceptable because it never touches model selection or the
                # reported numbers (thresholds come from val_real, F-5), but
                # it is a real exception to the project's group-disjointness
                # rule and must not be copied into any scoring path.
                n_iter_no_change=15,
            )
            mlp.fit(X, y, sample_weight=sample_weight)
            self.estimators_.append(mlp)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Average the heads' probabilities.

        Args:
            X: Embedding matrix, shape (n, 384), from the SAME encoder used
                for training.

        Returns:
            Array of shape (n, 2), columns ordered as `classes_`.

        Raises:
            AttributeError: If `fit` has not been called.
        """
        # why: averages probabilities, not logits or votes. The mean of
        # probabilities is what the shift literature's "deep ensemble" result
        # was measured with, and it keeps the output on a scale the
        # calibration and threshold code can take.
        probs = np.stack([m.predict_proba(X) for m in self.estimators_])
        return probs.mean(axis=0)

    def predict(self, X) -> np.ndarray:
        """Hard predictions at the default 0.5 cut.

        Args:
            X: Embedding matrix, shape (n, 384).

        Returns:
            int array of 0/1, one per paragraph.

        Note:
            0.5 here is scikit-learn's convention, NOT this project's
            operating point. Every reported number thresholds
            `predict_proba(...)[:, 1]` at the value RCPS chose on real
            validation paragraphs (DECISIONS.md F-5), which is nowhere near
            0.5. Using `predict` for a results table would misstate recall.
        """
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def seed_spread(self, X) -> np.ndarray:
        """Per-paragraph standard deviation across seeds.

        Reported as the seed-variance diagnostic, and useful for the demo's
        'review' band: a paragraph the heads disagree about is exactly the one
        a human should look at.

        Args:
            X: Embedding matrix, shape (n, 384).

        Returns:
            float array of shape (n,): the population standard deviation of
            P(confidential) across the `n_seeds` heads.

        Raises:
            AttributeError: If `fit` has not been called.
        """
        # why: this is optimisation noise, not a confidence interval and not
        # an uncertainty estimate. Five heads trained on identical data say
        # nothing about label noise or distribution shift, and the reported
        # intervals come from a document-level bootstrap instead (F-4). The
        # demo may band on it; the report must not present it as uncertainty.
        probs = np.stack([m.predict_proba(X)[:, 1] for m in self.estimators_])
        return probs.std(axis=0)


def class_weights(y: np.ndarray, real_mask: np.ndarray | None = None,
                  real_multiplier: float = 3.0) -> np.ndarray:
    """Per-sample weights: balance the classes, then up-weight real paragraphs.

    Resampling is deliberately not used. A simulation-plus-clinical study found
    no AUC benefit from random undersampling, oversampling or SMOTE for
    logistic models, only distorted minority-class probabilities — and
    distorted probabilities are fatal here, because the operating point is
    chosen by calibrating on real validation data.

    `real_multiplier` up-weights the scarce hand-labelled real paragraphs.

    A caution on how much to expect from this. A widely-repeated claim that
    adding 100 real examples to 1,000 synthetic ones raises F1 by 3 to 16
    points does not survive checking: it traces to a survey that is
    inconsistent about its own source, and the paper it cites runs no such
    experiment. The defensible figure for real-plus-synthetic over real-only
    is roughly 0 to +3 macro-F1.

    So the real paragraphs are worth collecting for MEASUREMENT, not for a
    training boost: they are how we learn what the model does on real text.
    This weighting is a reasonable default, not a performance intervention,
    and the report does not claim otherwise.

    Args:
        y: Binary labels, shape (n,).
        real_mask: Boolean mask, shape (n,), True for hand-labelled real
            paragraphs. In `scripts/50_train_evaluate.py` this is
            `train["source"] != "synthetic"`. None skips the up-weighting.
        real_multiplier: Factor applied to the masked rows AFTER class
            balancing, so the two effects multiply.

    Returns:
        float array of shape (n,) for `MLPClassifier.fit(sample_weight=...)`.
    """
    # why: the correction recorded here is DECISIONS.md E-1 ("100 real
    # examples added to 1,000 synthetic raises F1 by 3-16 points" does not
    # check out). That entry names this docstring as the place the correction
    # lives, so the two must be edited together.
    # why: the formula reproduces scikit-learn's class_weight="balanced"
    # (n_samples / (n_classes * n_samples_of_class)) by hand, because
    # MLPClassifier has no class_weight parameter — per-sample weighting via
    # fit(sample_weight=...) only arrived in scikit-learn 1.7.
    # why: E-3 measured class weighting as non-additive with threshold tuning,
    # so this stays a default and is never reported as a separate win.
    y = np.asarray(y)
    weights = np.ones(len(y), dtype=float)
    for cls in np.unique(y):
        mask = y == cls
        weights[mask] = len(y) / (len(np.unique(y)) * mask.sum())
    if real_mask is not None:
        # why: UNDOCUMENTED - where 3.0 came from. Nothing in docs/ records a
        # sweep over real_multiplier, and E-1 says the expected gain from real
        # data in training is 0 to +3 macro-F1, so this value cannot have been
        # chosen on measured benefit. A reader needs to know whether 3.0 was
        # tried against 1.0 and 10.0 on val_real, because the mixed-training
        # arm in the results table (AP 0.708 lexical / 0.656 embedding) was
        # produced with it.
        weights[np.asarray(real_mask, dtype=bool)] *= real_multiplier
    return weights
