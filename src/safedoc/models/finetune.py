"""Fine-tuned MiniLM: the fifth model family, and the one that tests the claim.

Produces `FineTunedEncoder`, a scikit-learn-shaped classifier that fine-tunes
all 22.7M parameters of a sentence-transformer encoder end-to-end for binary
paragraph classification, plus `TruncationView`, a weightless wrapper that
re-scores already-fitted weights under a different context-window policy so
the cost of truncation can be measured instead of assumed. Reads nothing from
disk beyond the Hugging Face encoder weights (cached via
`embed_mlp.ENCODERS`); writes no artifact of its own.

Called by `scripts/55_training_mix.py` as additional entries in the per-arm
model list. It takes RAW TEXT, not embeddings, so it is registered there with
`scorer=None` and needs no change to that loop's body.

WHY THIS MODULE EXISTS. The project's central claim is that no configuration
reaches recall >= 0.90 at precision >= 0.75 on real internal documents. Until
this module, that claim had been tested against exactly two estimators: TF-IDF
with logistic regression, and an MLP head on FROZEN embeddings. Neither
updates a single encoder weight. A claim about "no configuration" that has
only ever met two weak learners is a claim about those learners, not about the
task.

STATUS OF EVERY NUMBER THIS MODULE PRODUCES: EXPLORATORY. The frozen test set
was unblinded before this family was written, so its comparisons cannot join
the five pre-declared Holm comparisons in `55_training_mix.py` -- adding them
would be precisely the post-hoc family expansion that the family-size
discipline exists to prevent. Reported descriptively, exactly like
`length-only` and the `real+edgar` arm.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from safedoc.config import SEED
from safedoc.models.embed_mlp import ENCODERS
from safedoc.text.clean import strip_redaction_placeholders

# why: 256 wordpieces, measured on this corpus with the MiniLM tokenizer
# rather than guessed. Clipping at 256 against 512 costs: synthetic_train 0.0%
# of rows either way (p90 85 wordpieces, max 121); val_real 7.4% against 4.8%;
# edgar_train 6.7% against 0.8%. The TRAINING rows -- which is all
# `max_length` governs, because inference windows instead of truncating -- are
# therefore barely affected, while every step runs at roughly half the
# attention cost.
# why: and the decisive reason, measured rather than assumed -- 256 IS THIS
# CHECKPOINT'S OWN TRAINED SEQUENCE LENGTH. all-MiniLM-L6-v2 reports
# max_position_embeddings 512 and a tokenizer model_max_length of 512, but its
# sentence-transformers configuration sets max_seq_length 256, which is what it
# was distilled at. Windows of 512 would extrapolate position embeddings past
# the range this checkpoint ever saw, so 256 is the in-distribution choice and
# not merely the cheap one.
# why: a consequence worth recording because it concerns an ALREADY-REPORTED
# arm, not this one. `embed_mlp.encode` goes through SentenceTransformer, so
# the frozen embed+mlp family has been silently truncating at these same 256
# wordpieces all along, with no windowing and no mitigation. Everything below
# about truncation being confounded with the label applies to that published
# arm too, where it is unmeasured.
MAX_LENGTH = 256

# why: there is NO hyper-parameter sweep behind these values and a reader must
# not read them as tuned. A sweep would need a validation frame; the only real
# labelled frame left is the calibration half that fixes every arm's
# threshold, and spending it on model selection would contaminate the one
# quantity that makes the arms comparable. They are a published recipe applied
# as-is: 2e-5 with 10% linear warmup and linear decay is the middle setting of
# the published BERT fine-tuning grid (2e-5 / 3e-5 / 5e-5).
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
WARMUP_FRACTION = 0.1

# why: the budget is counted in OPTIMISER STEPS, not epochs. This corrects an
# earlier version of this module that used a fixed 3 epochs. A fixed epoch
# count spends wildly different amounts of optimisation on arms of different
# size: 3 epochs is about 870 steps on the 4,643-row mixed arm but only about
# 110 on the 590-row real-only arm. Mosbach et al. (ICLR 2021), 1,000 examples
# over 25 seeds, show that few-step fine-tuning produces outright FAILED RUNS,
# and that training to the same number of iterations as the full dataset
# "almost completely recovers" the original variance -- cutting the seed std
# on RTE from 4.5 to 2.7, MRPC 3.9 to 0.8, CoLA 25.6 to 1.8. Zhang et al.
# (ICLR 2021) make the same point from the other side: at 1k examples 3 epochs
# is 96 steps, and they tune over {200 ... 3200}.
# why: this governs a CONCLUSION, not just the tuning. The real-only arm is
# the one predicted to overfit on 93 positives. At ~110 steps it would instead
# sit in the failed-run regime and UNDERFIT, and the write-up would attribute
# an optimisation failure to data scarcity. That is the wrong finding, and it
# happens to be the one that flatters the project's thesis, which is exactly
# when a methodological shortcut is most dangerous.
STEP_BUDGET = 800
MIN_EPOCHS = 3
# why: a ceiling so the smallest arm cannot run away. 590 rows at batch 16 is
# 37 steps per epoch, so the budget above asks 22 epochs there; 25 bounds it
# without binding on any current arm.
MAX_EPOCHS = 25

# why: FIVE seeds, raised from three. The quantity under test -- whether a
# fine-tune beats a linear baseline at this data scale -- is a 2-3 point
# effect, and Zhang et al. measure a seed-induced std of 1.4-4.2 F1 at 1,000
# examples over 20 seeds. Three members cannot separate that effect from its
# own noise, so a three-seed result would not have answered the question it
# was run to answer. Five also matches `SeedAveragedMLP`, so the two ensembles
# are the same size and a gap between them is not an ensemble-size artifact.
# why: the spread is REPORTED, not merely averaged over (`member_row_scores`).
# Zhang et al. further warn that expected TEST performance deteriorates as
# trials are added when the seed is chosen on validation, so best-of-N is
# deliberately unavailable here: every member is kept, and the ensemble mean
# is the arm.
#
# why: MEASURED OUTCOME, recorded because the ex-ante worry did not
# materialise and the citation above must not be read as describing this run.
# The observed spread over five seeds is AP sd 0.009-0.020 and F2 sd
# 0.009-0.022 -- far below the 1.4-4.2 F1 Zhang reports. That is NOT evidence
# that Zhang is wrong, and it must not be quoted as agreeing with him either:
# his figure is for a THREE-EPOCH configuration, whereas the step budget above
# runs 3 to 22 epochs depending on the arm. A 3-epoch instability result
# cannot reassure about a 22-epoch run, and 22 passes over 590 rows is the
# direction in which memorisation concerns grow. The low measured variance
# stands on its own measurement and needs no citation; Zhang's role here is
# only to justify choosing five seeds rather than three BEFORE the variance
# was known.
# why: so the comparison a reader should draw is between arms, not against the
# literature. Five seeds was chosen to resolve a 2-3 point effect and the
# effect it had to resolve turned out to be +0.038 AP against tfidf+lr at
# roughly 4x the seed sd. Against embed+mlp, which is also a five-member
# ensemble, it is +0.076 ensemble-to-ensemble. Comparing this arm's ENSEMBLE
# score against a single tfidf+lr fit inflates the gap to +0.052 and is not a
# like-for-like architecture comparison; do not quote that number.
N_SEEDS = 5

# why: a ceiling on windows per paragraph, so one pathological row cannot
# exhaust memory. The longest paragraph in the frozen slice is 34,011
# wordpieces, which is 134 windows, so this cap is NOT reached on any current
# data and changes no reported number. It exists because `segment.py` splits
# on blank lines only and nothing bounds a "paragraph" upstream.
CHUNK_CAP = 256

# why: this family must honour the SAME feature-extraction contract as every
# other arm (DECISIONS.md R-39). `clean.py` creates `[REDACTED]` for human
# annotators and states that feature extraction has to remove it again. This
# module takes RAW TEXT rather than going through `embed_mlp.encode`, so the
# stripping applied there does not reach it -- without this the fine-tune
# would be the only family still reading the token, and any advantage it
# posted would be partly that.
# why: measured on this corpus, the token is both a label leak and a SOURCE
# cue. It appears in 3.3% of val_real rows at a 4.58x label lift (prevalence
# 0.586 against 0.128) and 7.9% of frozen test rows at 1.91x -- and in ZERO
# rows of synthetic_train and edgar_train. So a mixed-training arm can use it
# to recognise "this is a real exhibit paragraph", and real exhibits carry far
# more positives than EDGAR's structural zero. That is the shortcut U-1 and
# R-1 named, available to any arm that reads the raw token.
# why: applied in BOTH `fit` and `member_row_scores`, because stripping at
# training time alone would leave the token in at inference and change the
# input distribution between the two.
STRIP_PLACEHOLDERS = True


def _prepare(texts, strip: bool = STRIP_PLACEHOLDERS) -> list[str]:
    """Apply the feature-extraction contract to raw paragraph text.

    Args:
        texts: Paragraph strings, or anything str() accepts.
        strip: Remove `[REDACTED]` placeholders. False only to study the
            token's effect deliberately.

    Returns:
        The strings this family actually trains and scores on.
    """
    if not strip:
        return [str(t) for t in texts]
    return [strip_redaction_placeholders(str(t)) for t in texts]

# The three context-window policies, scored from identical weights.
#
# why: "windows" is the arm. The other two exist because the only controlled
# comparison in the literature disagrees with it, and that disagreement is
# settled on our data rather than by citation. Sun et al. (2019) measured
# truncation against chunk-and-pool on IMDb and Sogou: head-only 5.63/2.58
# test error, tail-only 5.44/3.17, head+tail(128+382) 5.42/2.43, against
# hierarchical mean-pool 5.89/2.83, max-pool 5.71/2.47 and self-attention
# 5.49/2.65. Every chunking variant lost to head+tail there.
# why: it does not follow that head+tail wins HERE, and the reason is specific
# and measured. On this corpus truncation is CONFOUNDED WITH THE LABEL: rows
# too long for a 256-token window are 0.617 positive against 0.260 for the
# rest (at 512, 0.568 against 0.301). Sun et al.'s benchmarks had no such
# confound, so there truncation was merely lossy, while here it is a BIASED
# estimator that discards the positive class preferentially. Running all three
# from the same weights and seeds turns the disagreement into a measurement.
WINDOW_MODES = ("windows", "head", "head_tail")

# why: 128 head + 126 tail, the proportions of Sun et al.'s 128+382 of 512
# scaled to a 254-token content budget. Not tuned; taken from the source so
# the comparison is to their recipe and not to a variant of our own.
HEAD_TAIL_SPLIT = 128


def _resolve_device(explicit: str | None = None) -> str:
    """Pick the device: the caller's choice, else MPS, else CPU.

    Args:
        explicit: Device string to use unconditionally, or None to detect.

    Returns:
        A torch device string: "mps" on Apple silicon with Metal available,
        otherwise "cpu". CUDA is never auto-selected because this project has
        only ever run on an M-series Mac; pass it explicitly if that changes.
    """
    import torch

    if explicit:
        return explicit
    return "mps" if torch.backends.mps.is_available() else "cpu"


def epochs_for(n_rows: int, batch_size: int = BATCH_SIZE,
               step_budget: int = STEP_BUDGET) -> int:
    """Epochs needed to spend roughly `step_budget` optimiser steps.

    Args:
        n_rows: Training rows in the arm.
        batch_size: Rows per optimiser step.
        step_budget: Target number of steps.

    Returns:
        An epoch count in [MIN_EPOCHS, MAX_EPOCHS]. Small arms get many
        epochs so that every arm receives a comparable amount of
        optimisation; see STEP_BUDGET for why the budget is in steps.
    """
    steps_per_epoch = max(1, math.ceil(n_rows / batch_size))
    return int(min(MAX_EPOCHS,
                   max(MIN_EPOCHS, math.ceil(step_budget / steps_per_epoch))))


def _windows(ids: list[int], width: int, cap: int = CHUNK_CAP) -> list[list[int]]:
    """Split a token-id list into consecutive windows of at most `width`.

    Args:
        ids: Wordpiece ids WITHOUT special tokens.
        width: Maximum content tokens per window (`max_length` minus [CLS]
            and [SEP]).
        cap: Maximum windows to return; any tail beyond it is dropped.

    Returns:
        A list of at least one window. An empty input yields one empty window,
        so every row still produces a score rather than vanishing from the
        output array.
    """
    # why: NON-overlapping, with stride equal to width. Overlapping windows
    # would score boundary text twice, and because windows are combined with a
    # MAX (see `member_row_scores`) a duplicated span would get two chances to
    # set the row's maximum -- inflating the flag rate on long paragraphs
    # specifically, which is the opposite of what this windowing is for.
    if not ids:
        return [[]]
    return [ids[i:i + width] for i in range(0, len(ids), width)][:cap]


def _policy_chunks(ids: list[int], width: int, mode: str) -> list[list[int]]:
    """Apply a context-window policy to one row's token ids.

    Args:
        ids: Wordpiece ids WITHOUT special tokens.
        width: Content tokens per window.
        mode: One of `WINDOW_MODES`.

    Returns:
        The list of content windows to score for this row.

    Raises:
        ValueError: If `mode` is not in `WINDOW_MODES`.
    """
    if mode == "windows":
        return _windows(ids, width)
    if mode == "head":
        return [ids[:width]]
    if mode == "head_tail":
        if len(ids) <= width:
            return [ids]
        # why: ONE window holding the head and the tail joined, not two
        # windows max-pooled. Sun et al.'s head+tail is a single truncated
        # input; scoring the two halves separately and taking a max would be a
        # different method with this project's own max-pooling bolted on, and
        # would not be the recipe being compared against.
        tail = width - HEAD_TAIL_SPLIT
        return [ids[:HEAD_TAIL_SPLIT] + ids[-tail:]]
    raise ValueError(f"unknown window mode {mode!r}; choose from {WINDOW_MODES}")


class FineTunedEncoder(ClassifierMixin, BaseEstimator):
    """MiniLM fine-tuned end-to-end, scored over the whole paragraph.

    Unlike `SeedAveragedMLP`, which trains a head on frozen embeddings, this
    updates every encoder weight. It therefore carries roughly 230 times the
    trainable parameters (22.7M against ~98k) on the same few thousand
    paragraphs, which is the point of running it and also why the real-only
    arm is reported as a capacity demonstration rather than a result.
    """

    def __init__(
        self,
        encoder: str = "minilm",
        seed: int = SEED,
        epochs: int | None = None,
        step_budget: int = STEP_BUDGET,
        learning_rate: float = LEARNING_RATE,
        batch_size: int = BATCH_SIZE,
        max_length: int = MAX_LENGTH,
        n_seeds: int = N_SEEDS,
        device: str | None = None,
        verbose: bool = True,
        strip_placeholders: bool = STRIP_PLACEHOLDERS,
    ):
        """Store hyper-parameters. Nothing is validated, loaded or fitted.

        Args:
            encoder: Key into `embed_mlp.ENCODERS`.
            seed: Base seed; member i trains with `seed + i`, matching
                `SeedAveragedMLP`'s convention so the two ensembles' seeds
                line up.
            epochs: Fixed epoch count, or None to derive one per arm from
                `step_budget` via `epochs_for`. None is the reportable
                setting; a fixed value is for smoke tests.
            step_budget: Target optimiser steps per member when `epochs` is
                None.
            learning_rate: Peak AdamW step size, after warmup.
            batch_size: Rows per optimiser step.
            max_length: Wordpieces per window, including [CLS] and [SEP].
            n_seeds: Members to train.
            device: Passed to torch; None detects MPS then CPU.
            verbose: Print per-epoch mean loss, so a divergence on a long
                unattended run is visible in the log rather than silent.
            strip_placeholders: Remove `[REDACTED]` before tokenising, which
                is the documented feature-extraction contract (R-39). Pass
                False only to measure the token's effect deliberately.
        """
        self.encoder = encoder
        self.seed = seed
        self.epochs = epochs
        self.step_budget = step_budget
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_length = max_length
        self.n_seeds = n_seeds
        self.device = device
        self.verbose = verbose
        self.strip_placeholders = strip_placeholders

    def fit(self, X, y, sample_weight=None):
        """Fine-tune `n_seeds` members on the same rows, differing only in seed.

        Args:
            X: Paragraph strings, length n.
            y: Binary labels, shape (n,).
            sample_weight: Per-row loss weights, shape (n,), normally from
                `embed_mlp.class_weights` so that class balancing and the
                up-weighting of scarce real paragraphs match the MLP arm
                exactly. None weights every row at 1.0.

        Returns:
            self, fitted. Sets `members_`, `tokenizer_`, `classes_`,
            `epochs_used_`, `steps_per_member_`, `train_clipped_fraction_`
            and `final_loss_`.

        Raises:
            ValueError: If `encoder` is not a key of `ENCODERS`.
        """
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )

        if self.encoder not in ENCODERS:
            raise ValueError(
                f"unknown encoder {self.encoder!r}; choose from {sorted(ENCODERS)}")

        texts = _prepare(X, self.strip_placeholders)
        y = np.asarray(y).astype(int)
        w = (np.ones(len(y), dtype=float) if sample_weight is None
             else np.asarray(sample_weight, dtype=float))
        self.classes_ = np.array([0, 1])

        model_name = ENCODERS[self.encoder]
        dev = _resolve_device(self.device)
        self.tokenizer_ = AutoTokenizer.from_pretrained(model_name)

        # why: HEAD TRUNCATION at training time, while inference windows the
        # whole paragraph. The asymmetry is deliberate and is the design
        # choice here a reader should challenge first, so: windowing the
        # TRAINING rows would split one long positive paragraph into many
        # windows and label every one of them positive, when the confidential
        # sentence sits in only one. That injects label noise into exactly the
        # minority class, and more of it into the longest rows. Max-pooling at
        # INFERENCE has no such problem, because it aggregates scores and never
        # invents a label. The measured cost of truncating training rows is
        # small (see MAX_LENGTH: 0.0% / 7.4% / 6.7% of rows by arm).
        enc = self.tokenizer_(texts, truncation=True, max_length=self.max_length,
                              padding="max_length", return_tensors="pt")
        full = self.tokenizer_(texts, add_special_tokens=True)["input_ids"]
        self.train_clipped_fraction_ = float(
            np.mean([len(i) > self.max_length for i in full]))

        ds = TensorDataset(enc["input_ids"], enc["attention_mask"],
                           torch.tensor(y), torch.tensor(w, dtype=torch.float))

        n_epochs = (self.epochs if self.epochs is not None
                    else epochs_for(len(texts), self.batch_size, self.step_budget))
        self.epochs_used_ = int(n_epochs)
        steps_per_epoch = max(1, math.ceil(len(texts) / self.batch_size))
        self.steps_per_member_ = int(steps_per_epoch * n_epochs)

        self.members_, self.final_loss_ = [], []
        for i in range(self.n_seeds):
            torch.manual_seed(self.seed + i)
            np.random.seed(self.seed + i)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=2).to(dev)
            model.train()

            # why: a seeded generator, so member i's SHUFFLE is reproducible
            # and differs from member j's. Without it every member would see
            # the same batch order and differ only in head init, understating
            # the seed variance this ensemble exists to report.
            g = torch.Generator()
            g.manual_seed(self.seed + i)
            loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True,
                                generator=g, drop_last=False)

            opt = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)
            total = max(1, len(loader) * n_epochs)
            sched = get_linear_schedule_with_warmup(
                opt, int(WARMUP_FRACTION * total), total)

            losses = []
            for epoch in range(n_epochs):
                losses = []
                for ids, mask, labels, weights in loader:
                    ids, mask = ids.to(dev), mask.to(dev)
                    labels, weights = labels.to(dev), weights.to(dev)
                    opt.zero_grad()
                    logits = model(input_ids=ids, attention_mask=mask).logits
                    # why: per-ROW weighted cross-entropy, computed by hand
                    # with reduction="none" rather than passing `weight=` to
                    # the loss. `weight=` takes one scalar per CLASS and so
                    # cannot express the real-paragraph up-weighting, which is
                    # per row and multiplies with the class balancing
                    # (`class_weights` returns the product). The class form
                    # would silently drop the real_multiplier and make this
                    # arm incomparable with the MLP arm.
                    per_row = torch.nn.functional.cross_entropy(
                        logits, labels, reduction="none")
                    loss = (per_row * weights).sum() / weights.sum()
                    loss.backward()
                    # why: gradient clipping at 1.0, the published BERT
                    # fine-tuning default. Load-bearing because this runs
                    # unattended over four arms and five seeds; one divergent
                    # step would otherwise leave a silently useless member.
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    losses.append(float(loss.detach().cpu()))
                if self.verbose:
                    print(f"      seed {self.seed + i} epoch {epoch + 1}/"
                          f"{n_epochs} loss {np.mean(losses):.4f}", flush=True)

            self.final_loss_.append(float(np.mean(losses)) if losses else float("nan"))
            model.eval()
            self.members_.append(model)
        return self

    def member_row_scores(self, X, mode: str = "windows") -> np.ndarray:
        """Positive-class probability per member per row, before averaging.

        Args:
            X: Paragraph strings, length n.
            mode: A context-window policy from `WINDOW_MODES`.

        Returns:
            float array of shape (n_members, n) in [0, 1]. The ensemble score
            is this array's mean over axis 0; the per-member rows are what
            the seed-variance table is computed from.

        Raises:
            ValueError: If `mode` is not in `WINDOW_MODES`.
        """
        import torch

        texts = _prepare(X, self.strip_placeholders)
        width = self.max_length - 2  # why: room for [CLS] and [SEP].
        cls, sep = self.tokenizer_.cls_token_id, self.tokenizer_.sep_token_id
        pad = self.tokenizer_.pad_token_id
        dev = _resolve_device(self.device)

        # Flatten every row's windows into one batchable list, remembering
        # which row each window came from.
        flat, owner = [], []
        for row, text in enumerate(texts):
            ids = self.tokenizer_(text, add_special_tokens=False)["input_ids"]
            for chunk in _policy_chunks(ids, width, mode):
                flat.append([cls] + chunk + [sep])
                owner.append(row)
        owner = np.asarray(owner)

        per_member = []
        for model in self.members_:
            probs = np.empty(len(flat), dtype=float)
            with torch.no_grad():
                for start in range(0, len(flat), 64):
                    batch = flat[start:start + 64]
                    pad_to = max(len(b) for b in batch)
                    ids = torch.tensor([b + [pad] * (pad_to - len(b)) for b in batch])
                    mask = torch.tensor([[1] * len(b) + [0] * (pad_to - len(b))
                                         for b in batch])
                    logits = model(input_ids=ids.to(dev),
                                   attention_mask=mask.to(dev)).logits
                    probs[start:start + len(batch)] = (
                        torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())

            # why: MAX over a row's windows, not mean. The label asks whether
            # the paragraph CONTAINS confidential information, an existential
            # claim over its spans, so the aggregation matching the label
            # definition is the strongest window. A mean would let a long
            # paragraph dilute one genuinely confidential sentence below any
            # threshold -- and since long paragraphs here are disproportionately
            # positive (0.617 against 0.260), a mean would suppress the
            # positive class specifically. Under "head" and "head_tail" there
            # is one window per row, so the max is a no-op and the three modes
            # differ only in what text reaches the model.
            row_max = np.zeros(len(texts), dtype=float)
            np.maximum.at(row_max, owner, probs)
            per_member.append(row_max)

        return np.asarray(per_member)

    def predict_proba(self, X) -> np.ndarray:
        """Two-column class probabilities, reading every token of every row.

        Args:
            X: Paragraph strings, length n.

        Returns:
            float array of shape (n, 2); column 1 is the positive class.
        """
        # why: the whole paragraph is scored, in windows, rather than its first
        # 256 wordpieces. Without this the fine-tune would be the only family
        # in the comparison unable to see its whole input -- TF-IDF reads every
        # token -- and truncation here is CONFOUNDED WITH THE LABEL: rows too
        # long for the window run 0.617 positive against 0.260 for the rest, so
        # head truncation blinds the model to the positive class and any loss
        # it then posted would be a context-window artifact misread as evidence
        # about architecture. Measured cost of full coverage: 2.2x rows in
        # windows on the test slice, 1.1x on the EDGAR slice.
        p1 = self.member_row_scores(X, mode="windows").mean(axis=0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        """Hard labels at 0.5. Present for the estimator API; unused here.

        Args:
            X: Paragraph strings, length n.

        Returns:
            int array of shape (n,). Every reported number in this project
            thresholds `predict_proba` at an RCPS-calibrated operating point
            instead, so this is never what gets scored.
        """
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TruncationView:
    """An already-fitted `FineTunedEncoder` re-scored under another policy.

    Trains nothing and holds no weights of its own. It exists so the cost of
    the context window is reported as a measured ablation beside the windowed
    arm, from the SAME weights and seeds: any gap between the two is
    attributable to the policy alone, with model, data and threshold procedure
    held fixed.
    """

    def __init__(self, fitted: FineTunedEncoder, mode: str = "head"):
        """Wrap a fitted encoder with a context-window policy.

        Args:
            fitted: A `FineTunedEncoder` on which `fit` has already run.
            mode: A policy from `WINDOW_MODES` other than "windows".
        """
        self.fitted = fitted
        self.mode = mode

    def predict_proba(self, X) -> np.ndarray:
        """Two-column probabilities under this view's window policy.

        Args:
            X: Paragraph strings, length n.

        Returns:
            float array of shape (n, 2); column 1 is the positive class.
        """
        p1 = self.fitted.member_row_scores(X, mode=self.mode).mean(axis=0)
        return np.column_stack([1.0 - p1, p1])
