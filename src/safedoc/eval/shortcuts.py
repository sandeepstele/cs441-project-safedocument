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

# --- Text quality ------------------------------------------------------------

# Patterns measured on 51,091 tokens of real extracted exhibit text, not
# assumed. An earlier version of this module looked for "Windovvs" and
# "goog1e" on the strength of a single reported sample; those forms occur 1
# and 3 times respectively in the corpus, while spurious intra-word spaces
# occur 561 times and digits inside alphabetic words 96 times. Measuring first
# changed which features this proxy is built on.
_DIGIT_IN_WORD = re.compile(r"\b[A-Za-z]+[0-9][A-Za-z]+\b")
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
    """OCR-noise proxy for each slice, as a table for the report."""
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
    """
    texts = df["text"].astype(str).tolist()
    y = df[target].astype(str).to_numpy()
    if len(np.unique(y)) < 2:
        return {"auc": None, "note": f"only one {target} present"}

    pipe = _lexical_pipe(seed)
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
    """
    X = np.column_stack([
        df["text"].astype(str).str.len(),
        df["text"].astype(str).str.split().str.len(),
    ])
    y = df["label"].astype(int).to_numpy()
    folds = list(grouped_folds(df, n_splits=4, seed=seed))
    proba = cross_val_predict(
        LogisticRegression(max_iter=1000, random_state=seed), X, y, cv=folds,
        method="predict_proba")[:, 1]
    return {"auc": float(roc_auc_score(y, proba))}


def keyword_only(df: pd.DataFrame) -> dict:
    """How far does a bag of obvious confidentiality words get?"""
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
        "passes": bool(0.42 <= auc <= 0.58),
        "note": "AUC must sit near 0.5; anything higher means the harness leaks",
    }


def marker_ablation(df: pd.DataFrame, model, *, threshold: float) -> dict:
    """Score with author-typed confidentiality words masked out.

    Those words are a legitimate signal in real use — a user's documents do
    contain them — but they leak the label in evaluation, and they are weaker
    evidence than they look: trusting such a phrase alone gave 57% precision in
    one study of internal documents. The honest treatment is to report both.
    """
    from safedoc.models.keyword import DEFAULT_KEYWORDS

    pattern = re.compile(
        "|".join(re.escape(k) for k in DEFAULT_KEYWORDS), re.IGNORECASE
    )
    masked = df["text"].astype(str).str.replace(pattern, "[MASKED]", regex=True)
    y = df["label"].astype(int).to_numpy()

    def _recall(texts):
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
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(max_iter=1000, random_state=seed)),
    ])


def run_battery(df: pd.DataFrame, *, seed: int = SEED) -> pd.DataFrame:
    """Every probe that can run before a model exists. Run pre-freeze."""
    results = [
        {"probe": "source_probe", **source_probe(df, seed=seed)},
        {"probe": "length_only", **length_only(df, seed=seed)},
        {"probe": "keyword_only", **keyword_only(df)},
        {"probe": "label_shuffle_control", **label_shuffle_control(df, seed=seed)},
    ]
    return pd.DataFrame(results)
