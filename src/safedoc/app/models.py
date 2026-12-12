"""Build the demo's selectable local models and test references.

scripts/60_demo.py reads trusted models/*.joblib, training_mix_results.csv and
minilm_threshold_comparison.csv here. Each choice binds its own cutoff to
its published reference. R-49 presets share the same fitted MiniLM weights.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import joblib

from safedoc.config import TABLES
from safedoc.models.keyword import KeywordRule

LEXICAL = "tfidf+lr [real-only]"
MINILM = "finetune+minilm [real-only]"
KEYWORD = "keyword-rule"
NAMES = {
    LEXICAL: "TF-IDF + Logistic Regression",
    MINILM: "MiniLM · Original",
    "embed+mlp [real-only]": "Embeddings + MLP",
    KEYWORD: "Keyword rule",
}
# why: names distinguish R-49's three operating points in the selector.
PRESETS = {0.0042: "High recall", 0.207: "Balanced", 0.230: "Fewer alerts"}


@dataclass(frozen=True)
class Choice:
    """One local predictor with its starting threshold and test reference."""

    model: object
    encoder: str
    threshold: float
    reference: dict | None


def results(filename, dataset_column):
    """Read only internal exhibit measurements if the table is installed."""
    path = TABLES / filename
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as source:
        return [
            row for row in csv.DictReader(source) if row[dataset_column] == "test_real_internal"
        ]


def load_choices(folder: Path, encoder: str) -> dict[str, Choice]:
    """Load trusted bundles once, retaining legacy predictors and the keyword fallback."""
    tests = {row["model"]: row for row in results("training_mix_results.csv", "slice_name")}
    choices = {}
    for path in sorted(folder.glob("*.joblib")):
        bundle = joblib.load(path)
        if not isinstance(bundle, dict):
            bundle = {"model": bundle}
        arm = bundle.get("arm") or path.stem
        reference = tests.get(arm)
        cutoff = bundle.get("threshold")
        if cutoff is None:
            cutoff = float(reference["threshold"]) if reference else 0.5
        name = NAMES.get(arm, arm)
        if name in choices:
            name = f"{name} ({path.stem})"
        choice = Choice(bundle["model"], bundle.get("encoder") or encoder, float(cutoff), reference)
        choices[name] = choice
        if arm == MINILM:
            for row in results("minilm_threshold_comparison.csv", "dataset"):
                tau = float(row["threshold"])
                if tau in PRESETS:
                    choices[f"MiniLM · {PRESETS[tau]}"] = Choice(
                        choice.model, choice.encoder, tau, row
                    )
    # why: use the rule's actual any-marker cutoff, independent of installed bundles.
    rule = tests.get(KEYWORD)
    choices[NAMES[KEYWORD]] = Choice(
        KeywordRule().fit([]), encoder, float(rule["threshold"]) if rule else 0.5, rule
    )
    if NAMES[LEXICAL] in choices:
        first = choices.pop(NAMES[LEXICAL])
        choices = {NAMES[LEXICAL]: first, **choices}
    return choices
