"""The canonical paragraph record.

Every data source — synthetic, UCSF, court exhibits, EDGAR — is normalised into
this one schema before anything downstream touches it. Writers produce JSONL or
Parquet with exactly these columns; readers assume nothing else.

Keeping one schema is what makes the group-aware splits trustworthy: `group_id`
is the single key that must never straddle a train/test boundary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

# --- Column contract ---------------------------------------------------------

COLUMNS: dict[str, str] = {
    # identity
    "para_id": "string",       # globally unique, f"{doc_id}:p{para_idx:04d}"
    "doc_id": "string",        # unique per source document
    "para_idx": "Int32",       # 0-based position within the document
    # provenance
    "source": "string",        # one of config.SOURCES
    "slice": "string",         # one of config.SLICES
    "company_id": "string",    # issuer / custodian / fictional company
    "doc_type": "string",      # email, memo, deck, 10-K item, press release, ...
    # grouping — the key that must not straddle splits
    "group_id": "string",
    # text
    "text": "string",          # cleaned, stamp-stripped; what models see
    "text_raw": "string",      # pre-cleaning, for audit and the marker ablation
    "n_chars": "Int32",
    "n_words": "Int32",
    # labels
    "label": "Int8",           # 1 confidential, 0 not, <NA> unlabelled
    "label_category": "string",  # one of config.CONFIDENTIAL_CATEGORIES, or <NA>
    "label_source": "string",  # generator | judge | llm_a | llm_b | human_a |
                               # human_b | adjudicated | rule
    "label_confidence": "Float32",
    # diagnostics
    "has_author_marker": "boolean",  # author typed "confidential", "do not forward", ...
    "had_production_stamp": "boolean",  # a Bates/exhibit/stamp was stripped
    "fact_ids": "string",      # synthetic only: JSON list of disclosed fact IDs
    "meta": "string",          # JSON blob, source-specific extras
}

REQUIRED = tuple(COLUMNS)

LABEL_SOURCES = (
    "generator",     # the LLM that wrote the synthetic paragraph
    "judge",         # a different-family LLM relabelling blind
    "llm_a",         # LLM annotator A on real paragraphs
    "llm_b",         # LLM annotator B (different family) on real paragraphs
    "human_a",
    "human_b",
    "adjudicated",   # post-disagreement resolution; the gold column
    "rule",          # keyword rule, diagnostics only
)


@dataclass(slots=True)
class Paragraph:
    """One paragraph. Construct these in loaders, then `to_frame` a list of them."""

    para_id: str
    doc_id: str
    para_idx: int
    source: str
    slice: str
    company_id: str
    doc_type: str
    group_id: str
    text: str
    text_raw: str = ""
    label: int | None = None
    label_category: str | None = None
    label_source: str | None = None
    label_confidence: float | None = None
    has_author_marker: bool | None = None
    had_production_stamp: bool | None = None
    fact_ids: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.text_raw:
            self.text_raw = self.text

    @property
    def n_chars(self) -> int:
        return len(self.text)

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def make_para_id(doc_id: str, para_idx: int) -> str:
    return f"{doc_id}:p{para_idx:04d}"


def to_frame(paragraphs: list[Paragraph]) -> pd.DataFrame:
    """Build a schema-conformant DataFrame from Paragraph objects."""
    import json

    rows = []
    for p in paragraphs:
        d = asdict(p)
        d["n_chars"] = p.n_chars
        d["n_words"] = p.n_words
        d["meta"] = json.dumps(d.get("meta") or {}, sort_keys=True)
        rows.append(d)
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    return coerce(df)


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Cast a DataFrame to the declared dtypes, filling missing columns.

    Every declared dtype is a pandas *nullable* extension type (Int32, Int8,
    Float32, boolean, string). That is deliberate: partial frames are normal
    here — a manifest carries IDs and labels but no text, a freshly segmented
    shard carries text but no labels — and a numpy int column cannot hold the
    resulting <NA>. Using nullable types throughout means any subset of
    columns round-trips without special-casing.
    """
    df = df.copy()
    for col, dtype in COLUMNS.items():
        if col not in df.columns:
            df[col] = pd.Series(pd.NA, index=df.index, dtype=dtype)
            continue
        try:
            df[col] = df[col].astype(dtype)
        except (TypeError, ValueError) as exc:  # pragma: no cover - diagnostic path
            raise TypeError(
                f"column {col!r} could not be cast to {dtype!r}: {exc}"
            ) from exc
    return df[list(COLUMNS)]


def fill_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Populate n_chars and n_words from `text` wherever they are missing."""
    df = df.copy()
    has_text = df["text"].notna()
    need_chars = has_text & df["n_chars"].isna()
    need_words = has_text & df["n_words"].isna()
    if need_chars.any():
        df.loc[need_chars, "n_chars"] = df.loc[need_chars, "text"].str.len()
    if need_words.any():
        df.loc[need_words, "n_words"] = df.loc[need_words, "text"].str.split().str.len()
    return coerce(df)


def validate(df: pd.DataFrame, *, require_labels: bool = False) -> None:
    """Raise if `df` violates the contract. Call this at every stage boundary."""
    from safedoc.config import CONFIDENTIAL_CATEGORIES, SLICES, SOURCES

    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    if df["para_id"].duplicated().any():
        dupes = df.loc[df["para_id"].duplicated(), "para_id"].head(5).tolist()
        raise ValueError(f"duplicate para_id, e.g. {dupes}")

    if df["para_id"].isna().any() or df["doc_id"].isna().any():
        raise ValueError("para_id and doc_id may not be null")

    if df["group_id"].isna().any():
        raise ValueError("group_id may not be null — group-aware splits depend on it")

    bad_source = set(df["source"].dropna()) - set(SOURCES)
    if bad_source:
        raise ValueError(f"unknown source(s): {sorted(bad_source)}")

    bad_slice = set(df["slice"].dropna()) - set(SLICES)
    if bad_slice:
        raise ValueError(f"unknown slice(s): {sorted(bad_slice)}")

    bad_cat = set(df["label_category"].dropna()) - set(CONFIDENTIAL_CATEGORIES)
    if bad_cat:
        raise ValueError(f"unknown label_category: {sorted(bad_cat)}")

    bad_src = set(df["label_source"].dropna()) - set(LABEL_SOURCES)
    if bad_src:
        raise ValueError(f"unknown label_source: {sorted(bad_src)}")

    labels = set(df["label"].dropna().astype(int))
    if labels - {0, 1}:
        raise ValueError(f"label must be 0 or 1, saw {sorted(labels)}")

    if require_labels and df["label"].isna().any():
        n = int(df["label"].isna().sum())
        raise ValueError(f"{n} rows are unlabelled but labels were required")

    # A positive label must name its category: the category breakdown is a
    # reported result, and a positive with no category is a labelling slip.
    pos_no_cat = df[(df["label"] == 1) & (df["label_category"].isna())]
    if len(pos_no_cat):
        raise ValueError(
            f"{len(pos_no_cat)} confidential paragraphs have no label_category, "
            f"e.g. {pos_no_cat['para_id'].head(3).tolist()}"
        )


def read(path) -> pd.DataFrame:
    """Read a parquet or jsonl shard and coerce it to the contract."""
    import pathlib

    path = pathlib.Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix in {".jsonl", ".json"}:
        df = pd.read_json(path, lines=path.suffix == ".jsonl")
    else:
        raise ValueError(f"unsupported extension: {path.suffix}")
    return coerce(df)


def write(df: pd.DataFrame, path, *, validate_first: bool = True) -> None:
    """Validate and write a shard."""
    import pathlib

    path = pathlib.Path(path)
    df = coerce(df)
    df = fill_derived(df)
    if validate_first:
        validate(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_json(path, orient="records", lines=True)
