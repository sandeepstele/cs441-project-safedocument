"""The canonical paragraph record.

Every data source — synthetic, UCSF, court exhibits, EDGAR — is normalised into
this one schema before anything downstream touches it. Writers produce JSONL or
Parquet with exactly these columns; readers assume nothing else.

Keeping one schema is what makes the group-aware splits trustworthy: `group_id`
is the single key that must never straddle a train/test boundary.

Produces the column contract (`COLUMNS`), the `Paragraph` record loaders build,
and the read/write/validate/coerce functions every stage boundary goes
through. Reads and writes `.parquet` or `.jsonl` shards at whatever path the
caller passes — the paths themselves live in `safedoc.config`.

Called by every loader under `safedoc.data` and `safedoc.text`, by the
`scripts/*.py` pipeline stages, and by `tests/test_schema.py` and
`tests/test_data_contract.py`.

Decision: DECISIONS.md F-3. `group_id` may never be null, all dtypes are
pandas nullable extension types, and `validate()` is called at every stage
boundary.

# why: ALL DTYPES ARE NULLABLE EXTENSION TYPES BECAUSE OF A REAL BUG, not as
# a style preference. `coerce()` used to declare numpy dtypes ("int32",
# "int8", "float32", "bool"), and it crashed on any partial frame: filling a
# missing column with pd.NA and casting to a non-nullable dtype raises, so
# `pd.NA.astype("int32")` took down manifest frames (IDs and labels, no text)
# and freshly segmented shards (text, no labels) alike. The fix was to move
# every declared dtype to its nullable counterpart — Int32, Int8, Float32,
# boolean, string — and to add `fill_derived()` so n_chars and n_words are
# computed from `text` after coercion instead of being required up front.
# Reverting any entry in COLUMNS to a numpy dtype reintroduces that crash.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

# --- Column contract ---------------------------------------------------------

# why: every value here is a pandas NULLABLE extension dtype (capital-I
# Int32/Int8, Float32, "boolean" not "bool", "string" not object). See the
# module docstring for the bug this fixed. Two consequences a reader will hit:
# an Int8 column holds pd.NA, so `df["label"] == 1` yields a boolean-extension
# Series with <NA> entries rather than False, and `.astype(int)` raises on a
# column that still has nulls — hence the `.dropna()` before every
# `.astype(int)` below.
# why: the dict is ordered and that order is the on-disk column order —
# `coerce` returns `df[list(COLUMNS)]`. Reordering entries reorders every
# shard written afterwards.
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
    # why: group_id is NOT doc_id. It is f"{company_id}||{document_family}",
    # where the family links documents sharing a normalised paragraph (see
    # scripts/30_build_paragraphs.py::assign_groups); for synthetic rows it is
    # the company, so every document and both members of every minimal pair
    # share one group. `validate` rejects nulls here because
    # `models.splits.assert_disjoint` skips null groups silently.
    "group_id": "string",
    # text
    "text": "string",          # cleaned, stamp-stripped; what models see
    "text_raw": "string",      # pre-cleaning, for audit and the marker ablation
    "n_chars": "Int32",
    "n_words": "Int32",
    # labels
    # why: Int8 and not boolean, precisely so there are THREE states — 1, 0
    # and <NA> for "not labelled yet". Most frames in this project are
    # partially labelled (the labelling budget never reached every paragraph;
    # see config.SLICES "unsampled"), so "unlabelled" has to be
    # representable and distinguishable from "labelled negative".
    "label": "Int8",           # 1 confidential, 0 not, <NA> unlabelled
    "label_category": "string",  # one of config.CONFIDENTIAL_CATEGORIES, or <NA>
    "label_source": "string",  # generator | judge | llm_a | llm_b | human_a |
                               # human_b | adjudicated | rule
    "label_confidence": "Float32",
    # diagnostics
    "has_author_marker": "boolean",  # author typed "confidential", "do not forward", ...
    "had_production_stamp": "boolean",  # a Bates/exhibit/stamp was stripped
    # why: fact_ids and meta are JSON-encoded STRINGS, not list/dict columns.
    # A column of Python objects does not survive a parquet round-trip with a
    # stable schema, and jsonl and parquet would disagree about the type.
    # Encoding to a string keeps the two formats byte-interchangeable, at the
    # cost of json.loads at every read site.
    "fact_ids": "string",      # synthetic only: JSON list of disclosed fact IDs
    "meta": "string",          # JSON blob, source-specific extras
}

# why: REQUIRED is every column, not a subset. `validate` demands all of them
# are PRESENT; nullability is what makes that affordable, since a stage that
# has no labels yet still carries the label columns as <NA>.
REQUIRED = tuple(COLUMNS)

# why: this tuple is the provenance of every label and `validate` rejects any
# value outside it. The split matters for a reported claim: only human_a /
# human_b support the inter-annotator reliability statistic, while llm_a /
# llm_b are a consistency check reported separately (DECISIONS.md P-2 — two
# deterministic decoders at temperature 0 have no sampling variability to
# measure). "adjudicated" is the gold column the test set is scored against.
LABEL_SOURCES = (
    "generator",     # the LLM that wrote the synthetic paragraph
    "judge",         # a different-family LLM relabelling blind
    "llm_a",         # LLM annotator A on real paragraphs
    "llm_b",         # LLM annotator B (different family) on real paragraphs
    "human_a",
    "human_b",
    "adjudicated",   # post-disagreement resolution; the gold column
    "rule",          # keyword rule, diagnostics only
    # why: SEPARATE from "rule", and the distinction is load-bearing rather
    # than cosmetic. "rule" means the keyword CLASSIFIER, and
    # `tests/test_data_contract.py` refuses it on any test paragraph because
    # scoring a model against labels the baseline produced is circular.
    # "public_by_construction" means a label that follows from provenance
    # alone: a paragraph taken from a filed SEC document is public because it
    # was published, which is a fact about where the text came from and not a
    # prediction about its content. The EDGAR slices carried "rule" and
    # tripped that test -- correctly, because neither the test nor a reader
    # could tell the two meanings apart from one string. Loosening the test
    # would have removed a real protection to fix a naming collision.
    "public_by_construction",
    # why: SEPARATE from "adjudicated", for the same reason "rule" and
    # "public_by_construction" are separate above -- one string must not carry
    # two meanings. "adjudicated" asserts that disagreements were RESOLVED,
    # which is what makes it the gold column. On the UCSF corpus they were
    # not: both annotators agreed on 575 of 648 paragraphs and the remaining
    # 73 are left NA rather than tie-broken (R-29, R-30). Calling those 575
    # "adjudicated" would claim a resolution process that never ran, and would
    # also put a train-slice source into the same vocabulary slot that
    # `tests/test_data_contract.py` uses to police the frozen headline slice.
    "annotator_agreement",
)


@dataclass(slots=True)
class Paragraph:
    """One paragraph. Construct these in loaders, then `to_frame` a list of them.

    The eight leading fields are mandatory; everything from `text_raw` down
    defaults, so a loader that has no labels yet can still build valid
    records. `n_chars` and `n_words` are properties, not fields — they are
    derived in `to_frame` and `fill_derived`, never stored on the record.

    Attributes mirror `COLUMNS` one-for-one except for those two derived
    counts and `meta`, which is a dict here and a JSON string in the frame.
    """

    # why: slots=True. These are constructed one per paragraph for a corpus in
    # the thousands, and __slots__ drops the per-instance __dict__. The
    # consequence worth knowing: no attribute can be monkey-patched onto a
    # Paragraph, so a loader that needs an extra field must put it in `meta`.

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
        """Default `text_raw` to `text` when the loader did not set it.

        Returns:
            None. Mutates `self.text_raw` in place.
        """
        # why: text_raw must never be empty, because the marker ablation and
        # the production-stamp audit read it as "the text before cleaning".
        # For a source that needed no cleaning (synthetic paragraphs) the
        # pre-cleaning text IS the text, so copying is correct — whereas an
        # empty text_raw would read as "cleaning deleted everything".
        # why: `if not self.text_raw` and not `is None`, so an empty string
        # from a loader is treated the same as omission.
        if not self.text_raw:
            self.text_raw = self.text

    @property
    def n_chars(self) -> int:
        """Character count of the cleaned `text`."""
        # why: counts `text`, not `text_raw` — it describes what the model
        # sees, so it must be measured after stamp stripping.
        return len(self.text)

    @property
    def n_words(self) -> int:
        """Whitespace-delimited word count of the cleaned `text`."""
        # why: plain `.split()`, so "state-of-the-art" is one word and "$4.5
        # million" is two. Deliberately not a tokeniser: this field only feeds
        # the minimum-length filter (`scripts/30_build_paragraphs.py
        # --min-words`, default 8) and the corpus description table, never a
        # model, so agreement with any model's tokenisation is irrelevant.
        return len(self.text.split())


def make_para_id(doc_id: str, para_idx: int) -> str:
    """Build the globally unique paragraph id.

    Args:
        doc_id: Document identifier, unique per source document.
        para_idx: 0-based position of the paragraph within that document.

    Returns:
        f"{doc_id}:p{para_idx:04d}" — the doc_id, a colon, "p", and the index
        padded to four digits.
    """
    # why: zero-padded to four digits so para_ids sort lexicographically into
    # document order. `models.splits.freeze_hash` sorts by para_id before
    # hashing, and the report quotes paragraph offsets, so a document with
    # more than 9,999 paragraphs would break both the sort and the digest's
    # readability. No document in this corpus comes close.
    # why: ":" as the separator, and nothing enforces that a doc_id contains
    # no colon. Splitting a para_id back into its parts is therefore only safe
    # with rsplit(":", 1), not split(":").
    return f"{doc_id}:p{para_idx:04d}"


def to_frame(paragraphs: list[Paragraph]) -> pd.DataFrame:
    """Build a schema-conformant DataFrame from Paragraph objects.

    Args:
        paragraphs: Records from a loader. May be empty — the result is then
            an empty frame with the right columns and dtypes.

    Returns:
        A DataFrame with exactly `COLUMNS`, in that order, already coerced to
        the declared nullable dtypes.

    Raises:
        TypeError: Propagated from `coerce` if a value cannot be cast.
    """
    import json

    rows = []
    for p in paragraphs:
        d = asdict(p)
        # why: asdict only sees FIELDS, and n_chars / n_words are properties,
        # so they have to be added by hand. Omit these two lines and the
        # columns arrive as <NA>; `fill_derived` would then recompute them at
        # write time, so the bug would be silent rather than fatal.
        d["n_chars"] = p.n_chars
        d["n_words"] = p.n_words
        # why: sort_keys=True makes the JSON byte-stable for a given dict, so
        # two runs that build the same metadata produce identical shards and a
        # diff of two outputs shows only real changes.
        # why: `or {}` collapses None to an empty object, so the column is
        # always valid JSON and every reader can json.loads unconditionally.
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

    Args:
        df: Any DataFrame. Missing declared columns are created as all-<NA>;
            columns not in `COLUMNS` are DROPPED without warning.

    Returns:
        A new DataFrame with exactly `COLUMNS`, in declared order, at the
        declared dtypes. The input is not modified.

    Raises:
        TypeError: If a present column cannot be cast to its declared dtype,
            naming the column, the target dtype and the underlying error.
    """
    # why: THIS IS THE FUNCTION THAT CARRIED THE BUG. With the old numpy
    # dtypes, the `pd.Series(pd.NA, dtype=dtype)` line below raised for every
    # missing int column — pd.NA cannot live in an int32 — so any partial
    # frame was unprocessable. The nullable dtypes in COLUMNS are what make
    # that line work. Do not "simplify" them back.
    # why: extra columns are dropped silently by the final `df[list(COLUMNS)]`
    # rather than rejected, because loaders routinely carry scratch columns
    # (scores, slice assignments, dedup flags) that must not reach disk. The
    # cost is that a typo'd column name vanishes without complaint; `validate`
    # catches the matching missing column instead.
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
    """Populate n_chars and n_words from `text` wherever they are missing.

    Args:
        df: Frame carrying at least `text`, `n_chars` and `n_words`.

    Returns:
        A new, re-coerced frame. Rows whose `text` is <NA> keep <NA> counts;
        rows whose counts are already set are left alone.

    Raises:
        KeyError: If `text`, `n_chars` or `n_words` is absent. Run `coerce`
            first, which creates them.
    """
    # why: this function exists because of the same bug as `coerce`. The
    # original design required n_chars and n_words at construction time, which
    # meant a frame loaded from a manifest (IDs and labels, no text) could not
    # be built at all. Deriving them here, after coercion, is what lets a
    # partial frame round-trip; `write` calls coerce then fill_derived in that
    # order for exactly this reason.
    # why: only MISSING values are filled — an existing count is never
    # recomputed. So a count that disagrees with its text (text edited after
    # the count was stored) is preserved, not corrected. If the cleaning step
    # ever rewrites `text` in place, the counts must be set to <NA> first or
    # they will be stale.
    df = df.copy()
    # why: guarded on text.notna() rather than filling 0, because 0 characters
    # and "we do not know" are different facts, and a 0 would pass the
    # minimum-word filter's comparison in the wrong direction.
    has_text = df["text"].notna()
    need_chars = has_text & df["n_chars"].isna()
    need_words = has_text & df["n_words"].isna()
    if need_chars.any():
        df.loc[need_chars, "n_chars"] = df.loc[need_chars, "text"].str.len()
    if need_words.any():
        df.loc[need_words, "n_words"] = df.loc[need_words, "text"].str.split().str.len()
    # why: re-coerced on the way out. Assigning into an Int32 column with .loc
    # can widen it to object or float64, and a Float32 n_chars would then be
    # written to parquet with the wrong type and fail the data contract test.
    return coerce(df)


def validate(df: pd.DataFrame, *, require_labels: bool = False) -> None:
    """Raise if `df` violates the contract. Call this at every stage boundary.

    Checks, in order: all columns present; para_id unique; para_id and doc_id
    non-null; group_id non-null; source, slice, label_category and
    label_source drawn from their declared vocabularies; label in {0, 1};
    optionally no unlabelled rows; and every positive carries a category.

    Args:
        df: Frame to check. Should already have been through `coerce`.
        require_labels: If True, also reject any <NA> label. Leave False for
            intermediate stages, where partial labelling is normal.

    Returns:
        None. The function's whole value is the exception it may raise.

    Raises:
        ValueError: On the first violation found, with up to five offending
            values quoted.
    """
    # why: a function-local import, to break a circular import — config does
    # not import schema, but keeping this at module level would make
    # `import safedoc.schema` pull in config's side effects (it creates
    # directories and loads .env at import time).
    # why: validates VOCABULARIES, not dtypes. `coerce` owns dtypes. Running
    # validate on an uncoerced frame can therefore pass and still write a
    # badly typed shard, which is why `write` always coerces first.
    # why: what is NOT checked, deliberately or otherwise: that para_idx is
    # contiguous within a doc_id, that n_chars/n_words match `text`, that a
    # group_id never spans two slices (that is `models.splits.assert_disjoint`
    # at scoring time, not a schema property), and that label_confidence is in
    # [0, 1].
    from safedoc.config import CONFIDENTIAL_CATEGORIES, SLICES, SOURCES

    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    if df["para_id"].duplicated().any():
        # why: head(5) and head(3) further down are error-message display
        # caps, not thresholds. Neither reports how many offenders there are
        # in total for duplicates (unlike the category check below, which
        # prints its count), so "e.g. [...]" may be the tip of a much larger
        # problem — count them yourself before concluding it is five rows.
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

    # why: dropna() before astype(int) is load-bearing, not defensive. `label`
    # is a nullable Int8 and `.astype(int)` raises on <NA>, so on any
    # partially labelled frame — the normal case — this line fails without
    # the dropna. Same pattern applies to every `.astype(int)` on a nullable
    # column in this codebase.
    labels = set(df["label"].dropna().astype(int))
    if labels - {0, 1}:
        raise ValueError(f"label must be 0 or 1, saw {sorted(labels)}")

    if require_labels and df["label"].isna().any():
        n = int(df["label"].isna().sum())
        raise ValueError(f"{n} rows are unlabelled but labels were required")

    # A positive label must name its category: the category breakdown is a
    # reported result, and a positive with no category is a labelling slip.
    # why: the reported result is per-category precision and recall over the
    # six confidential categories, which replaced the cut release-status twins
    # experiment (DECISIONS.md U-4). That table cannot be built if a positive
    # has no category, so this check protects a report section, not just
    # tidiness.
    # why: `df["label"] == 1` on a nullable Int8 yields <NA> for unlabelled
    # rows, so the mask is a nullable boolean carrying <NA> there (verified on
    # this project's pandas). `df[mask]` treats <NA> as False, which is what
    # makes this check skip unlabelled rows instead of flagging them. Casting
    # the mask with .astype(bool) or converting to numpy would turn those <NA>
    # into True and fail every partially labelled frame.
    pos_no_cat = df[(df["label"] == 1) & (df["label_category"].isna())]
    if len(pos_no_cat):
        raise ValueError(
            f"{len(pos_no_cat)} confidential paragraphs have no label_category, "
            f"e.g. {pos_no_cat['para_id'].head(3).tolist()}"
        )


def read(path) -> pd.DataFrame:
    """Read a parquet or jsonl shard and coerce it to the contract.

    Args:
        path: str or Path. Extension decides the reader: ".parquet", ".jsonl"
            (line-delimited) or ".json" (a single JSON array).

    Returns:
        A coerced, schema-conformant DataFrame.

    Raises:
        ValueError: If the extension is anything else.
        TypeError: Propagated from `coerce`.

    Note:
        Does NOT validate. A shard with an unknown `source` or a positive
        without a category reads back fine; call `validate` yourself if the
        caller depends on those invariants.
    """
    import pathlib

    path = pathlib.Path(path)
    # why: dispatch on the file extension rather than sniffing content,
    # because `write` chooses the format the same way. The two must agree, so
    # changing one means changing both.
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix in {".jsonl", ".json"}:
        df = pd.read_json(path, lines=path.suffix == ".jsonl")
    else:
        raise ValueError(f"unsupported extension: {path.suffix}")
    # why: coerce on the way in is what makes jsonl and parquet
    # interchangeable. JSON has no int8 or nullable types, so a jsonl round
    # trip returns label as float64 with NaN; coerce puts it back to Int8 with
    # <NA>. Without this line the same shard would behave differently
    # depending on which format it was saved in.
    return coerce(df)


def write(df: pd.DataFrame, path, *, validate_first: bool = True) -> None:
    """Coerce, fill derived counts, validate, and write a shard.

    Args:
        df: Frame to write. Extra columns are dropped by `coerce`.
        path: Destination. ".parquet" writes parquet; ANY other extension
            writes line-delimited JSON, including a bare filename.
        validate_first: Set False only for a deliberately non-conformant dump
            (a debug sample, a partially built stage).

    Returns:
        None.

    Raises:
        ValueError: From `validate`, before anything is written.
        TypeError: From `coerce`.

    Writes:
        `path`, creating parent directories as needed. Overwrites silently.

    Note:
        This writes DATA ONLY — no provenance sidecar. CLAUDE.md rule 5
        requires the git commit, input paths, parameters, timestamp and row
        count beside any artifact a number is traced to; the calling script
        (e.g. `scripts/30_build_paragraphs.py`) is responsible for writing
        that manifest, not this function.
        Corpus text stays off public repositories (CLAUDE.md hard
        constraints): the real corpus contains employees' names, emails and
        phone numbers. Check `.gitignore` covers any new destination.
    """
    import pathlib

    path = pathlib.Path(path)
    # why: coerce THEN fill_derived THEN validate, in that order, and the
    # order is the fix for the original bug. coerce creates any missing column
    # as <NA> at a nullable dtype; fill_derived can then compute n_chars and
    # n_words into those columns; validate finally checks a frame that is
    # already complete and correctly typed. Validating first would reject
    # every partial frame that this pipeline legitimately produces.
    df = coerce(df)
    df = fill_derived(df)
    if validate_first:
        validate(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        # why: index=False so the row index is never written. A written index
        # becomes a phantom column on read, and `coerce` would drop it
        # silently — but parquet schemas would then differ between shards.
        df.to_parquet(path, index=False)
    else:
        # why: the jsonl branch is the FALLBACK for every non-parquet
        # extension, not just ".jsonl" — unlike `read`, which raises on an
        # unknown extension. So `write(df, "out.txt")` succeeds and the
        # resulting file cannot be read back by `read`.
        df.to_json(path, orient="records", lines=True)
