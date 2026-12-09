"""Contract tests for the paragraph schema.

Every data source normalises into this record, so a regression here breaks
every downstream stage at once.
"""

from __future__ import annotations

import pandas as pd
import pytest

from safedoc import schema


def _minimal(**overrides) -> dict:
    base = dict(
        para_id="d1:p0000",
        doc_id="d1",
        group_id="d1",
        source="synthetic",
        slice="train",
        text="Revenue of $4.5 million, up 12% in Q3, not yet announced.",
        label=1,
        label_category="unreleased_financials",
    )
    base.update(overrides)
    return base


class TestCoerce:
    def test_partial_frame_round_trips(self):
        """A manifest carries IDs and labels but no text or offsets.

        Regression: numpy int32 columns cannot hold the <NA> that filling a
        missing column produces, so every declared dtype must be nullable.
        """
        partial = pd.DataFrame([_minimal()])[
            ["para_id", "doc_id", "group_id", "source", "slice", "label", "label_category"]
        ]
        out = schema.coerce(partial)
        assert list(out.columns) == list(schema.COLUMNS)
        assert out["para_idx"].isna().all()
        assert out["n_words"].isna().all()
        assert out["label_confidence"].isna().all()
        schema.validate(out)

    def test_all_numeric_dtypes_are_nullable(self):
        out = schema.coerce(pd.DataFrame([_minimal()]))
        for col in ("para_idx", "n_chars", "n_words", "label", "label_confidence"):
            assert isinstance(out[col].dtype, pd.api.extensions.ExtensionDtype), col

    def test_empty_frame(self):
        out = schema.coerce(pd.DataFrame())
        assert len(out) == 0
        assert list(out.columns) == list(schema.COLUMNS)


class TestDerived:
    def test_fills_counts_from_text(self):
        df = schema.coerce(pd.DataFrame([_minimal(text="one two three")]))
        filled = schema.fill_derived(df)
        assert int(filled["n_words"].iloc[0]) == 3
        assert int(filled["n_chars"].iloc[0]) == len("one two three")

    def test_does_not_overwrite_supplied_counts(self):
        df = schema.coerce(pd.DataFrame([_minimal(n_words=99)]))
        assert int(schema.fill_derived(df)["n_words"].iloc[0]) == 99


class TestValidate:
    def test_rejects_duplicate_para_id(self):
        df = schema.coerce(pd.DataFrame([_minimal(), _minimal()]))
        with pytest.raises(ValueError, match="duplicate para_id"):
            schema.validate(df)

    def test_rejects_null_group_id(self):
        """group_id is the anti-leakage key; a null one silently breaks splits."""
        df = schema.coerce(pd.DataFrame([_minimal(group_id=None)]))
        with pytest.raises(ValueError, match="group_id"):
            schema.validate(df)

    def test_rejects_unknown_source_and_slice(self):
        with pytest.raises(ValueError, match="unknown source"):
            schema.validate(schema.coerce(pd.DataFrame([_minimal(source="kaggle")])))
        with pytest.raises(ValueError, match="unknown slice"):
            schema.validate(schema.coerce(pd.DataFrame([_minimal(slice="holdout")])))

    def test_rejects_unknown_category(self):
        with pytest.raises(ValueError, match="unknown label_category"):
            schema.validate(schema.coerce(pd.DataFrame([_minimal(label_category="gossip")])))

    def test_positive_must_name_a_category(self):
        """A confidential paragraph with no category is a labelling slip, and
        the per-category recall breakdown is a reported result."""
        df = schema.coerce(pd.DataFrame([_minimal(label_category=None)]))
        with pytest.raises(ValueError, match="no label_category"):
            schema.validate(df)

    def test_negative_needs_no_category(self):
        schema.validate(schema.coerce(pd.DataFrame([_minimal(label=0, label_category=None)])))

    def test_require_labels_flag(self):
        df = schema.coerce(pd.DataFrame([_minimal(label=None, label_category=None)]))
        schema.validate(df)
        with pytest.raises(ValueError, match="unlabelled"):
            schema.validate(df, require_labels=True)


class TestIO:
    def test_parquet_round_trip_preserves_dtypes(self, tmp_path):
        p = tmp_path / "shard.parquet"
        schema.write(pd.DataFrame([_minimal()]), p)
        out = schema.read(p)
        schema.validate(out)
        assert int(out["n_words"].iloc[0]) == 11  # fixture text has 11 tokens
        assert out["label"].dtype == pd.Int8Dtype()

    def test_jsonl_round_trip(self, tmp_path):
        p = tmp_path / "shard.jsonl"
        schema.write(pd.DataFrame([_minimal()]), p)
        schema.validate(schema.read(p))

    def test_write_rejects_invalid(self, tmp_path):
        with pytest.raises(ValueError):
            schema.write(pd.DataFrame([_minimal(source="kaggle")]), tmp_path / "bad.parquet")


class TestParagraph:
    def test_text_raw_defaults_to_text(self):
        p = schema.Paragraph(
            para_id="d:p0000", doc_id="d", para_idx=0, source="synthetic", slice="train",
            company_id="c", doc_type="email", group_id="c", text="hello there friend",
        )
        assert p.text_raw == "hello there friend"

    def test_make_para_id_is_sortable(self):
        ids = [schema.make_para_id("d", i) for i in (0, 2, 10)]
        assert ids == sorted(ids)
        assert ids[0] == "d:p0000"
