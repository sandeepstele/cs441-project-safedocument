"""Text processing: the one cleaner, the one segmenter, and entity masking.

Modules
-------
``clean``      Production-artifact removal. Strips Bates numbers, exhibit
               stickers, page-level confidentiality stamps, redaction legends
               and archive provenance footers, while *preserving* author-typed
               confidentiality language. Records every removal so the stripping
               is auditable and ``had_production_stamp`` is set per paragraph.
``segment``    Paragraph segmentation and construction of
               ``safedoc.schema.Paragraph`` records, including ``group_id``
               (the anti-leakage key) and the near-duplicate hash.
``entities``   Masking of source-identifying organisations, products, emails,
               URLs and formulaic person names, for the source-probe ablation.

Order of use: ``segment.to_paragraphs`` takes *raw* document text, runs
``clean``'s document-level email surgery, splits into blocks, then calls
``clean.clean_block`` per block. Callers should not clean first and segment
after; ``text_raw`` and the per-paragraph flags depend on the pipeline doing
both in that order.

Reads: raw text under ``data/raw/`` via the ``safedoc.data`` manifests.
Produces (through ``scripts/30_build_paragraphs.py``):
``data/processed/paragraphs_exhibits.parquet`` and
``data/processed/paragraphs_ucsf.parquet``. Also called by
``safedoc.data.edgar``, ``safedoc.app.demo`` and ``safedoc.eval.strip_audit``.

The decision baked into this package
------------------------------------
Every internal document in this corpus reached the public through litigation,
and litigation artifacts correlate *perfectly* with the internal class --
only internal documents were produced in discovery. A model trained on
un-stripped text detects litigation production rather than confidentiality.
So all models consume ``Paragraph.text`` produced through ``clean``: identical
cleaning for every model is what makes the model comparison a comparison of
models. The measured consequences of individual rules are recorded as ``# why:``
comments beside them in ``clean.py``.

Privacy
-------
The text flowing through here is real internal corporate correspondence
containing real employees' names, email addresses and phone numbers. It stays
off public repositories and out of hosted-API prompts. Only document IDs,
paragraph offsets, labels and these scripts get published, never bulk text.
Note that ``clean``'s signature stripping removes contact lines as a
side-effect of removing a spurious cue -- it is not, and must not be relied on
as, a PII scrubber.
"""
