"""SafeDocument: paragraph-level detection of confidential business information.

What the package is
-------------------
A library, not a pipeline. Nothing here runs on import; the ordered stages
live in ``scripts/`` (``10_fetch_ucsf.py`` ... ``60_demo.py``) and import these
subpackages. The question the project answers: given one pasted paragraph of
business text, is it unreleased confidential business information in one of the
six categories fixed in :data:`safedoc.config.CONFIDENTIAL_CATEGORIES`?

Subpackages
-----------
``config``      paths, seed (441), credentials, the frozen slice and source vocabularies.
``schema``      the one paragraph schema every source conforms to, plus ``validate()``.
``data``        acquisition: UCSF IDL, antitrust trial exhibits, SEC EDGAR, synthetic.
``text``        cleaning, paragraph segmentation, entity masking.
``labeling``    LLM-assisted annotation and human agreement.
``models``      keyword rule, TF-IDF + logistic regression, frozen-encoder MLP, fine-tuned encoder.
``eval``        metrics, bootstrap, significance, shortcut probes, reporting.
``app``         the Gradio demo.

Artifacts the package produces (written by ``scripts/``, not on import)
-----------------------------------------------------------------------
``data/manifests/ucsf_documents.jsonl``      committed: document IDs, provenance, sha256.
``data/manifests/exhibit_documents.jsonl``   committed: exhibit IDs, artifact flags, sha256.
``data/raw/``                                raw document text and PDFs (gitignored).
``data/processed/paragraphs_exhibits.parquet``  real-internal paragraphs: ``val_real`` + ``test_real_internal``.
``data/processed/paragraphs_ucsf.parquet``      real-internal paragraphs: training.
``data/processed/edgar_*.parquet``              real-public paragraphs (label 0 by construction).
``results/tables/``, ``results/figures/``, ``results/logs/``  everything reported.

Privacy constraint, and it applies to every module here
-------------------------------------------------------
The real corpus is internal corporate email and memos produced in litigation.
It contains real employees' names, work email addresses and phone numbers,
written by people who never expected publication. Consequences, from
``CLAUDE.md`` and ``docs/DATA_STATEMENT.md``:

* the corpus stays **off public repositories** -- ``data/raw/`` and
  ``data/processed/`` are gitignored;
* what gets published is **document IDs, paragraph offsets, labels, checksums
  and the download scripts** -- never bulk text;
* hosted models may ANNOTATE these paragraphs but never SCORE them, and corpus text never enters an agent prompt (CLAUDE.md, ruled 2026-12-09 in DECISIONS.md R-20; the earlier absolute wording is superseded),
  and test paragraphs never go to a hosted API for any baseline;
* the frozen test set and the human-human reliability CSVs are not to be read,
  re-run or regenerated.
"""

__version__ = "0.1.0"
