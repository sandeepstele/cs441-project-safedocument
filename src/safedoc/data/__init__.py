"""Data acquisition: one module per corpus, each stopping at raw text.

Modules
-------
``ucsf``       UCSF Industry Documents Library (McKinsey, Mallinckrodt). Real
               internal email and Word memos. **Training and validation only.**
``exhibits``   Antitrust trial exhibits (U.S. v. Google 2020 and 2023,
               FTC v. Microsoft). Real internal documents from a different
               industry and host. **The headline test slice** plus ``val_real``.
``edgar``      SEC EDGAR 10-K sections. The real public negative class.
``synthetic``  Generated factsheet-and-document pairs (see that package).

Why the test set comes from exhibits and not from UCSF (decision F-1,
``docs/DECISIONS.md``): UCSF's opioid archive was packaged into an ML benchmark
(OIDA-QA, November 2025) whose paper names no collections, so any McKinsey or
Mallinckrodt document could be inside it. That is harmless for training and
disqualifying for a test set under the course's "raw source" rule. No ML
dataset is known to be built on the antitrust exhibits.

Boundary every module in here respects
--------------------------------------
These modules produce **raw document text plus a manifest** and nothing else.
They do not clean, strip production stamps, or segment into paragraphs:
``safedoc.text`` owns that, and the report's marker ablation depends on the
stamps still being present in the raw text. ``edgar`` is the one exception --
its filings carry no litigation artifacts, so it calls
``safedoc.text.segment`` directly.

Artifacts
---------
``data/raw/ucsf/<doc_id>.ocr``                  raw text (gitignored)
``data/raw/exhibits/<case>/<exhibit_id>.pdf``   downloaded PDFs (gitignored)
``data/manifests/ucsf_documents.jsonl``         committed
``data/manifests/exhibit_documents.jsonl``      committed
``data/processed/edgar_*.parquet``              paragraph records (gitignored)

Who calls these: ``scripts/10_fetch_ucsf.py``, ``scripts/11_fetch_exhibits.py``,
``scripts/12_fetch_edgar.py``, ``scripts/20_generate_synthetic.py``. Nothing
imports a fetcher at library level.

Privacy, and it is why the manifests exist
------------------------------------------
The documents reached the public through discovery but were written as private
internal correspondence. They contain **real employees' names, work email
addresses and phone numbers**. The corpus stays off public repositories; what
is published is document IDs, paragraph offsets, labels, sha256 checksums and
these download scripts -- never bulk text. The manifests are the substitute
for shipping the corpus: a reader re-downloads from the same IDs and proves
byte-for-byte that they reconstructed what the results were computed on.
"""
