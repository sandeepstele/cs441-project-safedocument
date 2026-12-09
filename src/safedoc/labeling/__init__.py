"""Where the gold labels on real paragraphs come from, and what they are worth.

What this package produces
--------------------------
The label column for every real paragraph, and the agreement statistics that
say how trustworthy it is. Through ``scripts/40_label_real.py`` and
``scripts/45_agreement.py`` it writes:

``data/interim/labels_<slice>_llm_a.jsonl``   annotator A's raw annotations.
``data/interim/labels_<slice>_llm_b.jsonl``   annotator B's raw annotations.
``results/tables/agreement_models_<slice>.{csv,md}``  the consistency check.
plus the human adjudication queue and the blind reliability sample.

What it reads
-------------
``data/processed/paragraphs_*.parquet`` (the segmented, cleaned corpus) and
``docs/labelling_guideline.md``, which is frozen at v1.1 and sent verbatim in
every annotation prompt.

Modules
-------
``annotate_llm``  Two LLM annotators from different model families, each
                  labelling every paragraph independently and blind to the
                  other, under the frozen guideline.
``agreement``     Cohen's kappa, raw agreement, positive-specific agreement,
                  the 2x2 table, the disagreement queue and the adjudication
                  sheet.

Who calls it
------------
``scripts/40_label_real.py`` (first pass), ``scripts/45_agreement.py``
(agreement and the adjudication queue), ``scripts/47_tiebreak.py`` (third
opinion on disagreements -- it reuses ``annotate_llm``'s private
``_load_guideline`` and ``_first_text_block``, so those two names are load
bearing outside this package despite the leading underscore).

The decision baked into this package, and it is the important one
-----------------------------------------------------------------
Agreement between two LLM annotators is **not** the project's reliability
coefficient, and this package keeps the two quantities physically separate.
Decision P-2 was revised the day it was made: two deterministic decoders at
temperature 0 have no sampling variability to measure, and their agreement
largely reflects shared pre-training rather than the clarity of the guideline.
The reported kappa comes from a blind human-human sample of at least 50
paragraphs (open question O-3); the model-model number is reported beside it,
labelled a consistency check. ``agreement.agreement_report`` forces the caller
to declare which of the two it is computing, and records that declaration in
its own output so a downstream table cannot blur them.

Kappa also misleads at low prevalence, so raw agreement, positive-specific
agreement and the full 2x2 table are always printed with it, and the
conventional verbal scales ("substantial", "moderate") are not used.

Privacy
-------
Real internal paragraphs ARE sent to hosted APIs here. That is a deliberate,
bounded exception to the project's rule, justified by these documents already
being public court and litigation records -- see ``annotate_llm``'s module
docstring. The exception does not extend anywhere else: synthetic generation
prompts use only SEC text as style exemplars, and no reliability-sample
paragraph is reconstructable once model labels have been seen.
"""
