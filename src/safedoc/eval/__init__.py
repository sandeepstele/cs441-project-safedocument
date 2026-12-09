"""Measurement: the metrics, the intervals, the tests, and the honesty checks.

What this package answers
-------------------------
"How well does a model detect confidential paragraphs, and how much of that
number should anyone believe?" The second half is why this package is as large
as it is: the test set is small and its paragraphs cluster inside documents, so
a bare point estimate here is not a result.

Modules
-------
``metrics``      Per-slice confusion counts and rates (``evaluate_slice``),
                 F-beta, per-category recall, document-level sensitivity, and
                 threshold selection -- including ``rcps_threshold``, the
                 lower-confidence-bound rule that fixes the operating point.
``bootstrap``    Document-level (cluster) resampling. Supplies every interval
                 in the report, plus the Wilson interval reported beside it as
                 the labelled independence reference.
``significance`` Model-vs-model comparison: document-level approximate
                 randomization (primary), McNemar (secondary, with its
                 assumption stated), Holm over five pre-declared comparisons,
                 measured intra-document correlation and effective n.
``shortcuts``    Crippled baselines and leakage probes. Asks whether a good
                 score could have come from text quality, length, or source
                 rather than from confidentiality.
``strip_audit``  The opposite failure: bounding how much real content the
                 cleaner destroyed. Needs no labels, which is the point.
``report``       Writes every table twice, as CSV for the record and markdown
                 for the report.

Nothing here reads a dataset off disk. Modules take a schema-conformant
DataFrame or plain arrays and return DataFrames, dicts or floats. The only
module that writes files is ``report``, into ``results/tables/``.

Who calls it
------------
``scripts/50_train_evaluate.py`` (headline run), ``scripts/55_training_mix.py``
(the central synthetic-vs-real experiment), ``scripts/56_shortcut_battery.py``,
``scripts/45_agreement.py`` and several earlier corpus-summary scripts (for
``report.save_table`` alone). ``safedoc.labeling.agreement`` imports
``bootstrap`` for its kappa interval. ``tests/test_eval_statistics.py`` and
``tests/test_effective_n.py`` pin the statistical behaviour.

Decisions baked into this package
---------------------------------
* **Slices are never pooled.** Precision and average precision move with class
  prevalence, so a synthetic number and a real number are not commensurable
  and their average describes no population. Every table carries prevalence
  beside every rate.
* **The clustered interval is the headline; the independence interval is a
  labelled reference.** Decision F-4 in ``docs/DECISIONS.md``, driven by a
  simulation in which nominal 95% Wilson intervals covered the truth about 75%
  of the time at this project's shape of data.
* **The threshold is frozen on real validation paragraphs and then applied
  once** (F-5). Anything read off a test curve is an oracle diagnostic and is
  labelled as one (``metrics.oracle_threshold``).
* **The headline is a measurement, not a certification.** R-10 measured an
  intra-document correlation of 0.631 and an effective n of 187 of 280, at
  which certifying recall >= 0.90 would require a measured 0.941. The report
  must state the point estimate with its interval and say the slice cannot
  establish the floor.

# why: ``significance`` has no importer in ``scripts/`` -- only
# ``intraclass_correlation`` and ``minimum_detectable_difference`` are wired
# in, by ``scripts/55_training_mix.py``. No production script computes a
# p-value, and the R-9 headline table reports intervals only. The
# randomization test, McNemar and the Holm correction are implemented and
# covered by tests but have never produced a reported number, so do not
# assume a "significant" claim in the write-up came from this package.
"""
