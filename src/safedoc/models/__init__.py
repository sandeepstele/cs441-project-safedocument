"""Model definitions and the splitting rules they must be trained under.

Holds the four arms that appear in the results table — the keyword rule and
the two trivial corners (`keyword`), TF-IDF + logistic regression
(`tfidf_lr`), frozen sentence embeddings + a seed-averaged MLP head
(`embed_mlp`) — plus their late-fusion combiner (`fusion`) and the
group-aware splitting and leakage checks every arm is scored under
(`splits`).

Nothing here reads or writes a dataset. Modules take paragraph text or a
schema-conformant DataFrame and return estimators, folds or diagnostics; the
only file any of them writes is the embedding cache under
`.cache/embeddings/` (see `embed_mlp.encode`).

Callers: `scripts/50_train_evaluate.py` (the headline run),
`scripts/55_training_mix.py` (synthetic / mixed / real-only arms),
`scripts/56_shortcut_battery.py`, `scripts/60_demo.py`,
`safedoc.eval.shortcuts` and `safedoc.app.demo`.

# why: `fusion` has no importer anywhere in src/, scripts/ or tests/. It is
# built but unwired, because DECISIONS.md U-3 expects late fusion to move the
# metric by less than the test set's noise floor. Do not assume a number in
# the report came from it.
"""
