"""Model definitions and the splitting rules they must be trained under.

Holds the four arms that appear in the results table — the keyword rule and
the two trivial corners (`keyword`), TF-IDF + logistic regression
(`tfidf_lr`), frozen sentence embeddings + a seed-averaged MLP head
(`embed_mlp`), the fully fine-tuned encoder (`finetune`) — plus the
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

# why: there is no late-fusion module here any more. `fusion.py` was built,
# never wired to a caller, and REMOVED on 2026-12-09 as dead code (R-42) --
# U-3 expected late fusion to move the metric by less than the test set's
# noise floor, and it was never run to find out. The comparison
# `fusion_vs_best_single` REMAINS in
# `safedoc.eval.significance.PRE_DECLARED_COMPARISONS`, because that tuple
# records what was declared before unblinding and editing it afterwards
# would rewrite the pre-registration rather than tidy the code. A reader
# should find a declared comparison that was never carried out, not a
# shortened list that hides one.
"""
