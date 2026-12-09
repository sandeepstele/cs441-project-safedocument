"""The demo application: paste a document, see which paragraphs are flagged.

Holds one module, ``demo``, which builds the Gradio interface. Launched by
``scripts/60_demo.py``; nothing else imports it.

Reads: a trained model from ``models/embed_mlp_<encoder>.joblib`` and the
frozen decision threshold from ``results/tables/threshold_calibration.csv``
(both read by the script, then passed in). Writes nothing.

The decision baked in: inference is local. Nothing the user pastes leaves the
machine, which is the point of the project -- a tool that uploaded a document
to check whether it was confidential would already have done the thing the
user was trying to avoid. ``scripts/60_demo.py`` defaults ``--share`` off for
the same reason.
"""
