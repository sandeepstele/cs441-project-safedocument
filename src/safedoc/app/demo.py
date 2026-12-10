"""SafeDocument demo: paste a document, see which paragraphs would be flagged.

Three design choices worth stating, because each follows from a measured
result rather than taste.

**Three states, not two.** Flagged, review, and clear. The review band covers
scores near the threshold and scores the seed-averaged heads disagree about.
A binary verdict would hide the fact that the model's useful output is a
ranking, and the paragraphs it is least sure about are exactly the ones worth
a human glance.

**Never colour alone.** Every paragraph carries a text label and its score, so
the meaning survives for a colourblind user and in a black-and-white printout.

**A proportion, not a verdict.** The app reports what share of paragraphs were
flagged rather than declaring the document confidential. If paragraph errors
were independent, a 2% per-paragraph false-alarm rate would flag about a third
of clean 20-paragraph documents, so a document-level yes/no would be wrong far
more often than the paragraph-level number suggests.

Inputs, outputs, caller
-----------------------
Called only by ``scripts/60_demo.py``, which supplies the two things this
module will not guess at: the trained model
(``models/embed_mlp_<encoder>.joblib``, or a ``KeywordRule`` fallback) and the
frozen threshold read from ``results/tables/threshold_calibration.csv``. This
module writes no artifact and reads no file.

Text flows ``clean.clean`` -> ``segment.segment`` -> model, the same cleaner the
corpus was built with, so a pasted document is scored on the same
representation the reported numbers were measured on.

**Everything stays on the machine.** No pasted text is sent anywhere: the
project's hard constraint is that real internal paragraphs never reach a
third-party or hosted API, and a leak-detector that uploaded the document
would have already caused the leak. ``scripts/60_demo.py`` therefore leaves
Gradio's ``--share`` tunnel off by default.
"""

from __future__ import annotations

import numpy as np

from safedoc.config import CONFIDENTIAL_CATEGORIES
from safedoc.text import clean as C
from safedoc.text import segment as S

REVIEW_BAND = 0.10
"""Half-width of the review band around the frozen threshold."""
# why: UNDOCUMENTED - 0.10 is a presentation choice, not a calibrated one. No
# measurement behind it appears in docs/DECISIONS.md, and it is not the
# conformal band from eval.metrics.rcps_threshold. A reader changing it needs
# to know that it only widens the band shown to the user; it does not touch
# the frozen threshold any reported number was computed at.


def classify_paragraphs(text: str, model, encoder: str, threshold: float):
    """Score every paragraph of a pasted document and assign it a state.

    Args:
        text: Raw pasted document text. Cleaned and segmented here with the
            same ``clean``/``segment`` pipeline the training corpus was built
            with, so the model sees the representation it was fitted on.
        model: A fitted classifier. ``SeedAveragedMLP`` additionally yields a
            per-paragraph seed spread; anything else exposing
            ``predict_proba`` is scored with a zero spread.
        encoder: Sentence-encoder key (``"minilm"``, ``"bge-small"``), used
            only on the ``SeedAveragedMLP`` path.
        threshold: The frozen decision threshold, from
            ``results/tables/threshold_calibration.csv``.

    Returns:
        One ``(paragraph, score, state, spread)`` tuple per paragraph, in
        document order, where ``state`` is ``"FLAGGED"``, ``"REVIEW"`` or
        ``"clear"``. An empty list if nothing segmented into a paragraph.
    """
    cleaned = C.clean(text)
    paragraphs = S.segment(cleaned.text)
    if not paragraphs:
        return []

    from safedoc.models.embed_mlp import SeedAveragedMLP, encode

    if isinstance(model, SeedAveragedMLP):
        vectors = encode(paragraphs, encoder=encoder, cache=False)
        scores = model.predict_proba(vectors)[:, 1]
        spread = model.seed_spread(vectors)
    else:
        scores = model.predict_proba(paragraphs)[:, 1]
        spread = np.zeros(len(paragraphs))

    rows = []
    for paragraph, score, sd in zip(paragraphs, scores, spread, strict=True):
        if score >= threshold + REVIEW_BAND:
            state = "FLAGGED"
        # why: the `sd > 0.15` arm sends a paragraph to REVIEW even when its
        # mean score is far below the threshold. A large spread across the
        # seed-averaged heads means the ensemble disagrees with itself about
        # this paragraph, so the mean is not evidence of anything -- the
        # honest output is "a human should look", not "clear". Only
        # SeedAveragedMLP produces a non-zero spread; every other model gets
        # zeros above, so this arm never fires for them.
        # why: UNDOCUMENTED - 0.15 has no measurement behind it in
        # docs/DECISIONS.md. A reader tuning it should check what share of
        # paragraphs it moves into REVIEW before trusting the number.
        elif score >= threshold - REVIEW_BAND or sd > 0.15:
            state = "REVIEW"
        else:
            state = "clear"
        rows.append((paragraph, float(score), state, float(sd)))
    return rows


def build_app(model, *, encoder: str = "minilm", threshold: float = 0.5):
    """Construct the Gradio interface.

    Args:
        model: Fitted classifier, passed through to
            :func:`classify_paragraphs`.
        encoder: Sentence-encoder key for the embedding model.
        threshold: Starting value of the threshold slider. The default of 0.5
            is **not** calibrated; ``scripts/60_demo.py`` passes the frozen
            value and warns on screen when it cannot find one.

    Returns:
        An unlaunched ``gradio.Blocks`` app. The caller launches it, so the
        port and the ``share`` tunnel stay the script's decision.
    """
    import gradio as gr

    def run(text: str, tau: float):
        """Gradio callback: score the pasted text at the slider's threshold.

        Args:
            text: Pasted document text.
            tau: Threshold from the slider, which may differ from the frozen
                value the app opened with.

        Returns:
            ``(highlighted, summary)`` -- the per-paragraph highlight list for
            ``gr.HighlightedText`` and the Markdown summary below it. Both are
            empty-safe: text that segments into nothing returns an empty list
            and an instruction rather than a zero-division.
        """
        rows = classify_paragraphs(text, model, encoder, tau)
        if not rows:
            return [], "No paragraphs found. Paste at least one full paragraph."

        # why: the state and score are appended INTO the paragraph string
        # rather than left to the colour map alone. gr.HighlightedText conveys
        # the class by background colour, which is invisible to a colourblind
        # user and to a black-and-white printout of a slide, so the text label
        # is the accessible channel and the colour is decoration.
        highlighted = [
            (paragraph + f"\n[{state}  score {score:.2f}]\n\n", state)
            for paragraph, score, state, _ in rows
        ]
        n_flagged = sum(1 for _, _, s, _ in rows if s == "FLAGGED")
        n_review = sum(1 for _, _, s, _ in rows if s == "REVIEW")
        summary = (
            f"{n_flagged} of {len(rows)} paragraphs flagged "
            f"({n_flagged / len(rows):.0%}), {n_review} for review.\n\n"
            "This is a share of paragraphs, not a verdict on the document. "
            "Review the flagged paragraphs yourself before sharing."
        )
        return highlighted, summary

    with gr.Blocks(title="SafeDocument") as app:
        gr.Markdown(
            "# SafeDocument\n"
            "Paste text before sending it to a chatbot or an outside party. "
            "Paragraphs that look like unreleased business information are "
            "flagged.\n\n"
            f"Categories: {', '.join(c.replace('_', ' ') for c in CONFIDENTIAL_CATEGORIES)}. "
            "Personal data is deliberately out of scope."
        )
        with gr.Row():
            with gr.Column():
                box = gr.Textbox(lines=18, label="Document text",
                                 placeholder="Paste a document here...")
                slider = gr.Slider(0.0, 1.0, value=threshold, step=0.01,
                                   label=f"Threshold (frozen value {threshold:.2f})")
                button = gr.Button("Check", variant="primary")
            with gr.Column():
                out = gr.HighlightedText(
                    label="Paragraphs",
                    color_map={"FLAGGED": "red", "REVIEW": "orange", "clear": "green"},
                )
                summary = gr.Markdown()

        button.click(run, inputs=[box, slider], outputs=[out, summary])
        gr.Markdown(
            "---\n**Limitations.** Trained on 590 real paragraphs (93 positive) from court exhibits, no generated text and "
            "evaluated on court exhibits from a different industry. It misses "
            "confidential paragraphs and flags harmless ones; the measured "
            "rates are in the project report. It is a prompt to look, not a "
            "control."
        )
    return app
