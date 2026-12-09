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
"""

from __future__ import annotations

import numpy as np

from safedoc.config import CONFIDENTIAL_CATEGORIES
from safedoc.text import clean as C
from safedoc.text import segment as S

REVIEW_BAND = 0.10
"""Half-width of the review band around the frozen threshold."""


def classify_paragraphs(text: str, model, encoder: str, threshold: float):
    """Return (paragraph, score, state, spread) for each paragraph."""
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
        elif score >= threshold - REVIEW_BAND or sd > 0.15:
            state = "REVIEW"
        else:
            state = "clear"
        rows.append((paragraph, float(score), state, float(sd)))
    return rows


def build_app(model, *, encoder: str = "minilm", threshold: float = 0.5):
    """Construct the Gradio interface."""
    import gradio as gr

    def run(text: str, tau: float):
        rows = classify_paragraphs(text, model, encoder, tau)
        if not rows:
            return [], "No paragraphs found. Paste at least one full paragraph."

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
            "---\n**Limitations.** Trained largely on generated documents and "
            "evaluated on court exhibits from a different industry. It misses "
            "confidential paragraphs and flags harmless ones; the measured "
            "rates are in the project report. It is a prompt to look, not a "
            "control."
        )
    return app
