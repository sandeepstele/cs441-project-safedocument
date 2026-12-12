"""Score paragraphs locally and build the model selector for scripts/60_demo.py.

Reads only pasted text and the supplied choices. Each check uses the selected
predictor and slider value. Test metrics refer to the published binary cutoff.
"""

from __future__ import annotations

import numpy as np

from safedoc.app.models import Choice
from safedoc.text import clean as C
from safedoc.text import segment as S

# why: the old ±0.10 display band required an extra 0.10 to turn red.
# Scale down at the ends so a small MiniLM cutoff can still yield clear text.
# This width is a UI choice, not a calibrated uncertainty estimate.
REVIEW_BAND = 0.02


def review_band(threshold: float) -> float:
    """Cap display uncertainty at 10% of the distance to the nearest endpoint."""
    return min(REVIEW_BAND, threshold / 10, (1 - threshold) / 10)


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

    band = review_band(threshold)
    rows = []
    for paragraph, score, sd in zip(paragraphs, scores, spread, strict=True):
        if score > threshold + band:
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
        elif score >= threshold - band or sd > 0.15:
            state = "REVIEW"
        else:
            state = "clear"
        rows.append((paragraph, float(score), state, float(sd)))
    return rows


def performance(choice: Choice) -> str:
    """Describe the published operating point independently of slider edits."""
    row = choice.reference
    if row is None:
        return "No published test results for this model."
    return (
        f"**Precision {float(row['precision']):.1%}** · **Recall {float(row['recall']):.1%}**  \n"
        f"Published binary test at {float(row['threshold']):.6g} on 1,100 LLM-labeled exhibit paragraphs. "
        "Custom cutoffs and review colors are unmeasured."
    )


def build_app(choices: dict[str, Choice]):
    """Build a local interface with per-request model selection and cutoff."""
    import gradio as gr

    default = next(iter(choices))

    def threshold_control(name):
        """Restore the chosen model's cutoff and preserve small score differences."""
        cutoff = choices[name].threshold
        # why: a 0.01 slider step would collapse the smallest R-49 presets to zero.
        return gr.Slider(
            0,
            1,
            value=cutoff,
            step=0.00001,
            label=f"Threshold (default {cutoff:.6g})",
            info="Orange within ±0.02, narrowing near 0 and 1.",
        )

    def switch(name):
        """Discard old predictions when changing the active model."""
        return threshold_control(name), performance(choices[name]), [], ""

    def run(text: str, name: str, tau: float):
        """Classify text with this user's current controls in document order."""
        choice = choices[name]
        rows = classify_paragraphs(text, choice.model, choice.encoder, tau)
        if not rows:
            return [], "No paragraphs found. Paste at least one full paragraph."
        highlighted = [
            (f"{paragraph}\n[{state}  score {score:.6g}]\n\n", state)
            for paragraph, score, state, _ in rows
        ]
        flagged = sum(state == "FLAGGED" for _, state in highlighted)
        review = sum(state == "REVIEW" for _, state in highlighted)
        return highlighted, (
            f"{flagged} of {len(rows)} paragraphs flagged "
            f"({flagged / len(rows):.0%}), {review} for review."
        )

    with gr.Blocks(title="SafeDocument") as app:
        gr.Markdown("# SafeDocument\nCheck for confidential business information locally.")
        selector = gr.Dropdown(list(choices), value=default, label="Model", filterable=False)
        note = gr.Markdown(performance(choices[default]))
        with gr.Row():
            with gr.Column():
                box = gr.Textbox(
                    lines=18, label="Document text", placeholder="Paste a document here..."
                )
                slider = threshold_control(default)
                button = gr.Button("Check", variant="primary")
            with gr.Column():
                out = gr.HighlightedText(
                    label="Paragraphs",
                    color_map={"FLAGGED": "red", "REVIEW": "orange", "clear": "green"},
                )
                summary = gr.Markdown()
        selector.change(switch, selector, [slider, note, out, summary], api_name="select_model")
        button.click(run, [box, selector, slider], [out, summary], api_name="check")
        gr.Markdown(
            "Review the original document before sharing. Cleaning can omit text and predictions can be wrong."
        )
    return app
