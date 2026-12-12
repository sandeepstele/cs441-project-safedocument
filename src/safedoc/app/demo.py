"""Score paragraphs locally and build the model selector for scripts/60_demo.py.

Reads only pasted text and the supplied choices. Each check uses the selected
predictor and slider value. Test metrics refer to the published binary cutoff.
"""

from __future__ import annotations

from html import escape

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
    """Score eligible paragraphs and keep short blocks in display order.

    Args:
        text: Raw pasted text, split on blank lines before cleaning for scoring.
        model: A fitted classifier. ``SeedAveragedMLP`` additionally yields a
            per-paragraph seed spread; anything else exposing
            ``predict_proba`` is scored with a zero spread.
        encoder: Sentence-encoder key (``"minilm"``, ``"bge-small"``), used
            only on the ``SeedAveragedMLP`` path.
        threshold: The selected model cutoff or a manual slider value.

    Returns:
        One (text, score, state, spread) tuple per block. Unscored blocks
        have no score or spread and never enter the prediction batch.
    """
    # why: document cleaning and orphan merging can discard short headers or
    # attach them to a neighbour before the UI has a chance to show them.
    blocks = S.split_blocks(text, unwrap=False)
    rows = [(block, None, "short", None) for block in blocks]
    positions = []
    paragraphs = []
    for i, block in enumerate(blocks):
        if len(block.split()) < S.MIN_PARAGRAPH_WORDS:
            continue
        cleaned = " ".join(C.clean_block(block).text.split())
        if len(cleaned.split()) < S.MIN_PARAGRAPH_WORDS:
            continue
        positions.append(i)
        paragraphs.append(cleaned)
    if not paragraphs:
        return rows

    from safedoc.models.embed_mlp import SeedAveragedMLP, encode

    if isinstance(model, SeedAveragedMLP):
        vectors = encode(paragraphs, encoder=encoder, cache=False)
        scores = model.predict_proba(vectors)[:, 1]
        spread = model.seed_spread(vectors)
    else:
        scores = model.predict_proba(paragraphs)[:, 1]
        spread = np.zeros(len(paragraphs))

    band = review_band(threshold)
    for i, score, sd in zip(positions, scores, spread, strict=True):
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
        rows[i] = (blocks[i], float(score), state, float(sd))
    return rows


def performance(choice: Choice) -> str:
    """Describe the published operating point independently of slider edits."""
    row = choice.reference
    if row is None:
        return "No published test results for this model."
    count = int(row.get("n_paragraphs") or row["n"])
    return f"""
    <div class="metrics">
      <div>Precision<strong>{float(row["precision"]):.1%}</strong></div>
      <div>Recall<strong>{float(row["recall"]):.1%}</strong></div>
    </div>
    <div class="basis">Test results · {count:,} paragraphs · cutoff {float(row["threshold"]):.6g}</div>
    """


EMPTY = """
<div class="empty-state">
  <div class="sheet" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
  <strong>Ready to review</strong>
  <span>Check a document to see highlighted paragraphs here.</span>
</div>
"""


def highlights(rows):
    """Render only escaped document text inside color-coded paragraphs."""
    cards = []
    for text, score, state, _ in rows:
        header = (
            "<b>Too short for review</b>"
            if score is None
            else f"<b>{state.capitalize()}</b><span>Score {score:.6g}</span>"
        )
        cards.append(
            f'<article class="passage {state.lower()}">'
            f"<header>{header}</header><p>{escape(text)}</p></article>"
        )
    return "".join(cards)


def summarize(rows):
    """Report flag rates over scored paragraphs only."""
    short = sum(row[1] is None for row in rows)
    scored = len(rows) - short
    if not scored:
        return f"No paragraphs scored. Each needs at least {S.MIN_PARAGRAPH_WORDS} words."
    flagged = sum(row[2] == "FLAGGED" for row in rows)
    review = sum(row[2] == "REVIEW" for row in rows)
    noun = "paragraph" if scored == 1 else "paragraphs"
    summary = f"{flagged} of {scored} {noun} flagged ({flagged / scored:.0%}), {review} for review."
    return summary + (f" {short} too short for review." if short else "")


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
            buttons=[],
            label="Flag threshold",
            elem_id="threshold",
            info=f"Default {cutoff:.6g}",
        )

    def switch(name):
        """Discard old predictions when changing the active model."""
        return threshold_control(name), performance(choices[name]), EMPTY, ""

    def run(text: str, name: str, tau: float):
        """Classify text with this user's current controls in document order."""
        choice = choices[name]
        rows = classify_paragraphs(text, choice.model, choice.encoder, tau)
        if not rows:
            return EMPTY, "No paragraphs found. Paste at least one full paragraph."
        return highlights(rows), summarize(rows)

    with gr.Blocks(title="SafeDocument") as app:
        gr.HTML("""
          <div class="mast">
            <div class="brand"><img alt="" src="/favicon.ico">SafeDocument</div>
            <span class="local">Running locally</span>
          </div>""")
        with gr.Row(elem_id="intro"):
            gr.HTML("""<h1>Document checker</h1>
               <p>Find potentially confidential information before sharing.</p>""")
        with gr.Row(elem_id="settings"):
            with gr.Column(elem_id="picker", scale=5, min_width=245):
                selector = gr.Dropdown(
                    list(choices), value=default, label="Model", filterable=False
                )
            with gr.Column(elem_id="reference", scale=4, min_width=225):
                note = gr.HTML(performance(choices[default]))
            with gr.Column(elem_id="tuning", scale=6, min_width=265):
                slider = threshold_control(default)
                # why: Gradio's built-in reset remembers the page-load value.
                reset = gr.Button("↺ Reset", elem_id="reset-threshold", size="sm", scale=0)
        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_id="source", min_width=290):
                gr.HTML(
                    '<div class="panel-title"><span class="paper-icon"></span>Document text</div>'
                )
                box = gr.Textbox(
                    lines=8,
                    # why: allow Gradio to grow the editor on browsers without field-sizing.
                    max_lines=100000,
                    label="Document text",
                    show_label=False,
                    placeholder="Paste your document here…",
                    elem_id="editor",
                )
            button = gr.Button("Check document", variant="primary", elem_id="check", scale=0)
            with gr.Column(elem_id="output", min_width=290):
                gr.HTML("""<div class="panel-title">Analysis
                <div class="legend"><span class="flagged">Flagged</span>
                <span class="review">Review</span><span class="clear">Clear</span></div></div>""")
                out = gr.HTML(EMPTY, elem_id="findings")
                summary = gr.Markdown(elem_id="summary")
        selector.change(switch, selector, [slider, note, out, summary], api_name="select_model")
        reset.click(threshold_control, selector, slider, api_name="reset_threshold")
        button.click(run, [box, selector, slider], [out, summary], api_name="check")
        gr.HTML("""<div class="foot">Precision and recall come from archived tests on
         LLM-labeled exhibits at the listed cutoff. Local refits may differ.
         Moving the slider does not update these metrics. The review band is ±0.02,
         narrower near 0 and 1. Check the original before sharing.</div>""")
    return app
