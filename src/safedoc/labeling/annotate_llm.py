"""LLM annotators for real paragraphs.

Two annotators from different model families label every paragraph of the real
slices independently, blind to each other, at temperature 0, under the frozen
guideline in `docs/labelling_guideline.md`. Humans then adjudicate every
disagreement and audit a sample of the agreements.

What this is NOT: a substitute for the human reliability sample. Agreement
between two deterministic decoders has no sampling variability to measure and
mostly reflects shared pre-training, so it is reported as a consistency check
on the first pass and never as an inter-annotator kappa. See guideline §5.

Real internal document text is sent to these APIs. That is a deliberate,
limited exception to the rule that keeps such text off hosted services: the
documents are already public court and litigation records. Synthetic
generation prompts still use only SEC text as style exemplars.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

from safedoc.config import CONFIDENTIAL_CATEGORIES, ROOT

GUIDELINE_PATH = ROOT / "docs" / "labelling_guideline.md"

SYSTEM_PROMPT = """You are annotating paragraphs from real business documents \
for a research project, following a written guideline exactly.

You will be shown ONE paragraph in isolation. Decide whether it is confidential \
according to the guideline below. Judge the CONTENT, and judge it as at the \
moment the paragraph was written.

Answer with JSON only, no prose:
{"label": 0 or 1, "category": one of %s or null, "uncertain": true or false, \
"reason": "one short sentence"}

Set "label": 1 only if the paragraph discloses non-public information in one of \
the six categories. Set "category" to null when label is 0. Set "uncertain": \
true if the paragraph genuinely cannot be judged without surrounding context \
(the guideline's rule 10) -- still give your best-guess label alongside.

=== GUIDELINE ===
%s
=== END GUIDELINE ==="""


@dataclass
class Annotation:
    para_id: str
    label: int
    category: str | None
    uncertain: bool
    reason: str
    annotator: str


def _load_guideline() -> str:
    if not GUIDELINE_PATH.exists():
        raise FileNotFoundError(f"labelling guideline not found at {GUIDELINE_PATH}")
    return GUIDELINE_PATH.read_text()


def _build_system_prompt() -> str:
    return SYSTEM_PROMPT % (list(CONFIDENTIAL_CATEGORIES), _load_guideline())


def _parse(raw: str, para_id: str, annotator: str) -> Annotation:
    """Parse the model's JSON, tolerating code fences."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in response: {raw[:200]!r}")
    obj = json.loads(match.group(0))

    label = int(obj["label"])
    if label not in (0, 1):
        raise ValueError(f"label must be 0 or 1, got {label}")
    category = obj.get("category") or None
    if label == 1 and category not in CONFIDENTIAL_CATEGORIES:
        raise ValueError(f"positive label with invalid category {category!r}")
    if label == 0:
        category = None

    return Annotation(
        para_id=para_id,
        label=label,
        category=category,
        uncertain=bool(obj.get("uncertain", False)),
        reason=str(obj.get("reason", ""))[:300],
        annotator=annotator,
    )


#: JSON schema both annotators are constrained to. Schema validity does not
#: mean the values are right, so `_parse` still checks them, but it removes
#: the large class of failures where a model answers in prose.
ANNOTATION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "label": {"type": "integer", "enum": [0, 1]},
        "category": {"type": ["string", "null"]},
        "uncertain": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["label", "category", "uncertain", "reason"],
    "additionalProperties": False,
}


def _first_text_block(response) -> str:
    """Return the text content of a response, skipping any thinking blocks.

    The Anthropic SDK may put a ThinkingBlock first, which has no `.text`;
    indexing content[0] blindly raises AttributeError on every call.
    """
    for block in response.content:
        if getattr(block, "type", None) == "text":
            return block.text
    for block in response.content:
        if hasattr(block, "text"):
            return block.text
    raise ValueError("no text block in response")


class AnthropicAnnotator:
    """Annotator A. Family: Anthropic.

    Determinism comes from the schema constraint and a fixed prompt rather
    than from a temperature argument: `temperature` was removed from
    `messages.create` in anthropic 2.x, and passing it raises TypeError.
    """

    name = "llm_a"

    def __init__(self, model: str = "claude-haiku-5-5"):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self._system = _build_system_prompt()

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    def annotate(self, para_id: str, text: str) -> Annotation:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self._system,
            output_config={"format": {"type": "json_schema", "schema": ANNOTATION_SCHEMA}},
            messages=[{"role": "user", "content": f"PARAGRAPH:\n{text}"}],
        )
        return _parse(_first_text_block(response), para_id, self.name)


class GeminiAnnotator:
    """Annotator B. Family: Google. Different family is the point."""

    name = "llm_b"

    def __init__(self, model: str = "gemini-2.5-flash"):
        from google import genai

        self.model = model
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self._system = _build_system_prompt()

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    def annotate(self, para_id: str, text: str) -> Annotation:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=f"PARAGRAPH:\n{text}",
            config=types.GenerateContentConfig(
                system_instruction=self._system,
                temperature=0,
                max_output_tokens=300,
                response_mime_type="application/json",
            ),
        )
        return _parse(response.text, para_id, self.name)


def annotate_frame(
    df: pd.DataFrame,
    annotator,
    *,
    out_path: Path | None = None,
    resume: bool = True,
) -> pd.DataFrame:
    """Label every paragraph in `df`, checkpointing after each one.

    Checkpointing matters: this runs over hundreds of paragraphs against a
    rate-limited API, and losing an hour of annotation to a transient failure
    is a real cost on a four-day schedule.
    """
    done: set[str] = set()
    rows: list[dict] = []
    if out_path and resume and Path(out_path).exists():
        existing = pd.read_json(out_path, lines=True)
        rows = existing.to_dict("records")
        done = set(existing["para_id"])

    todo = df[~df["para_id"].isin(done)]
    for record in todo.itertuples():
        try:
            annotation = annotator.annotate(record.para_id, record.text)
            rows.append(vars(annotation))
        except Exception as exc:  # noqa: BLE001 - one bad paragraph must not stop the run
            rows.append({
                "para_id": record.para_id, "label": None, "category": None,
                "uncertain": True, "reason": f"ERROR: {type(exc).__name__}: {exc}"[:300],
                "annotator": annotator.name,
            })
        if out_path:
            pd.DataFrame(rows).to_json(out_path, orient="records", lines=True)

    return pd.DataFrame(rows)
