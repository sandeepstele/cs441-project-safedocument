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

What this module produces
-------------------------
Through ``scripts/40_label_real.py``, one JSON-lines file per annotator:

    data/interim/labels_<slice>_llm_a.jsonl    (AnthropicAnnotator)
    data/interim/labels_<slice>_llm_b.jsonl    (GeminiAnnotator)

One record per paragraph: ``para_id``, ``label``, ``category``, ``uncertain``,
``reason``, ``annotator``. A paragraph the annotator failed on is written with
``label: null`` and the exception in ``reason`` -- the run does not stop, and
``scripts/46_apply_labels.py`` later drops null labels, so a failed paragraph
silently leaves the corpus rather than entering it mislabelled.

What it reads
-------------
``docs/labelling_guideline.md`` (``GUIDELINE_PATH``), inlined verbatim into
every prompt, and a DataFrame of paragraphs with ``para_id`` and ``text``
supplied by the caller. ``ANTHROPIC_API_KEY`` and ``GEMINI_API_KEY`` from the
environment (loaded from ``.env`` by ``safedoc.config``).

Who calls it
------------
``scripts/40_label_real.py`` for the first pass. ``scripts/47_tiebreak.py``
imports ``_load_guideline`` and ``_first_text_block`` directly, so both are
load bearing outside this module in spite of the leading underscore.

Decisions baked in
------------------
* The two models are ``claude-haiku-5-5`` and ``gemini-2.5-flash`` (P-1):
  different families, cheap, both keys verified. Different families is the
  whole point -- two decoders from one family would agree by shared
  pre-training.
* The guideline is sent in full on every single call rather than referenced or
  summarised. It is frozen at v1.1, so the prompt is identical across the run
  and the annotation is reproducible from the file.
* Each paragraph is judged in ISOLATION, with no surrounding document context.
  Guideline rule 10 covers the consequence: a paragraph that cannot be judged
  without context is marked ``uncertain`` with a best-guess label rather than
  skipped.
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
    """One annotator's verdict on one paragraph.

    ``vars()`` of this is written straight out as a JSON-lines record, so the
    field names here ARE the on-disk column names that
    ``scripts/45_agreement.py`` and ``scripts/46_apply_labels.py`` merge on.

    Attributes:
        para_id: Paragraph key, joins back to the corpus parquet.
        label: 1 confidential, 0 not. Never null on this path -- a failure is
            recorded by ``annotate_frame`` as a bare dict, not as an
            ``Annotation``.
        category: One of ``CONFIDENTIAL_CATEGORIES``, or None. Forced to None
            whenever ``label == 0``, so a stray category on a negative cannot
            reach the per-category table.
        uncertain: The annotator's own flag that the paragraph needs context
            it was not shown (guideline rule 10). Used to ORDER the
            adjudication queue, not to drop rows.
        reason: One sentence, truncated to 300 characters.
        annotator: ``llm_a`` or ``llm_b``, from the class attribute.
    """

    para_id: str
    label: int
    category: str | None
    uncertain: bool
    reason: str
    annotator: str


def _load_guideline() -> str:
    """Read the frozen labelling guideline.

    Returns:
        The full markdown text of ``docs/labelling_guideline.md``.

    Raises:
        FileNotFoundError: if the guideline is missing, rather than letting a
            run proceed on a prompt with an empty guideline section.
    """
    # why: this raises instead of degrading. An annotator prompted with an
    # empty "=== GUIDELINE ===" block still answers, in valid JSON, with
    # confident labels from its own notion of confidentiality -- producing a
    # file that looks exactly like a good run and is unusable. Also imported
    # by scripts/47_tiebreak.py, which needs the same guarantee.
    if not GUIDELINE_PATH.exists():
        raise FileNotFoundError(f"labelling guideline not found at {GUIDELINE_PATH}")
    return GUIDELINE_PATH.read_text()


def _build_system_prompt() -> str:
    """Fill `SYSTEM_PROMPT` with the category list and the guideline text.

    Returns:
        The system prompt sent on every call, identical for both annotators.
    """
    # why: both annotators share one prompt string, built once per annotator
    # in __init__. That is what makes the two label sets comparable at all --
    # any per-model prompt tweak would turn a disagreement about the text into
    # a disagreement about the instructions.
    #
    # why: the categories are interpolated as a Python list repr, so the
    # prompt shows them with quotes and brackets. Harmless, and the enum the
    # model is actually held to is enforced in _parse, not here.
    return SYSTEM_PROMPT % (list(CONFIDENTIAL_CATEGORIES), _load_guideline())


def _parse(raw: str, para_id: str, annotator: str) -> Annotation:
    """Parse the model's JSON, tolerating code fences.

    Args:
        raw: The model's text response.
        para_id: Paragraph key to stamp on the result.
        annotator: Annotator name to stamp on the result.

    Returns:
        A validated `Annotation`.

    Raises:
        ValueError: no JSON object in the response; ``label`` outside {0, 1};
            or ``label == 1`` with a category outside
            ``CONFIDENTIAL_CATEGORIES``.
        KeyError: ``label`` absent from the JSON object.
        json.JSONDecodeError: the extracted braces did not parse.

    Every one of these is retried by the ``@retry`` decorator on the calling
    ``annotate`` method, and after four attempts ``annotate_frame`` records the
    paragraph with a null label.

    # why: validating the category even though the output schema already
    # constrains the shape. ANNOTATION_SCHEMA types ``category`` as
    # string-or-null, NOT as an enum of the six, so schema-valid output can
    # still invent a seventh category. A positive with an unrecognised
    # category would land in the corpus as a positive with no category, which
    # scripts/46_apply_labels.py treats as a defect and nulls out. Failing
    # here instead gives the model four chances to answer inside the
    # vocabulary.
    """
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    # why: greedy `.*` on purpose -- it spans from the first brace to the LAST
    # one, so a response that wraps the object in prose still parses. The cost
    # is that two JSON objects in one response would be concatenated into
    # something that fails to parse, which is the safe direction: a retry
    # rather than a label taken from whichever object came first.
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
        # why: 300 characters. The prompt asks for "one short sentence", so
        # this is a guard against a model that monologues, not a real limit.
        # It matches the 300-char cap annotate_frame puts on an error string
        # so both kinds of record stay the same width in the JSONL.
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

    Note the asymmetry with `GeminiAnnotator`, which does pass
    ``temperature=0``. Both are "as deterministic as the SDK allows", but they
    are not deterministic in the same way, and neither is a guarantee. The
    project's claim rests on this only to the extent of saying two
    deterministic decoders have no sampling variability to measure (P-2) --
    which is an argument for NOT calling their agreement a reliability
    coefficient, so it does not depend on the determinism being perfect.

    Attributes:
        name: ``llm_a``. Written into every record and into the output
            filename, so renaming it orphans the existing label files.
    """

    name = "llm_a"

    def __init__(self, model: str = "claude-haiku-5-5"):
        """Build the client and freeze the system prompt.

        Args:
            model: Anthropic model id. The default is the one declared in
                P-1 and the one the label files were produced with.

        Raises:
            KeyError: ``ANTHROPIC_API_KEY`` not in the environment.
            FileNotFoundError: the guideline is missing (via
                `_build_system_prompt`).
            ImportError: the ``anthropic`` package is not installed.
        """
        # why: imported inside __init__, not at module scope, so that
        # scripts/45_agreement.py and the test suite can import this module
        # without either vendor SDK installed. Only constructing an annotator
        # needs the SDK.
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        # why: built once per annotator, not per call. The guideline is tens
        # of kilobytes; re-reading it per paragraph would add a file read to
        # every one of several hundred calls, and -- worse -- would let an
        # edit to the guideline mid-run split the corpus across two prompt
        # versions without any record of where the split fell.
        self._system = _build_system_prompt()

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    def annotate(self, para_id: str, text: str) -> Annotation:
        """Label one paragraph.

        Args:
            para_id: Paragraph key, stamped on the result.
            text: The CLEANED paragraph text (``Paragraph.text``, never
                ``text_raw``) -- see guideline rule 1 on why the annotator
                must not see production stamps.

        Returns:
            A validated `Annotation`.

        Raises:
            Anything the SDK raises, and anything `_parse` raises, after four
            attempts. ``annotate_frame`` is what catches it.
        """
        # why: stop_after_attempt(4) with wait_exponential(min=1, max=20)
        # retries the SDK's rate limits AND _parse's validation failures with
        # the same policy, because both arrive as exceptions from this call.
        # UNDOCUMENTED - why 4 attempts and a 20s cap specifically; no
        # decision or note records a measured rate-limit profile. Worst case
        # is about 1 + 2 + 4 = 7s of backoff per paragraph before giving up.
        response = self.client.messages.create(
            model=self.model,
            # why: 1024 against Gemini's 300. This path must leave room for a
            # leading thinking block, which is exactly what
            # _first_text_block exists to skip; the Gemini path emits none.
            # The JSON itself needs only a fraction of either budget.
            max_tokens=1024,
            system=self._system,
            output_config={"format": {"type": "json_schema", "schema": ANNOTATION_SCHEMA}},
            messages=[{"role": "user", "content": f"PARAGRAPH:\n{text}"}],
        )
        return _parse(_first_text_block(response), para_id, self.name)


class GeminiAnnotator:
    """Annotator B. Family: Google. Different family is the point.

    Two annotators from one family would agree largely because they share
    pre-training, which would make even the consistency check uninformative
    (P-1, P-2).

    Measured consequence, recorded as R-7: these two disagree about the base
    rate rather than at the margin -- annotator A labels roughly 10% of real
    paragraphs positive and annotator B roughly 34%. Expect a large
    disagreement set; it is a property of the pair, not a bug here.

    Attributes:
        name: ``llm_b``. Written into every record and into the output
            filename.
    """

    name = "llm_b"

    def __init__(self, model: str = "gemini-2.5-flash"):
        """Build the client and freeze the system prompt.

        Args:
            model: Google model id. The default is the one declared in P-1
                and the one the label files were produced with.

        Raises:
            KeyError: ``GEMINI_API_KEY`` not in the environment.
            FileNotFoundError: the guideline is missing.
            ImportError: ``google-genai`` is not installed.
        """
        from google import genai

        self.model = model
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        self._system = _build_system_prompt()

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    def annotate(self, para_id: str, text: str) -> Annotation:
        """Label one paragraph.

        Args:
            para_id: Paragraph key, stamped on the result.
            text: The CLEANED paragraph text.

        Returns:
            A validated `Annotation`.

        Raises:
            Anything the SDK or `_parse` raises, after four attempts.
        """
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=f"PARAGRAPH:\n{text}",
            config=types.GenerateContentConfig(
                system_instruction=self._system,
                temperature=0,
                # why: 300 output tokens, against 1024 on the Anthropic path.
                # Enough for the four-field object with a one-sentence reason
                # and no thinking block to budget for.
                # UNDOCUMENTED - whether 300 was measured as sufficient. If a
                # model writes a long reason the JSON truncates mid-string,
                # _parse's brace search fails, and the paragraph burns four
                # retries before being written with a null label. A
                # systematic run of null labels on long paragraphs is the
                # symptom to look for.
                max_output_tokens=300,
                # why: response_mime_type, not a response_schema. This asks
                # for JSON but does not constrain the fields, so unlike the
                # Anthropic path the shape is enforced only by _parse. The
                # two annotators are therefore NOT held to the same output
                # contract by their SDKs -- ANNOTATION_SCHEMA applies to A
                # only. _parse is the one check both pass through, which is
                # why its validation is not redundant.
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

    Args:
        df: Paragraphs to label. Needs ``para_id`` and ``text``; the caller
            decides which slice and how many (see
            ``scripts/40_label_real.py:select``, which spreads the budget
            round-robin across documents rather than taking the first N).
        annotator: Anything with ``.name`` and
            ``.annotate(para_id, text) -> Annotation``.
        out_path: JSONL checkpoint. **With None, nothing is written** -- the
            frame is returned and the API spend is lost if the caller drops
            it.
        resume: Skip paragraphs already present in `out_path`.

    Returns:
        One row per paragraph: the fields of `Annotation`, or the
        null-label error record. Rows resumed from disk come first, so the
        frame is not in `df` order.

    Raises:
        Nothing from the annotation itself -- every per-paragraph exception is
        caught and recorded. A failure to read the checkpoint, or a missing
        ``para_id``/``text`` column, still propagates.
    """
    done: set[str] = set()
    rows: list[dict] = []
    if out_path and resume and Path(out_path).exists():
        existing = pd.read_json(out_path, lines=True)
        rows = existing.to_dict("records")
        # why: `done` is every para_id in the file, INCLUDING the ones written
        # with a null label after four failed attempts. Resuming therefore
        # does NOT retry past failures; they stay null, and
        # scripts/46_apply_labels.py drops null labels, so those paragraphs
        # leave the corpus entirely. To retry them, delete their lines from
        # the JSONL (or the file) first. Check the null count before treating
        # a resumed run as complete.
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
            # why: the whole file is rewritten after every paragraph rather
            # than appended to. It is quadratic in the paragraph count, and
            # deliberately so at this size: a few hundred rewrites of a small
            # JSONL is free next to one API call each, and a full rewrite
            # cannot leave a half-written line that pd.read_json would then
            # refuse to resume from.
            pd.DataFrame(rows).to_json(out_path, orient="records", lines=True)

    return pd.DataFrame(rows)
