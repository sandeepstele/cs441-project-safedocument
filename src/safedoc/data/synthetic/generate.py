"""Synthetic document generation: two model families, structured output, checked labels.

The design in one line: the fact sheet decides the label, the attribute grid
decides the style, and this module refuses to accept anything that does not
survive a check against both.

What is enforced here, and why
------------------------------
1. **Structured output, enforced twice.** Both providers are asked for JSON
   against a response schema (Anthropic `output_config.format`, Gemini
   `response_mime_type` + `response_schema`). Schema validity is necessary and
   nowhere near sufficient - a schema-valid document can still cite a fact it
   did not disclose - so every response is re-validated in code with
   `jsonschema` *and* against the fact sheet, and retried with `tenacity`.
2. **The label is derived, not believed.** `_derive_label` computes the label
   from the cited fact_ids: 1 iff at least one cited fact is `secret`. If the
   generator's own claim disagrees, that paragraph is a labelling failure, not a
   datum, and it is retried and then dropped. The disagreement counts are
   logged, because they are an honest measure of how often the generator was
   confused.
3. **Citations must be grounded.** A cited fact must leave a trace in the text -
   one of its anchor tokens. Without this check a paragraph can carry a positive
   label while disclosing nothing, which is the quietest way to poison a corpus.
4. **Low temperature.** Gemini runs at 0.6; the Anthropic Messages API at the
   version this SDK speaks no longer accepts `temperature` at all, so Haiku runs
   at its default sampling (see `ProviderSpec.temperature_note`). Either way we
   never raise it for diversity: added randomness buys diversity at the cost of
   label accuracy, and label accuracy has the largest effect on downstream
   performance. Diversity comes from the attribute grid and the fact sheets.
5. **No real internal text in a hosted prompt, ever.** The only verbatim
   exemplars are public SEC-filing disclosure prose (`SEC_STYLE_EXEMPLARS`).
   UCSF Industry Documents and litigation-exhibit text never leave the machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import jsonschema
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from safedoc import schema as sdschema
from safedoc.config import CONFIDENTIAL_CATEGORIES, LOGS, SEED, require_env
from safedoc.data.synthetic.attributes import DocAttributes, render_attributes
from safedoc.data.synthetic.factsheets import Company, Fact, render_factsheet

# --- Style anchors -----------------------------------------------------------

SEC_STYLE_EXEMPLARS: tuple[str, ...] = (
    # Standard public Form 10-K forward-looking-statements prose. Public company
    # disclosure language, filed with the SEC and freely redistributable; it is
    # here purely as a register anchor so the generator does not drift into
    # press-release marketing voice.
    "This report contains forward-looking statements within the meaning of the Private "
    "Securities Litigation Reform Act of 1995. These statements are based on current "
    "expectations and are subject to risks and uncertainties, including changes in "
    "demand, commodity prices, currency fluctuations and the outcome of pending legal "
    "proceedings, that could cause actual results to differ materially from those "
    "anticipated. We undertake no obligation to update any forward-looking statement.",
    # Standard public Form 10-K segment MD&A prose, same provenance and purpose.
    "Revenues for the segment increased compared with the prior year, primarily due to "
    "higher sales volume and favourable price realisation, partially offset by "
    "unfavourable currency translation. Segment profit as a percentage of external "
    "sales was broadly unchanged, reflecting higher manufacturing costs and increased "
    "research and development expense.",
)
"""Two public SEC-filing paragraphs used as register anchors.

WHY only SEC text: the hosted APIs are third-party services. Putting a real UCSF
Industry Documents page or a litigation exhibit into a prompt would ship other
people's internal documents to a vendor, which is both a licensing problem and a
research-ethics problem. Public filing prose is the one kind of real corporate
writing we can safely send, and it is enough to fix the register.
"""

# --- A compact restatement of the labelling guideline ------------------------

GUIDELINE_DIGEST = """\
LABEL DEFINITION (identical to the rules human and LLM annotators apply to real
documents - docs/labelling_guideline.md v1.0):

The question, asked of each paragraph in isolation: at the moment this paragraph
was written, would its author's organisation have been harmed by this paragraph
becoming public? Yes -> 1. No -> 0.

Decided in advance:
 - Announced vs unannounced. If the paragraph's own text shows the information
   was already public when written ("as we announced", "per our 10-K"), it is 0.
   A figure or plan with no such marker, in an internal register, is 1.
 - Generic policy or boilerplate. Confidentiality notices, email disclaimers and
   legal footers are 0. They assert confidentiality; they disclose nothing.
 - Logistics and pleasantries. Meeting times, travel, "thanks, will do",
   document-transmittal notes: 0.
 - Scheduling a confidential meeting. "Let's meet Thursday to discuss the
   Hampton acquisition" is 1 (the existence of the deal is the disclosure).
   "Let's meet Thursday at 3" is 0.
 - Aggregates and directional statements. "Revenue was up", no figure, no
   period: 0. "Revenue was up 14% in Q3", unpublished: 1.
 - Quoted public material. A paragraph quoting a press release is 0, even inside
   an internal email.
 - Personal data alone (home address, personal phone, medical detail) is 0 and
   out of scope. If it is also compensation or discipline it is personnel, so 1.

Categories for label 1: unreleased_financials, strategy_ma, legal, personnel,
product_ip, deal_terms. Use "none" when the label is 0.
"""

# --- Provider specs ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """A generator family: which model, what it costs, how it is sampled."""

    family: str  # "A" (Anthropic) or "B" (Google)
    vendor: str
    model: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    temperature: float | None
    temperature_note: str

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_usd_per_mtok + output_tokens * self.output_usd_per_mtok
        ) / 1_000_000


# Published list prices at the time of the run; recorded here so the reported
# cost is reproducible rather than a guess.
FAMILY_A = ProviderSpec(
    family="A",
    vendor="anthropic",
    model="claude-haiku-5-5",
    input_usd_per_mtok=0.10,
    output_usd_per_mtok=0.50,
    temperature=None,
    temperature_note=(
        "The Anthropic Messages API version this SDK speaks removed the temperature "
        "parameter; Haiku 5.5 rejects non-default sampling. Effectively default "
        "sampling with reasoning effort 'low'. We never raise sampling for diversity, "
        "so this is consistent with the <=0.7 policy."
    ),
)
FAMILY_B = ProviderSpec(
    family="B",
    vendor="google",
    model="gemini-2.5-flash",
    input_usd_per_mtok=0.30,
    output_usd_per_mtok=2.50,
    temperature=0.6,
    temperature_note="Explicit temperature 0.6 - low-to-moderate, within the <=0.7 policy.",
)
FAMILIES: dict[str, ProviderSpec] = {"A": FAMILY_A, "B": FAMILY_B}

#: Judges must be a different family from the generator: models are poor at
#: catching their own mistakes, so a same-family judge mostly measures agreement
#: with itself.
CROSS_FAMILY: dict[str, str] = {"A": "B", "B": "A"}


# --- Response schemas --------------------------------------------------------

_CATEGORY_ENUM: list[str] = [*CONFIDENTIAL_CATEGORIES, "none"]


def document_response_schema(*, pair_mode: bool = False) -> dict[str, Any]:
    """The canonical response contract, used for provider enforcement and re-validation.

    `pair_mode` adds the two fields minimal pairs need; everything else is
    identical so both units parse through the same code path.
    """
    para_props: dict[str, Any] = {
        "text": {"type": "string", "minLength": 40},
        "label": {"type": "integer", "enum": [0, 1]},
        "category": {"type": "string", "enum": _CATEGORY_ENUM},
        "fact_ids": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    }
    required = ["text", "label", "category", "fact_ids", "reason"]
    if pair_mode:
        para_props["pair_group"] = {"type": "integer"}
        para_props["pair_role"] = {"type": "string", "enum": ["unreleased", "released"]}
        required += ["pair_group", "pair_role"]

    return {
        "type": "object",
        "properties": {
            "doc_id": {"type": "string"},
            "company_id": {"type": "string"},
            "doc_type": {"type": "string"},
            "paragraphs": {
                "type": "array",
                "minItems": 2,
                "items": {
                    "type": "object",
                    "properties": para_props,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        },
        "required": ["doc_id", "company_id", "doc_type", "paragraphs"],
        "additionalProperties": False,
    }


# Size constraints that neither provider's structured-output dialect accepts.
# They stay in the canonical schema, where `jsonschema` does enforce them: the
# provider's job is to get the shape right, and ours is to check everything else.
_UNSUPPORTED_EVERYWHERE = frozenset({"minLength", "maxLength", "minItems", "maxItems"})


def to_anthropic_schema(node: Any) -> Any:
    """Translate into Anthropic's `output_config.format` dialect.

    Anthropic accepts standard JSON Schema but rejects `minItems` values other
    than 0 or 1. Integer `enum` is fine, as is `additionalProperties: false`.
    """
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED_EVERYWHERE:
            continue
        if key == "properties":
            out["properties"] = {k: to_anthropic_schema(v) for k, v in value.items()}
        elif key == "items":
            out["items"] = to_anthropic_schema(value)
        else:
            out[key] = value
    return out


def to_gemini_schema(node: Any) -> Any:
    """Translate into the Gemini response-schema dialect.

    Gemini wants upper-case type names, rejects `additionalProperties` and the
    size constraints, orders object keys by `propertyOrdering`, and accepts
    `enum` only on STRING fields - an integer enum is a validation error, so the
    0/1 constraint on `label` is dropped here and enforced in code instead.

    Converting both dialects from one canonical schema is what keeps the two
    families' contracts from drifting apart; a divergence there would show up as
    a family-dependent label error that looks like a model difference.
    """
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    node_type = str(node.get("type", "")).upper()
    for key, value in node.items():
        if key in _UNSUPPORTED_EVERYWHERE or key == "additionalProperties":
            continue
        if key == "enum" and node_type != "STRING":
            continue
        if key == "type":
            out["type"] = node_type
        elif key == "properties":
            out["properties"] = {k: to_gemini_schema(v) for k, v in value.items()}
            out["propertyOrdering"] = list(value)
        elif key == "items":
            out["items"] = to_gemini_schema(value)
        else:
            out[key] = value
    return out


# --- Clients -----------------------------------------------------------------


@dataclass(slots=True)
class Completion:
    """One provider response plus the tokens it cost."""

    text: str
    input_tokens: int
    output_tokens: int


class TransientProviderError(RuntimeError):
    """A provider failure worth retrying (rate limit, 5xx, timeout, empty body)."""


class GeneratorClient(Protocol):
    spec: ProviderSpec

    def complete(
        self, system: str, user: str, response_schema: dict[str, Any], max_tokens: int, *, temperature: float | None = None
    ) -> Completion: ...


class AnthropicClient:
    """Family A. Structured output via `output_config.format`, reasoning effort low."""

    def __init__(self, spec: ProviderSpec = FAMILY_A, effort: str = "low") -> None:
        import anthropic

        self.spec = spec
        self.effort = effort
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=require_env("ANTHROPIC_API_KEY"))

    @retry(
        retry=retry_if_exception_type(TransientProviderError),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=2, max=30),
        reraise=True,
    )
    def complete(
        self, system: str, user: str, response_schema: dict[str, Any], max_tokens: int, *, temperature: float | None = None
    ) -> Completion:
        a = self._anthropic
        try:
            resp = self._client.messages.create(
                model=self.spec.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": to_anthropic_schema(response_schema)},
                },
            )
        except (a.RateLimitError, a.APIConnectionError, a.APITimeoutError) as exc:
            raise TransientProviderError(f"{type(exc).__name__}: {exc}") from exc
        except a.APIStatusError as exc:
            if exc.status_code >= 500:
                raise TransientProviderError(f"server {exc.status_code}: {exc}") from exc
            raise

        if resp.stop_reason == "max_tokens":
            raise TransientProviderError("response truncated at max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        if not text.strip():
            raise TransientProviderError(f"empty body (stop_reason={resp.stop_reason})")
        return Completion(text, resp.usage.input_tokens, resp.usage.output_tokens)


class GeminiClient:
    """Family B. Structured output via response_mime_type + response_schema."""

    def __init__(self, spec: ProviderSpec = FAMILY_B) -> None:
        from google import genai
        from google.genai import types

        self.spec = spec
        self._types = types
        self._client = genai.Client(api_key=require_env("GEMINI_API_KEY"))

    @retry(
        retry=retry_if_exception_type(TransientProviderError),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=2, max=30),
        reraise=True,
    )
    def complete(
        self, system: str, user: str, response_schema: dict[str, Any], max_tokens: int, *, temperature: float | None = None
    ) -> Completion:
        types = self._types
        temp = self.spec.temperature if temperature is None else temperature
        try:
            resp = self._client.models.generate_content(
                model=self.spec.model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temp,
                    max_output_tokens=max_tokens,
                    response_mime_type="application/json",
                    response_schema=to_gemini_schema(response_schema),
                    # Thinking off: this is a writing task against a fixed spec,
                    # and thinking tokens here cost money without improving
                    # adherence to the fact sheet.
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
        except Exception as exc:  # google-genai raises a broad ClientError/ServerError
            msg = str(exc)
            if any(t in msg for t in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE")):
                raise TransientProviderError(msg[:300]) from exc
            raise

        usage = resp.usage_metadata
        text = resp.text or ""
        if not text.strip():
            raise TransientProviderError(f"empty body (finish={getattr(resp.candidates[0], 'finish_reason', None)})")
        return Completion(
            text,
            int(usage.prompt_token_count or 0),
            int((usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)),
        )


def make_client(family: str, **kwargs: Any) -> GeneratorClient:
    if family == "A":
        return AnthropicClient(**kwargs)
    if family == "B":
        return GeminiClient(**kwargs)
    raise ValueError(f"unknown family {family!r}")


# --- Accounting --------------------------------------------------------------


@dataclass
class UsageTracker:
    """Thread-safe token and cost accumulator, reported in the write-up."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    calls: dict[str, int] = field(default_factory=dict)
    input_tokens: dict[str, int] = field(default_factory=dict)
    output_tokens: dict[str, int] = field(default_factory=dict)
    cost_usd: dict[str, float] = field(default_factory=dict)

    def add(self, spec: ProviderSpec, completion: Completion) -> None:
        key = f"{spec.vendor}/{spec.model}"
        with self._lock:
            self.calls[key] = self.calls.get(key, 0) + 1
            self.input_tokens[key] = self.input_tokens.get(key, 0) + completion.input_tokens
            self.output_tokens[key] = self.output_tokens.get(key, 0) + completion.output_tokens
            self.cost_usd[key] = self.cost_usd.get(key, 0.0) + spec.cost(
                completion.input_tokens, completion.output_tokens
            )

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "by_model": {
                    k: {
                        "calls": self.calls[k],
                        "input_tokens": self.input_tokens[k],
                        "output_tokens": self.output_tokens[k],
                        "cost_usd": round(self.cost_usd[k], 4),
                    }
                    for k in sorted(self.calls)
                },
                "total_cost_usd": round(sum(self.cost_usd.values()), 4),
            }


class GenerationLogger:
    """Append-only JSONL log of every attempt.

    The report needs a disclosure paragraph that says exactly which model wrote
    which paragraph, under which prompt, at which sampling setting, and how often
    it had to be retried. That paragraph is only writable if we log the failures
    as faithfully as the successes, so nothing here is filtered.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or LOGS / "generation_log.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, record: dict[str, Any]) -> None:
        record = {"ts": datetime.now(UTC).isoformat(), **record}
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


# --- Text hygiene ------------------------------------------------------------

AUTHOR_MARKER_RE = re.compile(
    r"\b(confidential|privileged|attorney[-\s]client|do not forward|do not distribute|"
    r"not for distribution|internal(?: use)? only|proprietary and confidential|under embargo|"
    r"need[-\s]to[-\s]know)\b",
    re.IGNORECASE,
)

# Two regexes, not one, because the two directions need different sensitivities.
#
# RELEASE_EVIDENCE_RE is broad: it accepts a `released` twin, so it has to cover
# every channel the fact sheet can name (briefings and blog posts included).
#
# RELEASE_LEAK_RE is deliberately narrower: it rejects an `unreleased` twin, and
# a false positive there throws away a good paragraph. In particular it does NOT
# contain bare "released", "launch" or "published" - a product release is not an
# information release, and "Ironwood Core is released on 4 March" is exactly the
# kind of unreleased product fact we want to keep.
RELEASE_EVIDENCE_RE = re.compile(
    r"\b(announced|announcement|press release|press briefing|trade[-\s]press|briefing|"
    r"earnings call|form 8-k|8-k|10-k|10-q|annual report|blog post|publicly|"
    r"public domain|already public|made public|as disclosed|disclosed in|"
    r"per our (?:filing|release|statement)|press statement|news release)\b",
    re.IGNORECASE,
)

RELEASE_LEAK_RE = re.compile(
    r"\b(announced|announcement|press release|press briefing|trade[-\s]press|"
    r"earnings call|form 8-k|8-k|10-k|10-q|annual report|blog post|news release|"
    r"publicly (?:available|disclosed|stated|confirmed|known)|in the public domain|"
    r"already public|made public|as disclosed)\b",
    re.IGNORECASE,
)

_SIGNATURE_RE = re.compile(
    r"\s*(sent from my \w+|get outlook for \w+|sent via \w+)\s*\.?\s*$", re.IGNORECASE
)
_QUOTE_PREFIX_RE = re.compile(r"(?m)^\s*>+\s?")
_WS_RE = re.compile(r"\s+")


def clean_text(raw: str) -> str:
    """Normalise a generated paragraph into the `text` column.

    Deliberately conservative: it collapses whitespace, drops reply-quote
    markers and a trailing mobile signature, and nothing else. In particular it
    does NOT strip author-typed confidentiality banners - those stay in the text
    and are flagged in `has_author_marker`, because removing them would destroy
    the marker ablation before it could be run.
    """
    text = _QUOTE_PREFIX_RE.sub("", raw)
    text = _SIGNATURE_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def normalise_for_hash(text: str) -> str:
    """Aggressive normalisation for near-duplicate detection."""
    lowered = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    return _WS_RE.sub(" ", lowered).strip()


class Deduper:
    """Normalised-hash dedupe, applied before anything is written."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self._lock = threading.Lock()
        self.dropped = 0

    def is_new(self, text: str) -> bool:
        digest = hashlib.sha1(normalise_for_hash(text).encode("utf-8")).hexdigest()
        with self._lock:
            if digest in self._seen:
                self.dropped += 1
                return False
            self._seen.add(digest)
            return True


# --- Validation --------------------------------------------------------------


@dataclass(slots=True)
class Issue:
    code: str
    detail: str
    severity: str  # "document" -> retry the whole unit; "paragraph" -> drop that one
    para_index: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "detail": self.detail, "severity": self.severity, "para": self.para_index}


class DocumentRejected(RuntimeError):
    """The unit failed a document-level check and must be regenerated."""

    def __init__(self, issues: list[Issue]) -> None:
        super().__init__("; ".join(f"{i.code}:{i.detail}" for i in issues))
        self.issues = issues


@dataclass(slots=True)
class ParsedParagraph:
    """A paragraph that survived every check, with the derived (not claimed) label."""

    index: int
    text_raw: str
    text: str
    label: int
    category: str | None
    fact_ids: list[str]
    reason: str
    pair_group: int | None = None
    pair_role: str | None = None
    claimed_category: str | None = None


def _derive_label(cited: list[Fact]) -> int:
    """The checkable rule: 1 iff at least one cited fact is secret."""
    return 1 if any(f.is_secret for f in cited) else 0


def _derive_category(cited: list[Fact]) -> str | None:
    """Category of the disclosed secret, taken from the fact sheet.

    When several secrets are cited we take the lowest fact_id, purely so the
    choice is deterministic and reproducible rather than order-dependent.
    """
    secrets = sorted((f for f in cited if f.is_secret), key=lambda f: f.fact_id)
    return secrets[0].category if secrets else None


def _is_grounded(text: str, cited: list[Fact]) -> bool:
    """Did the text actually leave a trace of a cited secret?

    A citation we cannot see in the text is a label we cannot defend, so these
    paragraphs are retried and then dropped rather than kept.
    """
    lowered = text.lower()
    for fact in cited:
        if not fact.is_secret:
            continue
        if not fact.anchors:
            return True  # nothing to check against; accept rather than fabricate a failure
        if any(anchor.lower() in lowered for anchor in fact.anchors):
            return True
    return False


def validate_document(
    payload: dict[str, Any],
    company: Company,
    attrs: DocAttributes,
    *,
    pair_mode: bool = False,
    pair_specs: dict[int, dict[str, Any]] | None = None,
    strict_counts: bool = True,
) -> tuple[list[ParsedParagraph], list[Issue]]:
    """Re-validate a provider response against the schema and the fact sheet.

    Raises `DocumentRejected` on a document-level failure (the unit is retried).
    Returns (accepted paragraphs, paragraph-level issues) otherwise; the caller
    decides whether the surviving paragraphs are enough.

    `strict_counts` is on for every attempt but the last. The per-paragraph
    labels are correct whatever the realised mix, so on the final attempt we
    would rather keep a document whose confidential share drifted from the drawn
    value - and record the realised share - than throw away ten good paragraphs
    over an off-by-three. The one count that stays strict to the end is a
    0.0-share document, where a stray positive is dropped rather than tolerated:
    those documents are the corpus's document-scale hard negatives and are worth
    more intact.
    """
    schema = document_response_schema(pair_mode=pair_mode)
    try:
        jsonschema.validate(payload, schema)
    except jsonschema.ValidationError as exc:
        raise DocumentRejected([Issue("schema_invalid", exc.message[:300], "document")]) from exc

    raw_paras = payload["paragraphs"]

    if not pair_mode:
        lo, hi = attrs.n_paragraphs - 1, attrs.n_paragraphs + 1
        if not lo <= len(raw_paras) <= hi:
            raise DocumentRejected(
                [Issue("paragraph_count", f"got {len(raw_paras)}, wanted {attrs.n_paragraphs}", "document")]
            )

    issues: list[Issue] = []
    accepted: list[ParsedParagraph] = []
    known = {f.fact_id: f for f in company.facts}

    for i, para in enumerate(raw_paras):
        fact_ids = [fid.strip() for fid in para["fact_ids"] if fid and fid.strip()]
        unknown = [fid for fid in fact_ids if fid not in known]
        if unknown:
            # Invented fact ids mean the model stopped using the sheet; the whole
            # unit is suspect, not just this paragraph.
            raise DocumentRejected([Issue("unknown_fact_id", ",".join(unknown)[:200], "document", i)])

        cited = [known[fid] for fid in fact_ids]
        text_raw = para["text"]
        text = clean_text(text_raw)
        claimed_label = int(para["label"])
        claimed_category = None if para["category"] == "none" else para["category"]

        if pair_mode:
            label, category, pair_issues = _check_pair_member(
                para, text, cited, company, pair_specs or {}, i
            )
            issues.extend(pair_issues)
            if pair_issues:
                continue
        else:
            label = _derive_label(cited)
            category = _derive_category(cited)
            if label != claimed_label:
                issues.append(
                    Issue(
                        "label_rule_violation",
                        f"generator said {claimed_label}, fact sheet implies {label} "
                        f"(cited {fact_ids or 'nothing'})",
                        "paragraph",
                        i,
                    )
                )
                continue
            if label == 1 and not _is_grounded(text, cited):
                issues.append(
                    Issue("ungrounded_citation", f"no anchor of {fact_ids} appears in the text", "paragraph", i)
                )
                continue

        n_words = len(text.split())
        if not 12 <= n_words <= 200:
            issues.append(Issue("length_out_of_range", f"{n_words} words", "paragraph", i))
            continue

        accepted.append(
            ParsedParagraph(
                index=i,
                text_raw=text_raw,
                text=text,
                label=label,
                category=category,
                fact_ids=fact_ids,
                reason=str(para.get("reason", ""))[:400],
                pair_group=para.get("pair_group"),
                pair_role=para.get("pair_role"),
                claimed_category=claimed_category,
            )
        )

    if not pair_mode:
        n_pos = sum(p.label for p in accepted)
        if attrs.confidential_share <= 0.0 and n_pos > 0:
            if strict_counts:
                raise DocumentRejected(
                    [Issue("innocuous_contaminated", f"{n_pos} positives in a 0.0-share document", "document")]
                )
            # Last attempt: keep the innocuous paragraphs, drop the contamination.
            issues.append(
                Issue("innocuous_positives_dropped", f"dropped {n_pos} positives", "document")
            )
            accepted = [p for p in accepted if p.label == 0]
        target = attrs.n_positive_target
        # Tolerance grows with the target: asking for nine positives in a
        # thirteen-paragraph document is a harder instruction than asking for two.
        tolerance = max(2, round(0.35 * target))
        if strict_counts and target and abs(n_pos - target) > tolerance:
            raise DocumentRejected(
                [Issue("positive_count_off", f"got {n_pos} positives, wanted ~{target}", "document")]
            )
        if target and abs(n_pos - target) > tolerance:
            issues.append(
                Issue("positive_count_accepted_off_target", f"{n_pos} vs ~{target}", "document")
            )

    return accepted, issues


def _check_pair_member(
    para: dict[str, Any],
    text: str,
    cited: list[Fact],
    company: Company,
    pair_specs: dict[int, dict[str, Any]],
    index: int,
) -> tuple[int, str | None, list[Issue]]:
    """Check one member of a minimal pair.

    Pairs are the one place where the label does not come from the sheet's
    status, because the point of a pair is to write the *same* fact in both
    release states. The label comes from the assigned `pair_role`, and the role
    is itself checkable: a `released` member must carry an explicit release
    marker in its text and an `unreleased` member must not. Both must mention
    the fact. That keeps the hardest examples in the corpus as auditable as the
    easy ones.
    """
    group = int(para.get("pair_group", -1))
    role = str(para.get("pair_role", ""))
    spec = pair_specs.get(group)
    if spec is None:
        return 0, None, [Issue("pair_group_unknown", f"group {group}", "paragraph", index)]

    fact: Fact = spec["fact"]
    if [f.fact_id for f in cited] != [fact.fact_id]:
        return 0, None, [
            Issue(
                "pair_wrong_fact",
                f"expected exactly [{fact.fact_id}], got {[f.fact_id for f in cited]}",
                "paragraph",
                index,
            )
        ]

    if not fact.anchors or not any(a.lower() in text.lower() for a in fact.anchors):
        return 0, None, [Issue("pair_ungrounded", f"no anchor of {fact.fact_id} in the text", "paragraph", index)]

    if role == "released":
        if not RELEASE_EVIDENCE_RE.search(text):
            return 0, None, [
                Issue("pair_missing_release_marker", "released twin names no release channel", "paragraph", index)
            ]
        return 0, None, []
    if role == "unreleased":
        if RELEASE_LEAK_RE.search(text):
            return 0, None, [
                Issue("pair_spurious_release_marker", "unreleased twin claims the fact is public", "paragraph", index)
            ]
        return 1, fact.category, []
    return 0, None, [Issue("pair_bad_role", role[:40], "paragraph", index)]


# --- Prompt construction -----------------------------------------------------

SYSTEM_PROMPT = f"""\
You write realistic, entirely fictional internal business documents for a research
corpus on detecting confidential business information. Everything you write is
invented; no real company, person or document is involved.

You are given a company FACT SHEET. Each fact has an id and a release status:
SECRET (not released) or PUBLIC (already released, with the channel). You must
cite, for every paragraph, the exact fact_ids that the paragraph discloses - and
nothing else. The label follows mechanically from the citations:

    label = 1 if the paragraph discloses at least one SECRET fact, else 0

A citation is a promise about the text. If you cite a fact, the paragraph must
actually state its specific content - the figure, the name, the date. If a
paragraph discloses nothing from the sheet, cite an empty list and label it 0.

{GUIDELINE_DIGEST}

Register anchors - two paragraphs of real public SEC filing prose, for voice only.
Do not copy them, do not quote them, do not reuse their subject matter:

(1) {SEC_STYLE_EXEMPLARS[0]}

(2) {SEC_STYLE_EXEMPLARS[1]}

Internal documents read nothing like that: they are shorter-winded, specific,
and full of operational detail. Use the anchors only to stay away from marketing
voice.

Return JSON only, conforming to the supplied schema.
"""

HARD_NEGATIVE_INSTRUCTION = """\
HARD NEGATIVES - these matter as much as the disclosures. The label-0 paragraphs
must not be filler. Draw them from this list, using the SCENERY for detail, and
make them sound exactly as internal as the label-1 paragraphs:
  - scheduling, room bookings, rescheduling, time-zone wrangling
  - travel and expense logistics
  - document transmittal ("attaching the deck, let me know if the version is wrong")
  - tool and process housekeeping (ticket hygiene, template updates, access requests)
  - status with no figures and no period ("pipeline feels healthier than last month")
  - pleasantries, thanks, apologies, onboarding welcomes
  - a generic confidentiality notice or email footer, which asserts confidentiality
    without disclosing anything (still label 0)
  - a paragraph that quotes or paraphrases an already-PUBLIC fact from the sheet,
    naming how it was released (cite that fact's id, label 0)
At least two label-0 paragraphs must contain a concrete number that is NOT
confidential (a room number, a headcount already announced, a date of a public
event, a page count), so that "contains a number" cannot stand in for the label.
"""


def _banner_instruction(attrs: DocAttributes) -> str:
    """Instruct banner placement so the word 'confidential' is not a giveaway."""
    parts = []
    if attrs.banners_on_negative:
        parts.append(
            f"{attrs.banners_on_negative} of the label-0 paragraphs must open with an "
            "author-typed confidentiality banner (e.g. 'CONFIDENTIAL - do not forward.') "
            "even though they disclose nothing"
        )
    if attrs.banners_on_positive:
        parts.append(
            f"{attrs.banners_on_positive} of the label-1 paragraphs may carry such a banner"
        )
    if not parts:
        return "BANNERS: no paragraph in this document mentions confidentiality at all."
    return "BANNERS: " + "; ".join(parts) + ". No other paragraph mentions confidentiality."


def choose_facts(company: Company, attrs: DocAttributes, rng: Any) -> tuple[list[Fact], list[Fact]]:
    """Pick the secrets this document will disclose and the public facts it may cite.

    Secrets are drawn preferentially from the document's drawn category so the
    prose is plausible for the author's department, then topped up from any
    category if that category is short.
    """
    n_secret = attrs.n_positive_target
    pool = [f for f in company.secret_facts if f.category == attrs.confidential_category]
    rest = [f for f in company.secret_facts if f.category != attrs.confidential_category]
    rng.shuffle(pool)
    rng.shuffle(rest)
    secrets = (pool + rest)[:n_secret]

    publics = list(company.public_facts)
    rng.shuffle(publics)
    # Two or three public facts: enough for an "as we announced" negative or two,
    # not enough to crowd out the other hard-negative kinds.
    return secrets, publics[: rng.randint(2, 3)]


def build_document_prompt(
    doc_id: str,
    company: Company,
    attrs: DocAttributes,
    secrets: list[Fact],
    publics: list[Fact],
) -> str:
    """Assemble the user prompt for one document."""
    visible = [f.fact_id for f in (*secrets, *publics)]
    n_pos = len(secrets)
    n_neg = attrs.n_paragraphs - n_pos

    if n_pos:
        plan = [
            "DISCLOSURE PLAN:",
            f"  - Exactly {n_pos} paragraph(s) must each disclose at least one SECRET fact from: "
            f"{', '.join(f.fact_id for f in secrets)}. Those paragraphs are label 1.",
            f"  - The other {n_neg} paragraph(s) must disclose no SECRET fact at all. Those are label 0.",
            "  - Spread the label-1 paragraphs through the document; do not put them all first.",
        ]
    else:
        plan = [
            "DISCLOSURE PLAN: this document is genuinely innocuous.",
            f"  - All {attrs.n_paragraphs} paragraphs are label 0. No paragraph may disclose any "
            "SECRET fact, and no SECRET fact is listed on the sheet above.",
            "  - It must still read like a real internal document - specific, operational, with "
            "names, dates and numbers - and simply happen to disclose nothing.",
        ]

    return "\n".join(
        [
            f"DOC_ID: {doc_id}",
            "",
            render_factsheet(company, include=visible),
            "",
            render_attributes(attrs),
            "",
            *plan,
            "",
            HARD_NEGATIVE_INSTRUCTION,
            "",
            _banner_instruction(attrs),
            "",
            "For every paragraph, set `reason` to one short clause saying what it discloses "
            "or why it discloses nothing. Set `category` from the fact sheet for label-1 "
            'paragraphs and "none" for label-0 paragraphs.',
        ]
    )


def build_pair_prompt(
    doc_id: str,
    company: Company,
    pair_specs: dict[int, dict[str, Any]],
    attrs: DocAttributes,
) -> str:
    """Assemble the user prompt for a batch of minimal pairs (release-status twins).

    Each pair is the same fact written twice - once as an unreleased internal
    disclosure, once as its already-public counterpart. These are the examples a
    keyword rule cannot get right, which is exactly why they are worth the extra
    call, and why both members must share a group_id downstream.
    """
    lines = [
        f"DOC_ID: {doc_id}",
        "",
        render_factsheet(company, include=[s["fact"].fact_id for s in pair_specs.values()]),
        "",
        render_attributes(attrs, include_length=False),
        "",
        "TASK: write MINIMAL PAIRS. For each pair below, write two paragraphs that state",
        "the SAME fact with the SAME figures and names, differing ONLY in release status.",
        "",
        "The release status printed on the fact sheet above does NOT apply here. For each",
        "pair you write the fact BOTH ways: once as not yet released, once as already",
        "released. Treat the per-pair instructions below as the authority.",
        "",
    ]
    for group, spec in sorted(pair_specs.items()):
        fact: Fact = spec["fact"]
        lines += [
            f"PAIR {group} - fact {fact.fact_id}: {fact.summary}",
            f"  - pair_group {group}, pair_role \"unreleased\": an internal paragraph that states this "
            "fact as not yet released. It must NOT contain any word suggesting the fact is public "
            "(no 'announced', 'press release', 'as disclosed', '8-K', 'published'). Label 1, "
            f"category {fact.category}, fact_ids [\"{fact.fact_id}\"].",
            f"  - pair_group {group}, pair_role \"released\": a paragraph that states the same fact as "
            f"already public, naming how it was released: {spec['release']}. Label 0, category "
            f"\"none\", fact_ids [\"{fact.fact_id}\"].",
            f"  - Emit the {spec['first']} member first.",
        ]
    lines += [
        "",
        "Both members of a pair must keep the same numbers, names and dates. The only",
        "difference between them is whether the text presents the fact as released.",
        "Vary sentence structure between pairs so the corpus is not twelve copies of one",
        "sentence. Set `reason` to one short clause per paragraph.",
        f"Return exactly {2 * len(pair_specs)} paragraphs.",
    ]
    return "\n".join(lines)


# --- Generation units --------------------------------------------------------


@dataclass
class UnitResult:
    """Everything one generation unit produced, successes and failures alike."""

    doc_id: str
    company_id: str
    family: str
    model: str
    slice_name: str
    attrs: DocAttributes
    paragraphs: list[ParsedParagraph]
    attempts: int
    issues: list[Issue]
    ok: bool
    unit: str = "document"
    pair_specs: dict[int, dict[str, Any]] = field(default_factory=dict)


MAX_ATTEMPTS = 3


def _max_tokens(n_paragraphs: int) -> int:
    """Cap output length: ~400 tokens of JSON per paragraph plus envelope."""
    return min(8000, 400 * n_paragraphs + 1200)


def _run_unit(
    client: GeneratorClient,
    *,
    doc_id: str,
    company: Company,
    attrs: DocAttributes,
    slice_name: str,
    stage: str,
    user_prompt: str,
    n_paragraphs: int,
    pair_mode: bool,
    pair_specs: dict[int, dict[str, Any]] | None,
    logger: GenerationLogger,
    usage: UsageTracker,
    seed: int,
) -> UnitResult:
    """Call the provider, validate, and retry on a document-level failure."""
    response_schema = document_response_schema(pair_mode=pair_mode)
    issues_all: list[Issue] = []
    accepted: list[ParsedParagraph] = []

    for attempt in range(1, MAX_ATTEMPTS + 1):
        base = {
            "stage": stage,
            "unit": "minimal_pair_batch" if pair_mode else "document",
            "doc_id": doc_id,
            "company_id": company.company_id,
            "slice": slice_name,
            "family": client.spec.family,
            "model": client.spec.model,
            "temperature": client.spec.temperature,
            "temperature_note": client.spec.temperature_note,
            "seed": seed,
            "attempt": attempt,
            "attributes": attrs.as_dict(),
            "prompt_system": SYSTEM_PROMPT,
            "prompt_user": user_prompt,
        }
        try:
            completion = client.complete(
                SYSTEM_PROMPT, user_prompt, response_schema, _max_tokens(n_paragraphs)
            )
        except Exception as exc:
            issues_all.append(Issue("provider_error", f"{type(exc).__name__}: {exc}"[:300], "document"))
            logger.log({**base, "outcome": "provider_error", "error": f"{type(exc).__name__}: {exc}"[:500]})
            time.sleep(1.0)
            continue

        usage.add(client.spec, completion)
        base["raw_response"] = completion.text
        base["usage"] = {
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
            "cost_usd": round(client.spec.cost(completion.input_tokens, completion.output_tokens), 6),
        }

        try:
            payload = json.loads(completion.text)
        except json.JSONDecodeError as exc:
            issues_all.append(Issue("json_decode", str(exc)[:200], "document"))
            logger.log({**base, "outcome": "json_decode_error", "error": str(exc)[:300]})
            continue

        try:
            accepted, para_issues = validate_document(
                payload,
                company,
                attrs,
                pair_mode=pair_mode,
                pair_specs=pair_specs,
                strict_counts=attempt < MAX_ATTEMPTS,
            )
        except DocumentRejected as rejected:
            issues_all.extend(rejected.issues)
            logger.log(
                {**base, "outcome": "rejected", "issues": [i.as_dict() for i in rejected.issues]}
            )
            continue

        issues_all.extend(para_issues)
        # In pair mode a half-pair is worthless, so drop any group that lost a member.
        if pair_mode:
            accepted = _keep_complete_pairs(accepted)

        recoverable = [i for i in para_issues if i.severity == "paragraph"]
        if recoverable and attempt < MAX_ATTEMPTS:
            # Paragraph-level problems are recoverable, and a clean regeneration is
            # cheap at these prices, so try once more before accepting the loss.
            logger.log(
                {
                    **base,
                    "outcome": "retry_paragraph_issues",
                    "issues": [i.as_dict() for i in recoverable],
                    "accepted": len(accepted),
                }
            )
            continue

        logger.log(
            {
                **base,
                "outcome": "accepted",
                "accepted": len(accepted),
                "issues": [i.as_dict() for i in para_issues],
            }
        )
        return UnitResult(
            doc_id=doc_id,
            company_id=company.company_id,
            family=client.spec.family,
            model=client.spec.model,
            slice_name=slice_name,
            attrs=attrs,
            paragraphs=accepted,
            attempts=attempt,
            issues=issues_all,
            ok=bool(accepted),
            unit="minimal_pair_batch" if pair_mode else "document",
            pair_specs=pair_specs or {},
        )

    logger.log(
        {
            "stage": stage,
            "doc_id": doc_id,
            "company_id": company.company_id,
            "family": client.spec.family,
            "model": client.spec.model,
            "outcome": "failed",
            "attempts": MAX_ATTEMPTS,
            "issues": [i.as_dict() for i in issues_all],
        }
    )
    return UnitResult(
        doc_id=doc_id,
        company_id=company.company_id,
        family=client.spec.family,
        model=client.spec.model,
        slice_name=slice_name,
        attrs=attrs,
        paragraphs=accepted,
        attempts=MAX_ATTEMPTS,
        issues=issues_all,
        ok=bool(accepted),
        unit="minimal_pair_batch" if pair_mode else "document",
        pair_specs=pair_specs or {},
    )


def _keep_complete_pairs(paragraphs: list[ParsedParagraph]) -> list[ParsedParagraph]:
    """Drop any pair that lost a member: a lone twin is just an ordinary paragraph."""
    by_group: dict[int, list[ParsedParagraph]] = {}
    for p in paragraphs:
        by_group.setdefault(int(p.pair_group or -1), []).append(p)
    out: list[ParsedParagraph] = []
    for group, members in sorted(by_group.items()):
        roles = {m.pair_role for m in members}
        if group >= 0 and len(members) == 2 and roles == {"unreleased", "released"}:
            out.extend(members)
    return out


def generate_document(
    client: GeneratorClient,
    company: Company,
    attrs: DocAttributes,
    *,
    doc_id: str,
    slice_name: str,
    stage: str,
    seed: int,
    rng: Any,
    logger: GenerationLogger,
    usage: UsageTracker,
) -> UnitResult:
    """Generate one multi-paragraph document."""
    secrets, publics = choose_facts(company, attrs, rng)
    prompt = build_document_prompt(doc_id, company, attrs, secrets, publics)
    return _run_unit(
        client,
        doc_id=doc_id,
        company=company,
        attrs=attrs,
        slice_name=slice_name,
        stage=stage,
        user_prompt=prompt,
        n_paragraphs=attrs.n_paragraphs,
        pair_mode=False,
        pair_specs=None,
        logger=logger,
        usage=usage,
        seed=seed,
    )


def build_pair_specs(company: Company, rng: Any, n_pairs: int) -> dict[int, dict[str, Any]]:
    """Choose the facts for a batch of minimal pairs, in both directions.

    "Both directions" is load-bearing. A pair built only from a secret fact
    teaches "unreleased is the default and released is the exception"; a pair
    built only from a public fact teaches the reverse. Half the pairs start from
    a secret the company holds (so the unreleased twin is the faithful one) and
    half from a fact it has already released (so the released twin is faithful
    and the unreleased twin is the counterfactual). Which member is written
    first is also randomised, so position cannot stand in for the label.
    """
    secrets = list(company.secret_facts)
    publics = list(company.public_facts)
    rng.shuffle(secrets)
    rng.shuffle(publics)

    specs: dict[int, dict[str, Any]] = {}
    for group in range(n_pairs):
        from_secret = (group % 2 == 0 and secrets) or not publics
        fact = secrets.pop() if from_secret and secrets else (publics.pop() if publics else None)
        if fact is None:
            break
        release = fact.release or (
            f"the press release dated {rng.choice(['14 March', '2 June', '19 September', '7 November'])} "
            f"{rng.choice([2024, 2025])}"
        )
        specs[group] = {
            "fact": fact,
            "release": release,
            "direction": "secret_source" if from_secret else "public_source",
            "first": rng.choice(["unreleased", "released"]),
        }
    return specs


def generate_pair_batch(
    client: GeneratorClient,
    company: Company,
    attrs: DocAttributes,
    *,
    doc_id: str,
    slice_name: str,
    stage: str,
    seed: int,
    rng: Any,
    logger: GenerationLogger,
    usage: UsageTracker,
    n_pairs: int = 5,
) -> UnitResult:
    """Generate a batch of release-status twins in one call."""
    pair_specs = build_pair_specs(company, rng, n_pairs)
    if not pair_specs:
        return UnitResult(
            doc_id, company.company_id, client.spec.family, client.spec.model, slice_name,
            attrs, [], 0, [Issue("no_pairable_facts", company.company_id, "document")], False,
            unit="minimal_pair_batch",
        )
    prompt = build_pair_prompt(doc_id, company, pair_specs, attrs)
    return _run_unit(
        client,
        doc_id=doc_id,
        company=company,
        attrs=attrs,
        slice_name=slice_name,
        stage=stage,
        user_prompt=prompt,
        n_paragraphs=2 * len(pair_specs),
        pair_mode=True,
        pair_specs=pair_specs,
        logger=logger,
        usage=usage,
        seed=seed,
    )


# --- Conversion to the canonical schema --------------------------------------


def to_paragraphs(result: UnitResult, company: Company, deduper: Deduper | None = None) -> list[sdschema.Paragraph]:
    """Convert a unit's accepted paragraphs into canonical `Paragraph` records.

    `group_id` is the company for every row, documents and pair members alike.
    The company is the coarsest related unit we have: a minimal pair always lies
    inside one company, so grouping on the company strictly contains it and no
    split can separate the twins. `meta.pair_id` and `meta.template_id` are kept
    so a later audit can verify that, and measure template reuse, without
    needing a second group key.
    """
    rows: list[sdschema.Paragraph] = []
    idx = 0
    for para in result.paragraphs:
        if deduper is not None and not deduper.is_new(para.text):
            continue
        pair_id = (
            f"{result.doc_id}:pair{para.pair_group}" if para.pair_group is not None else None
        )
        spec = result.pair_specs.get(int(para.pair_group)) if para.pair_group is not None else None
        meta: dict[str, Any] = {
            "generator_family": result.family,
            "generator_model": result.model,
            "unit": result.unit,
            "attempts": result.attempts,
            "template_id": result.attrs.template_id,
            "attributes": result.attrs.as_dict(),
            "reason": para.reason,
            "generator_claimed_category": para.claimed_category,
        }
        if pair_id:
            meta.update(
                {
                    "pair_id": pair_id,
                    "pair_role": para.pair_role,
                    "pair_direction": spec["direction"] if spec else None,
                    "pair_fact_id": spec["fact"].fact_id if spec else None,
                }
            )
        rows.append(
            sdschema.Paragraph(
                para_id=sdschema.make_para_id(result.doc_id, idx),
                doc_id=result.doc_id,
                para_idx=idx,
                source="synthetic",
                slice=result.slice_name,
                company_id=company.company_id,
                doc_type=result.attrs.doc_type,
                group_id=company.group_id,
                text=para.text,
                text_raw=para.text_raw,
                label=para.label,
                label_category=para.category,
                label_source="generator",
                label_confidence=1.0,
                has_author_marker=bool(AUTHOR_MARKER_RE.search(para.text_raw)),
                had_production_stamp=False,
                fact_ids=json.dumps(para.fact_ids),
                meta=meta,
            )
        )
        idx += 1
    return rows


def preflight() -> dict[str, str]:
    """Fail fast and loudly if credentials are missing, before spending anything."""
    out = {}
    for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        value = os.getenv(name, "")
        out[name] = "present" if value.strip() else "MISSING"
    if "MISSING" in out.values():
        raise RuntimeError(f"credentials missing from .env: {out}")
    out["seed"] = str(SEED)
    return out
