"""Educational content generation (Eden AI / Puter.js / Google Gemini).

Responsibilities
----------------
* Build a carefully engineered prompt from the user's topic, educational level
  and requested infographic style.
* Call the configured content provider asking for **structured JSON** that
  matches the :class:`InfographicContent` Pydantic schema. Providers are tried
  in order - Eden AI free models, then Puter.js, then Gemini (with a per-model
  fallback chain).
* Validate (and, if necessary, repair) the model output before it is allowed
  anywhere near the renderer.

The generated text is the *only* source of the educational copy in the final
infographic. Image models are never trusted to render words - see
:mod:`image_generator`.
"""

# EduGraph AI | ai_content.py - turns a topic into validated educational text (the lesson copy).
# Flow: build_prompt() -> call a content provider (Eden AI -> Puter -> Gemini) -> Pydantic schema check -> one repair pass if invalid.

from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

from utils import (
    EduGraphError,
    get_env,
    get_logger,
    get_secret,
    require_secret,
)

logger = get_logger(__name__)

GEMINI_KEY_CANDIDATES = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_API_KEY")
#: Puter.js is keyless on the developer side but backend calls need a one-time
#: auth token (Puter dashboard -> Account -> API token). Any of these env vars.
PUTER_KEY_CANDIDATES = ("PUTER_AUTH_TOKEN", "PUTER_API_KEY", "PUTER_TOKEN")
#: Puter exposes an OpenAI-compatible REST endpoint, so the backend can call it
#: directly (no Node runtime or browser login needed).
PUTER_BASE_URL = "https://api.puter.com/puterai/openai/v1"
DEFAULT_PUTER_MODEL = "gpt-5.4-nano"
#: Eden AI is an OpenAI-compatible aggregator. Its "free" models are billed at
#: $0, which makes it a good default provider for this app.
EDEN_KEY_CANDIDATES = ("EDEN_API_KEY", "EDENAI_API_KEY")
EDEN_BASE_URL = "https://api.edenai.run/v3"
DEFAULT_EDEN_MODEL = "north-mini-code-1.0"
#: Free ($0) Eden models tried, best-first. Model ids must be sent WITHOUT a
#: provider prefix so Eden can route them to a free provider.
DEFAULT_EDEN_FALLBACKS = (
    "north-mini-code-1.0",
    "olala-v1.0-mini-7a1b",
    "north-small-translate-1.0",
    "mistral-7b-instruct-v0.2-lora",
)
DEFAULT_MODEL = "gemini-3.5-flash"
#: Static models tried (best-first) when the configured model is rate-limited or
#: unavailable. Every Gemini model has its own quota, so a fallback usually
#: succeeds. These names are a starting point - the app additionally asks the
#: API which *other* models the key can call (see :func:`_discover_models`), so
#: newly released models are picked up without a code change. Override the whole
#: list with the GEMINI_MODEL_FALLBACKS env var.
DEFAULT_MODEL_FALLBACKS = (
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
)

#: Model names containing any of these are not usable text-completion models.
_EXCLUDED_MODEL_MARKERS = (
    "image", "banana", "imagen", "veo", "embedding", "embed", "tts", "audio", "live", "aqa",
)

#: Upper bound on how many models a single generation will try, so an
#: all-models-exhausted failure still returns in a reasonable time.
_MAX_MODEL_ATTEMPTS = 12

_HEADING_WORDS = 8
_BODY_WORDS = 55


def _model_candidates(primary: str) -> List[str]:
    """Ordered models to try: the configured one first, then the configured set."""
    raw = get_env("GEMINI_MODEL_FALLBACKS", "")
    configured = [part.strip() for part in raw.split(",") if part.strip()] if raw else list(DEFAULT_MODEL_FALLBACKS)
    ordered: List[str] = []
    for name in [primary, *configured]:
        if name and name not in ordered:
            ordered.append(name)
    return ordered[:_MAX_MODEL_ATTEMPTS]


def _model_rank(name: str) -> Tuple[int, int, int, float]:
    """Sort key that puts cheap, current, generally-available models first."""
    lowered = name.lower()
    match = re.search(r"(\d+(?:\.\d+)?)", lowered)
    version = float(match.group(1)) if match else 0.0
    return (
        1 if "flash" in lowered else 0,          # prefer flash over pro/gemma
        0 if "pro" in lowered else 1,            # ...and non-pro over pro
        0 if ("preview" in lowered or "exp" in lowered) else 1,
        version,                                 # newest first
    )


def _discover_models(api_key: str) -> List[str]:
    """Ask the API which *other* text models this key can call (best-first).

    Called only after the static candidate list is exhausted, so the extra
    round-trip never slows down the normal path. Any failure returns an empty
    list - discovery is best-effort and must never mask the original error.
    """
    try:
        client = _client(api_key)
        names: List[str] = []
        for model in client.models.list():
            name = (getattr(model, "name", "") or "").split("/")[-1]
            if not name:
                continue
            actions = (
                getattr(model, "supported_actions", None)
                or getattr(model, "supported_generation_methods", None)
                or []
            )
            if actions and "generateContent" not in actions:
                continue
            if any(marker in name.lower() for marker in _EXCLUDED_MODEL_MARKERS):
                continue
            names.append(name)
        return sorted(set(names), key=_model_rank, reverse=True)
    except Exception as exc:  # noqa: BLE001 - discovery is best-effort
        logger.debug("Could not list Gemini models: %s", exc)
        return []


def _all_models_failed(
    quota_error: Optional[BaseException],
    configured: str,
    attempted: List[str],
    reason: str = "",
) -> EduGraphError:
    """Build the final error once every candidate model has been tried."""
    tried = ", ".join(attempted)
    if quota_error is not None:
        return EduGraphError(
            _quota_message(quota_error, configured)
            + f" Every model available to this key was rate-limited "
            f"({len(attempted)} tried: {tried})."
        )
    prefix = f"{reason} " if reason else ""
    return EduGraphError(f"{prefix}No Gemini model accepted the request. Models tried: {tried}.")


def _is_quota_error(exc: BaseException) -> bool:
    """True when ``exc`` is a Gemini 429 / RESOURCE_EXHAUSTED / quota failure."""
    text = str(exc).upper()
    return "RESOURCE_EXHAUSTED" in text or "429" in text or "QUOTA" in text


def _should_fallback(exc: BaseException) -> bool:
    """True when retrying with a *different* model could plausibly succeed.

    Quota limits are per model, a mis-typed model name is a plain "not found",
    and an overloaded model (503/504 "high demand") is a per-model condition -
    all three fail fast and are worth another model. Anything else (e.g. a bad
    API key) would fail identically everywhere, so it propagates immediately.
    """
    if _is_quota_error(exc):
        return True
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "not found", "not_found", "404", "unsupported", "does not exist", "invalid model",
            "503", "unavailable", "high demand", "overload", "504", "deadline_exceeded", "deadline expired",
        )
    )


def _retry_hint(text: str) -> str:
    """Human-readable "retry in …" extracted from a Gemini error payload."""
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?\s*(\d+(?:\.\d+)?)s", text)
    if not match:
        match = re.search(r"retry in\s+((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?)", text)
        if match and match.group(1):
            return f"Retry in about {match.group(1)}. "
        return "Retry once the quota resets. "
    seconds = float(match.group(1))
    if seconds >= 3600:
        when = f"{seconds / 3600:.1f} hours"
    elif seconds >= 60:
        when = f"{seconds / 60:.0f} minutes"
    else:
        when = f"{seconds:.0f} seconds"
    return f"Retry in about {when}. "


def _quota_message(exc: BaseException, model: str) -> str:
    """A clear, actionable message for an exhausted Gemini quota."""
    return (
        f"Gemini quota exhausted for model '{model}' (429 RESOURCE_EXHAUSTED). "
        f"{_retry_hint(str(exc))}"
        "The free tier allows only a small number of requests per day per model. "
        "Wait for the reset, set GEMINI_MODEL (or GEMINI_MODEL_FALLBACKS) to a different "
        "model, or enable billing on the Google Cloud project behind this API key."
    )


# ---------------------------------------------------------------------------
# Pydantic schema for the structured AI output
# ---------------------------------------------------------------------------


class Section(BaseModel):
    """A single educational section of the infographic."""

    heading: str = Field(..., description="Concise section heading (2-6 words).")
    body: str = Field(..., description="2-3 short educational sentences (max ~55 words).")
    icon: str = Field("", description="A single emoji that represents this section.")

    @field_validator("heading", "body", "icon", mode="before")
    @classmethod
    def _clean(cls, value: object) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()

    @field_validator("heading")
    @classmethod
    def _heading_length(cls, value: str) -> str:
        if not value:
            raise ValueError("Section heading must not be empty.")
        words = value.split()
        return " ".join(words[:_HEADING_WORDS]) if len(words) > _HEADING_WORDS else value

    @field_validator("icon")
    @classmethod
    def _single_icon(cls, value: str) -> str:
        return value[:4]


class InfographicContent(BaseModel):
    """The full validated payload returned by Gemini for one infographic."""

    title: str = Field(..., description="Punchy infographic title (max 80 characters).")
    subtitle: str = Field(..., description="One-line subtitle that frames the topic.")
    introduction: str = Field(..., description="2-3 sentence introduction (max ~60 words).")
    sections: List[Section] = Field(..., description="3 to 5 educational sections.")
    key_facts: List[str] = Field(..., description="3 to 5 short standalone facts.")
    conclusion: str = Field(..., description="1-2 sentence takeaway.")
    visual_theme: str = Field("", description="Short description of the illustration style.")
    layout_style: str = Field(
        "",
        description="Preferred infographic layout for this topic: 'list', 'grid' or 'split'.",
    )
    image_prompts: List[str] = Field(
        default_factory=list,
        description="One descriptive illustration prompt per section (same order).",
    )
    suggested_palette: List[str] = Field(
        default_factory=list,
        description="3-5 hex colours that suit the topic.",
    )

    # -- normalisation ------------------------------------------------------
    @model_validator(mode="before")
    @classmethod
    def _strip_fences(cls, data: object) -> object:
        """Tolerate models that wrap the JSON in ```json ... ``` fences."""
        if isinstance(data, str):
            return _extract_json(data)
        if isinstance(data, dict):
            for key in ("title", "subtitle", "introduction", "conclusion", "visual_theme"):
                if isinstance(data.get(key), str):
                    data[key] = data[key].strip()
            return data
        return data

    @field_validator("title", "subtitle", "introduction", "conclusion", mode="before")
    @classmethod
    def _clean_text(cls, value: object) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()

    @field_validator("title")
    @classmethod
    def _title_length(cls, value: str) -> str:
        if not value:
            raise ValueError("Title must not be empty.")
        return value[:80]

    @field_validator("sections")
    @classmethod
    def _section_count(cls, value: List[Section]) -> List[Section]:
        if len(value) < 3:
            raise ValueError(f"At least 3 sections are required, received {len(value)}.")
        if len(value) > 5:
            logger.info("Trimming %d sections down to 5.", len(value))
            return value[:5]
        return value

    @field_validator("key_facts", mode="before")
    @classmethod
    def _facts(cls, value: object) -> List[str]:
        if isinstance(value, str):
            value = [part for part in re.split(r"[\n;]+", value) if part.strip()]
        facts = [re.sub(r"\s+", " ", str(item)).strip() for item in (value or [])]
        facts = [f for f in facts if f]
        if len(facts) < 3:
            raise ValueError("At least 3 key facts are required.")
        return facts[:5]

    @field_validator("image_prompts", "suggested_palette", mode="before")
    @classmethod
    def _string_lists(cls, value: object) -> List[str]:
        if isinstance(value, str):
            value = [value]
        return [re.sub(r"\s+", " ", str(item)).strip() for item in (value or []) if str(item).strip()]

    @field_validator("suggested_palette")
    @classmethod
    def _valid_palette(cls, value: List[str]) -> List[str]:
        valid: List[str] = []
        for colour in value:
            match = re.fullmatch(r"#?([0-9a-fA-F]{6})", colour)
            if match:
                valid.append("#" + match.group(1).upper())
        return valid[:5]

    @field_validator("layout_style", mode="before")
    @classmethod
    def _layout_style(cls, value: object) -> str:
        """Normalise the model's layout hint to one of list/grid/split (else "")."""
        key = re.sub(r"[^a-z]", "", str(value or "").lower())
        aliases = {
            "list": "list", "stack": "list", "stacked": "list", "singlecolumn": "list",
            "classic": "list", "standard": "list", "linear": "list", "timeline": "list",
            "grid": "grid", "twocolumn": "grid", "twocolumns": "grid", "columns": "grid",
            "gallery": "grid", "cards": "grid", "matrix": "grid", "quadrant": "grid",
            "split": "split", "sidebar": "split", "twopanel": "split", "dashboard": "split",
            "magazine": "split",
        }
        return aliases.get(key, "")

    # -- convenience --------------------------------------------------------
    def section_prompts(self) -> List[str]:
        """Return one illustration prompt per section, padding when missing."""
        prompts = list(self.image_prompts)
        while len(prompts) < len(self.sections):
            section = self.sections[len(prompts)]
            prompts.append(f"Illustration representing {section.heading}.")
        return prompts[: len(self.sections)]


def _loads_json(text: str) -> dict:
    """Parse a JSON object, repairing the formatting mistakes models often make.

    ``json.loads`` is strict, but models routinely emit JSON with unquoted keys,
    trailing commas or ``//`` comments - all of which are *valid JavaScript* but
    invalid JSON. Taking the naive ``model_validate_json`` path would surface
    these as an opaque "Invalid JSON: key must be a string" error, so we repair
    the common cases before parsing.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    repaired = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)   # /* block */ comments
    repaired = re.sub(r"(?m)^\s*//.*$", "", repaired)            # // line comments
    repaired = re.sub(r",(\s*[}\]])", r"\1", repaired)           # trailing commas
    # Bare (unquoted) object keys -> quoted, e.g. `{ title:` or `, sections:`
    repaired = re.sub(r'([\{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', repaired)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse the model response as JSON: {exc}") from exc


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model response string."""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in the model response.")
    return _loads_json(text[start : end + 1])


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_SYSTEM_INSTRUCTION = (
    "You are an expert instructional designer who turns topics into clear, accurate, "
    "classroom-ready educational infographics. You always respond with a single valid "
    "JSON object and never with prose, markdown or code fences."
)


def build_prompt(topic: str, level: str, style: str, extra_notes: str = "") -> str:
    """Compose the content-generation prompt sent to Gemini."""
    notes = f"\nAdditional constraints from the editor: {extra_notes.strip()}" if extra_notes.strip() else ""
    return f"""Create the copy for an educational infographic.

TOPIC / BRIEF:
\"\"\"{topic.strip()}\"\"\"

TARGET AUDIENCE: {level}
INFOGRAPHIC STYLE: {style}{notes}

Requirements:
- title: a punchy title of at most 8 words that names the topic.
- subtitle: a single framing sentence of at most 15 words.
- introduction: 2 sentences (hard limit 35 words) that set context and say why it matters.
- sections: between 3 and 4 sections. Each section has:
    * heading: 2-6 words, no trailing punctuation;
    * body: 1-2 factual sentences (hard limit 30 words) pitched at the target audience;
    * icon: exactly one emoji representing the section.
- key_facts: 3-4 memorable standalone facts, each under 15 words.
- conclusion: 1-2 sentences summarising the takeaway.
- image_prompts: exactly one DIFFERENT descriptive English prompt per section, describing a
  clean flat-vector educational illustration of that section's idea. Prompts must describe
  objects, scenes and colours only. They must explicitly forbid text/words/letters/numbers.
- suggested_palette: 3-5 hex colours (like "#1F6FEB") that suit this topic and style.
- visual_theme: a short phrase describing the overall visual theme.
- layout_style: pick the SINGLE layout that best fits THIS topic and vary it between topics:
    * "grid"  - a two-column grid of section cards; best when each section is a distinct
      component, mechanism, part or diagram (e.g. an architecture, a system, a set of parts);
    * "split" - a two-column magazine layout with the narrative on one side; best for concise,
      factual, comparison or reference topics;
    * "list"  - one top-to-bottom column; best for narrative, chronological or text-heavy topics.

Accuracy rules: only state well-established facts; never invent statistics, dates or citations;
keep language concise, precise and jargon-free for the stated audience.
"""


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _client(api_key: str):
    """Create (and cache) a Gemini client for the given key.

    The client is configured with an explicit timeout and a bounded retry
    policy. Without this the SDK retries transient 5xx errors with exponential
    backoff and no overall deadline, which can leave a request hanging for
    minutes; here every request fails fast enough to report a clear error.
    """
    from google import genai  # imported lazily so the app can start without the SDK
    from google.genai import types

    http_options = types.HttpOptions(
        timeout=int(get_env("GEMINI_TIMEOUT_MS", "90000") or 90000),
        retry_options=types.HttpRetryOptions(
            attempts=int(get_env("GEMINI_MAX_ATTEMPTS", "2") or 2),
            initial_delay=1.0,
            max_delay=8.0,
            exp_base=2.0,
            jitter=0.3,
        ),
    )
    return genai.Client(api_key=api_key, http_options=http_options)


def gemini_available() -> bool:
    """True when a Gemini API key is configured."""
    return bool(get_secret(GEMINI_KEY_CANDIDATES))


# ---------------------------------------------------------------------------
# Puter.js provider (keyless for developers; OpenAI-compatible REST endpoint)
# ---------------------------------------------------------------------------


def puter_available() -> bool:
    """True when a Puter auth token is configured."""
    return bool(get_secret(PUTER_KEY_CANDIDATES))


def _generate_puter(prompt: str) -> str:
    """Call Puter's OpenAI-compatible endpoint and return the response text.

    Puter routes to hundreds of models behind one keyless-for-developers
    endpoint; we authenticate with a token from the Puter dashboard.
    """
    import requests  # imported lazily to keep app start-up light

    token = require_secret(PUTER_KEY_CANDIDATES, "Puter auth token")
    model = get_env("PUTER_MODEL", DEFAULT_PUTER_MODEL) or DEFAULT_PUTER_MODEL
    timeout = float(get_env("PUTER_TIMEOUT_S", "90") or 90)

    try:
        response = requests.post(
            f"{PUTER_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.8,
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise EduGraphError(f"Puter request failed: {exc}") from exc

    if response.status_code == 401:
        raise EduGraphError(
            "Puter rejected the auth token (401). Create a fresh token at "
            "puter.com/dashboard#account and update PUTER_AUTH_TOKEN."
        )
    if response.status_code >= 400:
        raise EduGraphError(
            f"Puter returned HTTP {response.status_code}: {response.text[:200]}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise EduGraphError("Puter returned a non-JSON response.") from exc

    choices = data.get("choices") or []
    content = (choices[0].get("message") or {}).get("content") if choices else None
    if isinstance(content, list):  # some providers return content parts
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    text = content if isinstance(content, str) else ""
    if not text.strip():
        raise EduGraphError("Puter returned an empty response.")
    return text


# ---------------------------------------------------------------------------
# Eden AI provider (OpenAI-compatible aggregator; free models billed at $0)
# ---------------------------------------------------------------------------


class _ProviderHTTPError(EduGraphError):
    """HTTP failure from an OpenAI-compatible provider, carrying the status."""

    def __init__(self, provider: str, status: int, detail: str) -> None:
        super().__init__(f"{provider} returned HTTP {status}: {detail}")
        self.status = status


def eden_available() -> bool:
    """True when an Eden AI API key is configured."""
    return bool(get_secret(EDEN_KEY_CANDIDATES))


def _eden_models(primary: str) -> List[str]:
    """Ordered Eden models to try: the configured one first, then the free set."""
    ordered: List[str] = []
    for name in [primary, *DEFAULT_EDEN_FALLBACKS]:
        if name and name not in ordered:
            ordered.append(name)
    return ordered


def _generate_eden(prompt: str, model: str) -> str:
    """Call Eden AI's OpenAI-compatible endpoint and return the response text."""
    import requests  # imported lazily to keep app start-up light

    api_key = require_secret(EDEN_KEY_CANDIDATES, "Eden AI API key")
    timeout = float(get_env("EDEN_TIMEOUT_S", "120") or 120)

    try:
        response = requests.post(
            f"{EDEN_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": int(get_env("EDEN_MAX_TOKENS", "4000") or 4000),
                "temperature": 0.8,
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise EduGraphError(f"Eden AI request failed: {exc}") from exc

    if response.status_code >= 400:
        raise _ProviderHTTPError("Eden AI", response.status_code, response.text[:200])

    try:
        data = response.json()
    except ValueError as exc:
        raise EduGraphError("Eden AI returned a non-JSON response.") from exc

    choices = data.get("choices") or []
    content = (choices[0].get("message") or {}).get("content") if choices else None
    if isinstance(content, list):  # some providers return content parts
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    text = content if isinstance(content, str) else ""
    if not text.strip():
        raise EduGraphError(f"Eden AI model '{model}' returned an empty response.")
    return text


def _eden_chain(prompt: str, configured: str) -> str:
    """Try the configured free Eden model and its free fallbacks.

    Free models are shared, so any single one may be rate-limited (429) or
    out of credit for a given provider (402); a different free model usually
    succeeds. Only an invalid key (401) is fatal and aborts the chain.
    """
    attempted: List[str] = []
    last_error: Optional[BaseException] = None
    for model in _eden_models(configured):
        attempted.append(model)
        try:
            return _generate_eden(prompt, model)
        except _ProviderHTTPError as exc:
            if exc.status == 401:
                raise EduGraphError(
                    "Eden AI rejected the API key (401). Check EDEN_API_KEY in `.env`."
                ) from exc
            last_error = exc
            logger.warning("Eden AI model '%s' unusable (HTTP %s); trying another.", model, exc.status)
        except EduGraphError as exc:
            last_error = exc
            logger.warning("Eden AI model '%s' unusable (%s); trying another.", model, exc.__class__.__name__)
    raise EduGraphError(
        f"Eden AI failed on every free model ({', '.join(attempted)}). Last error: {last_error}"
    )


def _generate_raw(prompt: str, api_key: str, model: str) -> str:
    """Call Gemini and return the raw response text (JSON mode when possible)."""
    from google.genai import types

    client = _client(api_key)

    # Prefer schema-constrained JSON. Some model/SDK combinations reject the
    # richer Pydantic schema, in which case we retry with JSON mime type only.
    attempts = [
        types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=InfographicContent,
            temperature=0.8,
        ),
        types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            temperature=0.8,
        ),
    ]

    last_error: Optional[Exception] = None
    # Hard wall-clock cap across every attempt, so a badly degraded API surfaces
    # as a clear error instead of an apparently endless "Analysing…" spinner.
    deadline = time.time() + float(get_env("GEMINI_TOTAL_TIMEOUT_S", "180") or 180)
    for config in attempts:
        if time.time() > deadline:
            logger.warning("Gemini total time budget exhausted; giving up.")
            break
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            text = getattr(response, "text", None)
            if text:
                return text
            parsed = getattr(response, "parsed", None)
            if parsed is not None:
                return json.dumps(parsed.model_dump() if hasattr(parsed, "model_dump") else parsed)
            raise EduGraphError("Gemini returned an empty response.")
        except Exception as exc:  # noqa: BLE001 - SDK raises several unrelated types
            last_error = exc
            logger.warning("Gemini attempt with schema failed (%s); retrying.", exc.__class__.__name__)
    if last_error is not None and _is_quota_error(last_error):
        raise EduGraphError(_quota_message(last_error, model)) from last_error
    raise EduGraphError(
        f"Gemini did not respond in time (last error: {last_error}). "
        "This is usually a temporary service-load issue - please retry."
    ) from last_error


def _repair_prompt(prompt: str, bad_output: str, error: str) -> str:
    """Build the "fix your JSON" prompt shared by every provider."""
    return (
        f"{prompt}\n\nThe previous JSON response was rejected by the validator with this error:\n"
        f"{error}\n\nHere is the rejected response:\n{bad_output}\n\n"
        "Return ONLY a corrected JSON object that satisfies every requirement."
    )


def _repair(prompt: str, bad_output: str, error: str, api_key: str, model: str) -> str:
    """Ask Gemini to fix a response that failed schema validation."""
    from google.genai import types

    client = _client(api_key)
    response = client.models.generate_content(
        model=model,
        contents=_repair_prompt(prompt, bad_output, error),
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=InfographicContent,
            temperature=0.4,
        ),
    )
    return getattr(response, "text", "") or ""


def _repair_any(prompt: str, bad_output: str, error: str) -> str:
    """Fix a schema-invalid response using whichever provider is available."""
    repair_prompt = _repair_prompt(prompt, bad_output, error)
    if eden_available():
        try:
            return _eden_chain(repair_prompt, get_env("EDEN_MODEL", DEFAULT_EDEN_MODEL) or DEFAULT_EDEN_MODEL)
        except EduGraphError as exc:
            logger.warning("Eden AI repair failed (%s); trying another provider.", exc)
    if puter_available():
        try:
            return _generate_puter(repair_prompt)
        except EduGraphError as exc:
            logger.warning("Puter.js repair failed (%s); trying Gemini.", exc)
    if gemini_available():
        api_key = require_secret(GEMINI_KEY_CANDIDATES, "Gemini API key")
        model = get_env("GEMINI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL
        return _repair(prompt, bad_output, error, api_key, model)
    raise EduGraphError("No provider was available to repair the response.")


def _gemini_chain(prompt: str, api_key: str, configured: str) -> Tuple[str, str]:
    """Try the configured Gemini model and its fallbacks.

    Returns ``(raw_json, model_used)``. Quota limits and availability are per
    model, so a failure on one model is retried against the others before the
    chain gives up with an aggregated error.
    """
    raw = ""
    model = configured
    candidates = _model_candidates(configured)
    attempted: List[str] = []
    quota_error: Optional[EduGraphError] = None
    discovered = False
    budget_hit = False
    # Chain-wide wall clock, so a cluster of slow/overloaded models cannot keep
    # the UI spinning indefinitely.
    deadline = time.time() + float(get_env("GEMINI_FALLBACK_BUDGET_S", "300") or 300)
    index = 0
    while index < len(candidates):
        candidate = candidates[index]
        index += 1
        if attempted and time.time() > deadline:
            logger.warning("Gemini fallback time budget exhausted after %d model(s).", len(attempted))
            budget_hit = True
            break
        attempted.append(candidate)
        try:
            raw = _generate_raw(prompt, api_key, candidate)
            model = candidate
            if candidate != configured:
                logger.warning("Fell back to Gemini model '%s'.", candidate)
            break
        except EduGraphError as exc:
            if not _should_fallback(exc):
                raise
            if _is_quota_error(exc):
                quota_error = exc
            logger.warning("Gemini model '%s' unusable (%s); trying another.", candidate, exc.__class__.__name__)
            # Once the static list is exhausted, ask the API for any other
            # text models this key can call (each has its own quota).
            if index >= len(candidates) and not discovered:
                discovered = True
                extra = [name for name in _discover_models(api_key) if name not in candidates]
                if extra:
                    logger.info("Discovered %d additional Gemini model(s) to try.", len(extra))
                    candidates.extend(extra[:_MAX_MODEL_ATTEMPTS])
    if not raw:
        raise _all_models_failed(
            quota_error,
            configured,
            attempted,
            reason="Timed out while trying alternative Gemini models." if budget_hit else "",
        )
    return raw, model


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_content(
    topic: str,
    level: str,
    style: str,
    extra_notes: str = "",
    model: Optional[str] = None,
) -> InfographicContent:
    """Generate and validate infographic copy for ``topic``.

    Raises
    ------
    EduGraphError
        If the topic is empty, the key is missing, or the model could not be
        coaxed into returning schema-valid JSON.
    """
    topic = (topic or "").strip()
    if len(topic) < 3:
        raise EduGraphError("Please enter a topic or brief of at least 3 characters.")

    if not eden_available() and not puter_available() and not gemini_available():
        raise MissingCredentialError(
            "No content provider is configured. Set EDEN_API_KEY (free Eden AI models), "
            "create a token at puter.com/dashboard#account and set PUTER_AUTH_TOKEN "
            "(keyless Puter), or set GEMINI_API_KEY."
        )

    prompt = build_prompt(topic, level, style, extra_notes)

    # Provider 1: Eden AI free models - fast and billed at $0.
    raw = ""
    if eden_available():
        try:
            raw = _eden_chain(prompt, get_env("EDEN_MODEL", DEFAULT_EDEN_MODEL) or DEFAULT_EDEN_MODEL)
            logger.info("Content generated via Eden AI.")
        except EduGraphError as exc:
            logger.warning("Eden AI generation failed (%s); trying another provider.", exc)
            raw = ""

    # Provider 2: Puter.js (keyless, user-pays). Not subject to Google's
    # per-model free-tier quotas.
    if not raw and puter_available():
        try:
            raw = _generate_puter(prompt)
            logger.info("Content generated via Puter.js.")
        except EduGraphError as exc:
            logger.warning("Puter.js generation failed (%s); trying Gemini.", exc)
            raw = ""

    # Provider 3: Gemini (with its per-model fallback chain).
    if not raw and gemini_available():
        api_key = require_secret(GEMINI_KEY_CANDIDATES, "Gemini API key")
        configured = model or get_env("GEMINI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL
        raw, _used_model = _gemini_chain(prompt, api_key, configured)

    if not raw:
        raise EduGraphError(
            "Content generation failed: Eden AI, Puter.js and Gemini all returned no usable response."
        )

    # Validate the *parsed* object rather than the raw string: Pydantic parses a
    # string before its before-validators run, so a malformed key would fail with
    # an opaque "Invalid JSON" error before our repair logic could help.
    try:
        content = InfographicContent.model_validate(_extract_json(raw))
    except Exception as first_error:  # noqa: BLE001 - any validation failure is recoverable
        logger.warning("First response failed validation: %s", first_error)
        try:
            repaired = _repair_any(prompt, raw, str(first_error))
            content = InfographicContent.model_validate(_extract_json(repaired))
        except Exception as second_error:  # noqa: BLE001
            raise EduGraphError(
                "The model returned content that did not match the required schema. "
                f"Validation error: {second_error}"
            ) from second_error

    logger.info(
        "Generated content '%s' (%d sections, %d key facts).",
        content.title,
        len(content.sections),
        len(content.key_facts),
    )
    return content
