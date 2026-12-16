"""Post-processing editor logic.

The Streamlit UI is intentionally thin: every edit a user can make is applied
here, through plain, testable functions that operate on the validated
:class:`~ai_content.InfographicContent` model and the
:class:`~infographic.ThemeSettings` dataclass.

Capabilities
------------
* edit the title, subtitle, introduction, conclusion, section headings/bodies
  and key facts, then re-validate the result with Pydantic,
* change background / surface / accent colours, font size and corner radius,
* switch the infographic style preset,
* regenerate illustrations (all of them or just the ones that failed),
* rebuild the final PNG from the current state.
"""

# EduGraph AI | editor.py - applies every post-generation user edit; keeps the Streamlit UI thin.
# Flow: apply_content/theme_edits() re-validate state -> regenerate_illustrations() -> build_infographic() rebuild.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from ai_content import InfographicContent
from image_generator import (
    ImageGenerationError,
    build_hero_prompt,
    build_illustration_prompt,
    generate_illustration,
)
from infographic import STYLE_PRESETS, ThemeSettings, render_infographic
from utils import EduGraphError, get_env, get_logger, parse_hex
from web_images import WebImageError, build_diagram_query, search_illustration, web_search_available

logger = get_logger(__name__)

#: Illustration sizes requested from the image provider.
HERO_SIZE = (1024, 576)
SECTION_SIZE = (640, 640)

#: Values of ``source`` that force one illustration strategy.
_WEB_SOURCES = {"web", "google", "google-images", "google-cse", "search", "duckduckgo", "diagram", "diagrams"}
_FLUX_SOURCES = {"flux", "ai", "generative", "generated", "pollinations"}


def resolve_source(source: Optional[str]) -> str:
    """Map a user/provider setting to ``"web"`` or ``"flux"``.

    ``"auto"`` (the default) prefers web image search when a backend is
    available - real diagrams for technical topics - and otherwise falls back to
    the generative FLUX pipeline.
    """
    value = (source or get_env("IMAGE_SOURCE", "auto") or "auto").strip().lower()
    if value in _FLUX_SOURCES:
        return "flux"
    if value in _WEB_SOURCES:
        return "web"
    return "web" if web_search_available() else "flux"


ProgressCallback = Optional[Callable[[int, int, str], None]]


# ---------------------------------------------------------------------------
# State container
# ---------------------------------------------------------------------------


@dataclass
class IllustrationSet:
    """Every illustration belonging to one infographic (``None`` = unavailable).

    ``*_credit`` fields carry the originating page URL of a web-searched image so
    the UI can attribute third-party content; they are empty for generated art.
    """

    hero: Optional[Image.Image] = None
    hero_provider: Optional[str] = None
    sections: List[Optional[Image.Image]] = field(default_factory=list)
    section_providers: List[Optional[str]] = field(default_factory=list)
    hero_credit: str = ""
    section_credits: List[str] = field(default_factory=list)

    def provider_summary(self) -> str:
        """Short human-readable description of which providers were used."""
        used = [self.hero_provider] + [p for p in self.section_providers if p]
        unique = sorted({p for p in used if p})
        return ", ".join(unique) if unique else "none"

    def missing_count(self) -> int:
        return sum(1 for image in self.sections if image is None) + (0 if self.hero else 1)

    def credits(self) -> List[str]:
        """Non-empty source-page URLs for attribution (web images only)."""
        return [url for url in ([self.hero_credit] + self.section_credits) if url]

    def resize_to(self, section_count: int) -> "IllustrationSet":
        """Trim or pad the section list so it matches the current content."""
        sections = list(self.sections[:section_count])
        providers = list(self.section_providers[:section_count])
        credits = list(self.section_credits[:section_count])
        while len(sections) < section_count:
            sections.append(None)
            providers.append(None)
            credits.append("")
        return IllustrationSet(
            hero=self.hero,
            hero_provider=self.hero_provider,
            sections=sections,
            section_providers=providers,
            hero_credit=self.hero_credit,
            section_credits=credits,
        )


# ---------------------------------------------------------------------------
# Content editing
# ---------------------------------------------------------------------------


def apply_content_edits(content: InfographicContent, edits: Dict[str, object]) -> InfographicContent:
    """Apply user text edits and re-validate the result.

    Parameters
    ----------
    content:
        The last valid content object.
    edits:
        Mapping that may contain any of ``title``, ``subtitle``,
        ``introduction``, ``conclusion``, ``sections`` (list of dicts with
        ``heading``/``body``/``icon``) and ``key_facts`` (list or newline
        separated string).

    Raises
    ------
    EduGraphError
        If the edited content no longer satisfies the schema (for example the
        user deleted too many sections).
    """
    payload = content.model_dump()

    for key in ("title", "subtitle", "introduction", "conclusion"):
        value = edits.get(key)
        if isinstance(value, str) and value.strip():
            payload[key] = value.strip()

    edited_sections = edits.get("sections")
    if isinstance(edited_sections, Sequence) and edited_sections:
        merged: List[dict] = []
        for index, original in enumerate(payload.get("sections", [])):
            replacement = edited_sections[index] if index < len(edited_sections) else {}
            replacement = replacement if isinstance(replacement, dict) else {}
            heading = str(replacement.get("heading", original.get("heading", "")) or "").strip()
            body = str(replacement.get("body", original.get("body", "")) or "").strip()
            icon = str(replacement.get("icon", original.get("icon", "")) or "").strip()
            if not heading and not body:
                continue  # treat a fully cleared section as removed
            merged.append({"heading": heading or original.get("heading", "Section"), "body": body, "icon": icon})
        if merged:
            payload["sections"] = merged

    facts = edits.get("key_facts")
    if isinstance(facts, str):
        facts = [line.strip(" -•\t") for line in facts.splitlines() if line.strip()]
    if isinstance(facts, Sequence) and facts:
        cleaned = [str(item).strip() for item in facts if str(item).strip()]
        if cleaned:
            payload["key_facts"] = cleaned

    try:
        return InfographicContent.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - any schema violation is a user-facing error
        raise EduGraphError(f"Edited content is not valid: {exc}") from exc


def apply_theme_edits(theme: ThemeSettings, edits: Dict[str, object]) -> ThemeSettings:
    """Apply colour / typography edits, ignoring empty or malformed values."""
    changes: Dict[str, object] = {}
    colour_fields = ("background", "surface", "accent", "secondary", "heading_color", "body_color", "muted_color")
    for key in colour_fields:
        value = edits.get(key)
        if isinstance(value, str) and value.strip():
            try:
                parse_hex(value)
                changes[key] = value.strip()
            except ValueError:
                logger.warning("Ignoring invalid colour for %s: %r", key, value)
    if "style" in edits and edits["style"] in STYLE_PRESETS:
        changes["style"] = edits["style"]
    for key in ("font_scale", "corner_radius"):
        if isinstance(edits.get(key), (int, float)):
            changes[key] = edits[key]
    if isinstance(edits.get("show_illustrations"), bool):
        changes["show_illustrations"] = edits["show_illustrations"]
    if isinstance(edits.get("footer_text"), str) and edits["footer_text"].strip():
        changes["footer_text"] = str(edits["footer_text"]).strip()
    return theme.overrides(**changes)


# ---------------------------------------------------------------------------
# Illustration (re)generation
# ---------------------------------------------------------------------------


def _fetch_illustration(
    mode: str,
    query: str,
    prompt: str,
    size: Tuple[int, int],
    provider: Optional[str],
) -> Tuple[Optional[Image.Image], Optional[str], str]:
    """Obtain one illustration.

    Returns ``(image, provider_label, credit_url)``; ``(None, None, "")`` when the
    illustration could not be produced. In ``"web"`` mode a failed search falls
    back to the generative pipeline so a partially-configured setup still works.
    """
    if mode == "web":
        try:
            found = search_illustration(query)
            return found.image, found.provider, found.page_url
        except WebImageError as exc:
            logger.warning("Web image search failed for %r (%s); using generative fallback.", query, exc)
    try:
        generated = generate_illustration(prompt, size[0], size[1], provider=provider)
        return generated.image, generated.provider, ""
    except ImageGenerationError as exc:
        logger.warning("Illustration failed for %r: %s", query, exc)
        return None, None, ""


def regenerate_illustrations(
    content: InfographicContent,
    style: str,
    include_hero: bool = True,
    section_count: Optional[int] = None,
    provider: Optional[str] = None,
    source: Optional[str] = None,
    progress_callback: ProgressCallback = None,
) -> IllustrationSet:
    """Produce a fresh set of illustrations for ``content``.

    ``source`` selects the strategy: ``"web"`` searches the internet for a real
    diagram (Google Custom Search, with a keyless fallback), ``"flux"`` uses the
    generative FLUX pipeline, and ``"auto"`` (default) prefers web search when a
    backend is available.

    Individual failures are tolerated and recorded as ``None`` so the caller can
    still render the infographic and offer a targeted retry.
    """
    total_sections = len(content.sections)
    count = total_sections if section_count is None else max(0, min(total_sections, section_count))
    prompts = content.section_prompts()
    mode = resolve_source(source)
    total_steps = count + (1 if include_hero else 0)
    done = 0
    result = IllustrationSet(sections=[None] * total_sections, section_providers=[None] * total_sections)
    result.section_credits = [""] * total_sections

    def notify(label: str) -> None:
        if progress_callback:
            progress_callback(done, total_steps, label)

    verb = "Searching images for" if mode == "web" else "Generating"
    logger.info("Illustration source mode: %s", mode)

    if include_hero:
        notify(f"{verb} hero illustration")
        image, used, credit = _fetch_illustration(
            mode,
            query=build_diagram_query(content.title),
            prompt=build_hero_prompt(content.title, content.title, style),
            size=HERO_SIZE,
            provider=provider,
        )
        result.hero, result.hero_provider, result.hero_credit = image, used, credit
        done += 1

    for index in range(count):
        section = content.sections[index]
        notify(f"{verb} illustration for '{section.heading}'")
        image, used, credit = _fetch_illustration(
            mode,
            query=build_diagram_query(content.title, section.heading),
            prompt=build_illustration_prompt(
                topic=content.title,
                section_heading=section.heading,
                section_body=section.body,
                style=style,
                base_prompt=prompts[index] if index < len(prompts) else "",
            ),
            size=SECTION_SIZE,
            provider=provider,
        )
        result.sections[index] = image
        result.section_providers[index] = used
        result.section_credits[index] = credit
        done += 1

    notify("Illustrations ready")
    return result


# ---------------------------------------------------------------------------
# Building the final artefact
# ---------------------------------------------------------------------------


def build_infographic(
    content: InfographicContent,
    theme: ThemeSettings,
    layout: str,
    illustrations: Optional[IllustrationSet] = None,
    dpi: int = 300,
) -> Image.Image:
    """Render (or rebuild) the infographic from the current editor state."""
    illustrations = illustrations or IllustrationSet()
    return render_infographic(
        content,
        theme=theme,
        layout=layout,
        hero_image=illustrations.hero,
        section_images=illustrations.sections,
        dpi=dpi,
    )
