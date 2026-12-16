"""Web image search for accurate technical diagrams.

Why this exists
---------------
Text-to-image diffusion models (FLUX) *illustrate* but do not *depict*: asked for
"an unrolled recurrent neural network" they return a plausible-looking abstract
image, not a correct, labelled architecture diagram. For structural topics it is
therefore better to fetch an existing diagram than to synthesise one.

This module searches the web for an image and returns it as a Pillow image:

* **Google Programmable Search** (Custom Search JSON API) - the primary backend,
  used when ``GOOGLE_CSE_ID`` and ``GOOGLE_CSE_API_KEY`` are configured.
* **DuckDuckGo** - a keyless fallback (via the ``ddgs`` package) so the feature
  works out of the box.

Licensing
---------
Web results are **third-party images**. Set ``GOOGLE_CSE_RIGHTS`` to restrict
Google results to reusable licences (e.g. ``cc_publicdomain|cc_attribute``), and
always credit/verify the source before publishing. Each :class:`WebImage` carries
the originating page URL for attribution.
"""

# EduGraph AI | web_images.py - finds real, labelled diagrams on the web (accurate for technical topics).
# Flow: build query -> search (Google CSE / DuckDuckGo) -> relevance + photo filter -> download as PIL image.

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import requests
from PIL import Image

from utils import EduGraphError, get_env, get_logger, get_secret

logger = get_logger(__name__)

#: Google Custom Search JSON API endpoint.
CSE_ENDPOINT = "https://www.googleapis.com/customsearch/v1"

#: Sent with every download so hosts can identify the client.
USER_AGENT = "EduGraphAI/1.0 (educational infographic generator)"

#: Images smaller than this (on the shorter side) are rejected as thumbnails.
MIN_SIDE = 300

#: Refuse to download anything larger than this (bytes) to stay polite.
MAX_BYTES = 12 * 1024 * 1024

#: Extensions we never try to decode (vector/vector-like formats).
_SKIP_SUFFIXES = (".svg", ".gif", ".ico", ".tif", ".tiff", ".pdf")

#: Filler words in a title that carry no topical signal for a search query.
_LEADING_FILLER = (
    "the basics of", "basics of", "introduction to", "intro to", "guide to", "a guide to",
    "understanding", "demystifying", "demystify", "explained", "exploring", "overview of",
)

#: Words that carry no topical signal when judging whether a result is on-topic.
_STOPWORDS = frozenset(
    """
    a an the of to in on for and or with from into by as at is are was were be been being this that these those
    its it their our your his her they we you them us how what why when where which who whom whose
    diagram diagrams illustration illustrations image images picture pictures photo photos
    chart charts graphic graphics figure figures drawing drawings concept concepts
    overview introduction guide basic basics explained explanation simple easy
    using use used summary article blog page site web online free best top new
    """.split()
)

#: Stock-photo hosts whose results are almost never technical diagrams.
_PHOTO_HOSTS = ("shutterstock", "istockphoto", "gettyimages", "stock.adobe", "dreamstime", "alamy", "123rf", "depositphotos")

#: Wording that signals a genuine diagram/architecture figure.
_DIAGRAM_CUES = (
    "diagram", "schematic", "architecture", "flowchart", "flow-chart", "block", "layers",
    "structure", "figure", "network", "neural", "algorithm", "model", "topology", "svg",
)


class WebImageError(EduGraphError):
    """Raised when no usable web image could be found or downloaded."""


@dataclass
class WebImage:
    """A downloaded web image plus everything needed to attribute it."""

    image: Image.Image
    provider: str
    query: str
    image_url: str
    page_url: str = ""
    title: str = ""


# ---------------------------------------------------------------------------
# Availability / query building
# ---------------------------------------------------------------------------


def cse_configured() -> bool:
    """True when Google Custom Search credentials are present."""
    key = get_secret(("GOOGLE_CSE_API_KEY", "GOOGLE_SEARCH_API_KEY", "GOOGLE_CSE_KEY"))
    return bool(key and (get_env("GOOGLE_CSE_ID") or "").strip())


def ddg_available() -> bool:
    """True when the keyless DuckDuckGo backend can be imported."""
    try:
        import ddgs  # noqa: F401
    except Exception:  # noqa: BLE001 - optional dependency
        return False
    return True


def web_search_available() -> bool:
    """True when at least one web-image backend is usable."""
    return cse_configured() or ddg_available()


def available_backends() -> List[str]:
    """Ordered list of usable backend names (honours ``WEB_IMAGE_BACKENDS``)."""
    configured = (get_env("WEB_IMAGE_BACKENDS", "google,duckduckgo") or "google,duckduckgo")
    order = [name.strip().lower() for name in configured.split(",") if name.strip()]
    usable = {"google": cse_configured(), "duckduckgo": ddg_available()}
    return [name for name in order if usable.get(name)]


def build_diagram_query(topic: str, heading: str = "", suffix: str = "diagram") -> str:
    """Turn a topic (and optional section heading) into a diagram search query.

    The part of the title before a colon is used as the subject, e.g.
    ``"Recurrent Neural Networks: Processing Sequential Data"`` + heading
    ``"Unrolling Across Time Steps"`` -> ``"Recurrent Neural Networks Unrolling
    Across Time Steps diagram"``. Leading filler ("Understanding …") is dropped
    so the query keeps only informative words.
    """
    core = (topic.split(":", 1)[0] or topic).strip()
    lowered = core.lower()
    for filler in _LEADING_FILLER:
        if lowered.startswith(filler + " "):
            core = core[len(filler):].strip()
            lowered = core.lower()
            break
    heading = (heading or "").strip()
    if heading:
        return f"{core} {heading} {suffix}".strip()
    return f"{core} {suffix}".strip()


def _terms(text: str) -> List[str]:
    """Informative lowercase words in ``text`` (stopwords and short words dropped)."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [token for token in tokens if len(token) >= 3 and token not in _STOPWORDS]


def _haystack(candidate: Dict[str, object]) -> str:
    return " ".join(str(candidate.get(key) or "") for key in ("title", "page_url", "image_url")).lower()


def _relevance_score(query: str, candidate: Dict[str, object]) -> int:
    """How strongly a result's metadata matches the query's informative words.

    Longer matched words (e.g. ``backpropagation``) count for more than short
    generic ones, so a result that merely shares a common word still ranks low.
    """
    terms = {term for term in _terms(query)}
    if not terms:
        return 0
    text = _haystack(candidate)
    if not text:
        return 0
    return sum(2 if len(term) >= 7 else 1 for term in terms if term in text)


def _diagram_cue_score(candidate: Dict[str, object]) -> int:
    """Count diagram-ish words in a result's metadata (used to break ties)."""
    text = _haystack(candidate)
    return sum(1 for cue in _DIAGRAM_CUES if cue in text)


def _is_stock_photo_host(candidate: Dict[str, object]) -> bool:
    text = _haystack(candidate)
    return any(host in text for host in _PHOTO_HOSTS)


def _truthy(value: str) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _looks_like_photo(image: Image.Image) -> bool:
    """Cheap heuristic that flags natural photos (as opposed to diagrams).

    Diagrams and screenshots are mostly flat: large uniform fills, a page-like
    white background, few abrupt pixel-to-pixel changes. Photographs are the
    opposite, so we sample the *original* pixels (no resampling, which would
    smear the signal) and reject images with almost no flat area.
    """
    try:
        rgb = image.convert("RGB")
        width, height = rgb.size
        if width < 16 or height < 16:
            return False
        step_x = max(1, width // 160)
        step_y = max(1, height // 160)
        pixels = rgb.load()
        flat = total = white = 0
        for y in range(0, height - step_y, step_y):
            for x in range(0, width - step_x, step_x):
                r, g, b = pixels[x, y]
                total += 1
                if r > 235 and g > 235 and b > 235:
                    white += 1
                r2, g2, b2 = pixels[x + step_x, y]
                if abs(r - r2) <= 8 and abs(g - g2) <= 8 and abs(b - b2) <= 8:
                    flat += 1
        if total == 0:
            return False
        flatness = flat / total
        white_frac = white / total
        return flatness < 0.55 and white_frac < 0.12
    except Exception as exc:  # noqa: BLE001 - heuristic must never break search
        logger.debug("Photo heuristic failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Backends - each returns a list of normalised candidate dicts
# ---------------------------------------------------------------------------


def _cse_candidates(query: str, limit: int) -> List[Dict[str, object]]:
    key = get_secret(("GOOGLE_CSE_API_KEY", "GOOGLE_SEARCH_API_KEY", "GOOGLE_CSE_KEY"))
    cx = (get_env("GOOGLE_CSE_ID") or "").strip()
    if not key or not cx:
        raise WebImageError(
            "Google image search is not configured. Set GOOGLE_CSE_ID and "
            "GOOGLE_CSE_API_KEY in your .env file."
        )

    params: Dict[str, object] = {
        "key": key,
        "cx": cx,
        "q": query,
        "searchType": "image",
        "num": max(1, min(limit, 10)),
        "safe": get_env("GOOGLE_CSE_SAFE", "off") or "off",
    }
    # Optional refinements (empty by default so results are not over-filtered).
    for env_name, param in (
        ("GOOGLE_CSE_RIGHTS", "rights"),
        ("GOOGLE_CSE_IMGTYPE", "imgType"),
        ("GOOGLE_CSE_IMGSIZE", "imgSize"),
        ("GOOGLE_CSE_FILETYPE", "fileType"),
    ):
        value = (get_env(env_name, "") or "").strip()
        if value:
            params[param] = value

    timeout = float(get_env("WEB_IMAGE_TIMEOUT", "20") or 20)
    try:
        response = requests.get(CSE_ENDPOINT, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
    except requests.RequestException as exc:
        raise WebImageError(f"Google image search request failed: {exc}") from exc

    if response.status_code != 200:
        detail = ""
        try:
            detail = (response.json().get("error") or {}).get("message", "")
        except ValueError:
            detail = response.text[:200]
        raise WebImageError(f"Google image search returned HTTP {response.status_code}: {detail}")

    candidates: List[Dict[str, object]] = []
    for item in response.json().get("items", []) or []:
        meta = item.get("image") or {}
        candidates.append(
            {
                "image_url": item.get("link") or "",
                "page_url": meta.get("contextLink") or item.get("displayLink") or "",
                "title": item.get("title") or "",
                "width": int(meta.get("width") or 0),
                "height": int(meta.get("height") or 0),
                "provider": "google-images",
            }
        )
    return candidates


def _ddg_candidates(query: str, limit: int) -> List[Dict[str, object]]:
    try:
        from ddgs import DDGS
    except Exception as exc:  # noqa: BLE001 - optional dependency
        raise WebImageError(f"DuckDuckGo image search unavailable: {exc}") from exc

    timeout = float(get_env("WEB_IMAGE_TIMEOUT", "20") or 20)
    try:
        results = DDGS(timeout=timeout).images(
            query,
            max_results=max(1, min(limit, 30)),
            safesearch=get_env("WEB_IMAGE_SAFESEARCH", "off") or "off",
        )
    except Exception as exc:  # noqa: BLE001 - network / upstream errors
        raise WebImageError(f"DuckDuckGo image search failed: {exc}") from exc

    candidates: List[Dict[str, object]] = []
    for item in results or []:
        candidates.append(
            {
                "image_url": item.get("image") or "",
                "page_url": item.get("url") or "",
                "title": item.get("title") or "",
                "width": int(item.get("width") or 0),
                "height": int(item.get("height") or 0),
                "provider": "duckduckgo-images",
            }
        )
    return candidates


_BACKENDS: Dict[str, Callable[[str, int], List[Dict[str, object]]]] = {
    "google": _cse_candidates,
    "duckduckgo": _ddg_candidates,
}


# ---------------------------------------------------------------------------
# Download + search orchestration
# ---------------------------------------------------------------------------


def _download_image(url: str, timeout: float) -> Optional[Image.Image]:
    """Download and decode a single image, returning ``None`` on any problem."""
    if not url or url.lower().split("?")[0].endswith(_SKIP_SUFFIXES):
        return None
    try:
        response = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT}, stream=True)
        if response.status_code != 200:
            return None
        content = response.content
        if not content or len(content) > MAX_BYTES:
            return None
        image = Image.open(io.BytesIO(content))
        image.load()
        if image.width < MIN_SIDE or image.height < MIN_SIDE:
            return None
        return image.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - untrusted remote content
        logger.debug("Skipping image %s (%s)", url[:80], exc)
        return None


def search_illustration(
    query: str,
    limit: int = 10,
    min_side: int = MIN_SIDE,
    backends: Optional[Sequence[str]] = None,
) -> WebImage:
    """Search the web for ``query`` and return the most relevant usable image.

    Candidates are ranked by how well their metadata (title / page / image URL)
    matches the query's informative words, then the best one that downloads,
    decodes and is *not* a natural photo is returned. Results whose relevance is
    below ``WEB_IMAGE_MIN_RELEVANCE`` (default 1) are rejected outright, so an
    unrelated image is never used - the caller can fall back to generative art.

    Raises
    ------
    WebImageError
        If no backend is available, or no relevant, downloadable image was found.
    """
    names = list(backends) if backends else available_backends()
    if not names:
        raise WebImageError(
            "No web-image backend is available. Configure GOOGLE_CSE_ID + "
            "GOOGLE_CSE_API_KEY, or install the 'ddgs' package for the keyless fallback."
        )

    timeout = float(get_env("WEB_IMAGE_TIMEOUT", "20") or 20)
    min_relevance = int(float(get_env("WEB_IMAGE_MIN_RELEVANCE", "1") or 1))
    allow_photos = _truthy(get_env("WEB_IMAGE_ALLOW_PHOTOS", "0"))
    # Only gate on relevance when the query actually has informative words.
    gate = bool(_terms(query))
    problems: List[str] = []

    for name in names:
        fetch = _BACKENDS.get(name)
        if fetch is None:
            continue
        try:
            candidates = fetch(query, limit)
        except WebImageError as exc:
            problems.append(f"{name}: {exc}")
            continue

        ranked = sorted(
            candidates,
            key=lambda candidate: (_relevance_score(query, candidate), _diagram_cue_score(candidate)),
            reverse=True,
        )
        for candidate in ranked:
            score = _relevance_score(query, candidate)
            if gate and score < min_relevance:
                continue
            if _is_stock_photo_host(candidate):
                logger.info("Skipping stock-photo result for %r", query)
                continue
            width, height = int(candidate.get("width") or 0), int(candidate.get("height") or 0)
            if width and height and min(width, height) < min_side:
                continue
            image = _download_image(str(candidate.get("image_url") or ""), timeout)
            if image is None:
                continue
            if not allow_photos and _looks_like_photo(image):
                logger.info("Rejected photo-like result for %r (score %d)", query, score)
                continue
            logger.info("Fetched web illustration via %s for %r (relevance %d)", name, query, score)
            return WebImage(
                image=image,
                provider=str(candidate.get("provider") or name),
                query=query,
                image_url=str(candidate.get("image_url") or ""),
                page_url=str(candidate.get("page_url") or ""),
                title=str(candidate.get("title") or ""),
            )
        problems.append(f"{name}: no relevant downloadable candidates")

    raise WebImageError("No relevant web image found for " f"{query!r} ({'; '.join(problems) or 'no candidates'}).")


def describe_backends() -> str:
    """Human-readable status of the web-image backends (for the UI)."""
    names = available_backends()
    if not names:
        return "unavailable (set GOOGLE_CSE_ID + GOOGLE_CSE_API_KEY, or install 'ddgs')"
    return ", ".join(names)
