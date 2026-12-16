"""Shared utilities for EduGraph AI.

This module is deliberately dependency-light (Pillow + python-dotenv) and
contains everything that is *not* specific to one AI provider or to the
infographic layout:

* environment / secret loading (never hard-code keys anywhere else),
* logging setup,
* colour mathematics used by the theming engine,
* TrueType font discovery + caching,
* text measurement and word-wrapping helpers built on Pillow.
"""

# EduGraph AI | utils.py - shared, dependency-light helpers used by every other module (no AI logic here).
# Provides: .env/secret loading, logging, colour maths, font discovery, text wrapping/fitting.

from __future__ import annotations

import logging
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from dotenv import load_dotenv
from PIL import ImageFont

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
FONTS_DIR: Path = ASSETS_DIR / "fonts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load `.env` once at import time. Existing process environment variables win,
# which lets CI / hosting platforms inject secrets without a `.env` file.
load_dotenv(PROJECT_ROOT / ".env", override=False)

# ---------------------------------------------------------------------------
# Domain constants shared by the AI and UI layers
# ---------------------------------------------------------------------------

#: Audience levels offered in the UI and passed to Gemini.
EDUCATIONAL_LEVELS: List[str] = [
    "Primary School",
    "Middle School",
    "High School",
    "Undergraduate",
    "Graduate",
    "Professional / Workplace",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class EduGraphError(Exception):
    """Base class for all recoverable EduGraph AI errors."""


class MissingCredentialError(EduGraphError):
    """Raised when a required API key/credential is not configured."""


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def _streamlit_secret(name: str) -> str | None:
    """Read a value from Streamlit's secret store, or ``None`` if unavailable.

    Streamlit Community Cloud hosts the app without a local ``.env`` file;
    secrets are configured in the app dashboard and exposed through
    ``st.secrets``. This helper reads them defensively (missing secrets file or
    a non-Streamlit runtime simply yields ``None``).
    """
    try:
        import streamlit as st

        secrets = st.secrets
        if name not in secrets:
            return None
        value = secrets[name]
    except Exception:
        return None
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def get_env(name: str, default: str | None = None) -> str | None:
    """Return a config value, treating empty strings as unset.

    Resolution order: the process environment (populated locally from ``.env``)
    first, then Streamlit's secret store (used on Streamlit Cloud, which has no
    ``.env`` file).
    """
    value = os.environ.get(name)
    if value is None or not value.strip():
        value = _streamlit_secret(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def get_secret(candidates: Sequence[str], default: str | None = None) -> str | None:
    """Return the first configured environment variable from ``candidates``.

    ``candidates`` lets us accept several historical names for the same secret
    (for example ``HF_TOKEN`` and ``HUGGINGFACE_API_KEY``).
    """
    for name in candidates:
        value = get_env(name)
        if value:
            return value
    return default


def require_secret(candidates: Sequence[str], friendly_name: str) -> str:
    """Like :func:`get_secret` but raises a helpful error when missing."""
    value = get_secret(candidates)
    if not value:
        names = " or ".join(candidates)
        raise MissingCredentialError(
            f"{friendly_name} is not configured. Set {names} in your environment, "
            f"in the .env file (see .env.example), or in Streamlit Secrets."
        )
    return value


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def get_logger(name: str = "edugraph") -> logging.Logger:
    """Return a module logger configured with a single stream handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(get_env("EDUGRAPH_LOG_LEVEL", "INFO") or "INFO")
        logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Colour utilities
# ---------------------------------------------------------------------------

RGB = Tuple[int, int, int]


def parse_hex(color: str) -> RGB:
    """Convert ``#RRGGBB`` / ``RRGGBB`` / ``#RGB`` into an ``(r, g, b)`` tuple."""
    if not color:
        return (0, 0, 0)
    value = color.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", value):
        raise ValueError(f"Invalid hex colour: {color!r}")
    return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def to_hex(color: RGB) -> str:
    """Inverse of :func:`parse_hex`."""
    return "#{:02X}{:02X}{:02X}".format(*clamp_rgb(color))


def clamp_rgb(color: Sequence[float]) -> RGB:
    """Clamp a float/int triple into valid 0-255 integers."""
    return tuple(int(max(0, min(255, round(c)))) for c in color[:3])  # type: ignore[return-value]


def mix(color_a: str | RGB, color_b: str | RGB, ratio: float = 0.5) -> RGB:
    """Linear blend between two colours (``ratio`` = weight of ``color_b``)."""
    a = parse_hex(color_a) if isinstance(color_a, str) else color_a
    b = parse_hex(color_b) if isinstance(color_b, str) else color_b
    ratio = max(0.0, min(1.0, ratio))
    return clamp_rgb([a[i] + (b[i] - a[i]) * ratio for i in range(3)])


def lighten(color: str | RGB, amount: float = 0.2) -> RGB:
    return mix(color, (255, 255, 255), amount)


def darken(color: str | RGB, amount: float = 0.2) -> RGB:
    return mix(color, (0, 0, 0), amount)


def relative_luminance(color: str | RGB) -> float:
    """WCAG relative luminance in the range 0-1."""
    rgb = parse_hex(color) if isinstance(color, str) else color

    def channel(value: int) -> float:
        srgb = value / 255.0
        return srgb / 12.92 if srgb <= 0.03928 else ((srgb + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def readable_text_color(background: str | RGB) -> RGB:
    """Pick a near-black or near-white text colour with good contrast."""
    return (17, 24, 39) if relative_luminance(background) > 0.5 else (248, 250, 252)


def contrast_ratio(color_a: str | RGB, color_b: str | RGB) -> float:
    """WCAG contrast ratio (1-21) between two colours."""
    l1, l2 = relative_luminance(color_a), relative_luminance(color_b)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


# ---------------------------------------------------------------------------
# Font discovery
# ---------------------------------------------------------------------------

_DEJAVU_DIR = None
try:  # matplotlib ships DejaVu fonts, which is a reliable cross-platform source
    import matplotlib  # type: ignore

    _DEJAVU_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
except Exception:  # pragma: no cover - matplotlib is optional
    _DEJAVU_DIR = None

_WINDOWS_FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
_MAC_FONTS = Path("/System/Library/Fonts")
_LINUX_FONT_DIRS = (Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts"))


def _font_candidates(bold: bool) -> List[Path]:
    """Ordered list of candidate font files for the requested weight."""
    candidates: List[Path] = []

    # 1. Project-bundled fonts (highest priority, fully licence-clear).
    candidates.append(FONTS_DIR / ("Inter-Bold.ttf" if bold else "Inter-Regular.ttf"))

    # 2. matplotlib's DejaVu family (BSD licence, almost always present).
    if _DEJAVU_DIR is not None:
        candidates.append(_DEJAVU_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))

    # 3. Platform fonts.
    win = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "tahomabd.ttf"] if bold else [
        "segoeui.ttf",
        "arial.ttf",
        "calibri.ttf",
        "tahoma.ttf",
    ]
    candidates.extend(_WINDOWS_FONTS / name for name in win)

    mac = ["Supplemental/Arial Bold.ttf", "Helvetica.ttc"] if bold else ["Supplemental/Arial.ttf", "Helvetica.ttc"]
    candidates.extend(_MAC_FONTS / name for name in mac)

    for directory in _LINUX_FONT_DIRS:
        suffix = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        candidates.append(directory / suffix)
        if bold:
            candidates.append(directory / "dejavu/DejaVuSans-Bold.ttf")

    return candidates


@lru_cache(maxsize=64)
def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Load a TrueType font of ``size`` pixels, falling back gracefully.

    Never raises: if no TrueType font can be found, Pillow's bitmap default is
    returned so the app still renders (just with a lower-quality typeface).
    """
    size = max(8, int(size))
    for path in _font_candidates(bold):
        try:
            if path and path.exists():
                return ImageFont.truetype(str(path), size=size)
        except Exception:  # noqa: BLE001 - a corrupt font should not crash the app
            continue
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except Exception:  # pragma: no cover
        return ImageFont.load_default()


def _emoji_candidates() -> List[Path]:
    """Ordered list of candidate colour-emoji font files."""
    candidates: List[Path] = [FONTS_DIR / "NotoColorEmoji.ttf"]
    candidates.extend(_WINDOWS_FONTS / name for name in ("seguiemj.ttf", "SegoeUIEmoji.ttf"))
    candidates.extend(_MAC_FONTS / name for name in ("Apple Color Emoji.ttc", "AppleColorEmoji.ttf"))
    for directory in (Path("/usr/share/fonts/truetype/noto"), Path("/usr/share/fonts"), Path("/usr/share/fonts/google-noto")):
        candidates.append(directory / "NotoColorEmoji.ttf")
    return candidates


@lru_cache(maxsize=32)
def load_emoji_font(size: int):
    """Load a colour-emoji font of ``size`` pixels, or ``None`` when unavailable.

    Emoji glyphs need a dedicated font (the text faces have no glyphs for them),
    so the renderer probes for a colour emoji font separately and falls back to
    skipping the icon rather than drawing a "tofu" box.
    """
    size = max(8, int(size))
    for path in _emoji_candidates():
        try:
            if path and path.exists():
                return ImageFont.truetype(str(path), size=size)
        except Exception:  # noqa: BLE001 - a corrupt/unsupported emoji font is not fatal
            continue
    return None


# ---------------------------------------------------------------------------
# Text measurement / wrapping
# ---------------------------------------------------------------------------


def text_width(text: str, font: ImageFont.FreeTypeFont) -> float:
    """Width of ``text`` in pixels for the given font."""
    return font.getlength(text)


def text_height(font: ImageFont.FreeTypeFont) -> int:
    """Line height (ascent + descent) in pixels for the given font."""
    ascent, descent = font.getmetrics()
    return ascent + descent


def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    """Greedily wrap ``text`` into lines no wider than ``max_width`` pixels.

    Words longer than ``max_width`` are hard-split so nothing overflows the
    infographic canvas.
    """
    if not text:
        return []
    lines: List[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = ""
        for word in words:
            trial = word if not current else f"{current} {word}"
            if text_width(trial, font) <= max_width:
                current = trial
                continue
            if current:
                lines.append(current)
            # Hard-split overly long single words.
            while text_width(word, font) > max_width and len(word) > 1:
                cut = len(word)
                while cut > 1 and text_width(word[:cut] + "\u2026", font) > max_width:
                    cut -= 1
                lines.append(word[:cut] + "\u2026" if cut < len(word) else word)
                word = word[cut:]
            current = word
        if current:
            lines.append(current)
    return lines


def fit_font_size(
    text: str,
    max_width: int,
    max_height: int,
    start_size: int,
    min_size: int = 12,
    bold: bool = False,
) -> ImageFont.FreeTypeFont:
    """Shrink a font until the wrapped ``text`` fits into the given box."""
    size = start_size
    while size > min_size:
        font = load_font(size, bold=bold)
        lines = wrap_text(text, font, max_width)
        if lines and len(lines) * text_height(font) <= max_height:
            return font
        size -= 2
    return load_font(min_size, bold=bold)


def truncate(text: str, limit: int) -> str:
    """Shorten ``text`` to ``limit`` characters, adding an ellipsis."""
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


def slugify(text: str, max_length: int = 48) -> str:
    """Filesystem-safe slug used for exported file names."""
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (slug or "infographic")[:max_length].strip("-")


def dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    """Remove duplicates from ``items`` while keeping their first-seen order."""
    seen: set[str] = set()
    result: List[str] = []
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            result.append(item.strip())
    return result
