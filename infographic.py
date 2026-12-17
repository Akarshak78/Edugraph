"""Infographic composition with Pillow.

This module turns the *validated* AI content (see :mod:`ai_content`) plus a set
of illustrations (see :mod:`image_generator`) into a finished, high-resolution
infographic.

Design principles
-----------------
* **All educational text is drawn programmatically** with TrueType fonts. Image
  models are only ever used for decorative illustration - they are never asked
  to render words.
* **Two canvas layouts** are supported: a vertical A4-style poster and a
  landscape A4 sheet.
* Layout metrics are derived from the canvas width, so a single code path
  produces the same design at 150 dpi screen resolution and 300 dpi print
  resolution.
* The composition is re-run at progressively smaller type scales until all
  content fits the fixed canvas height, so long sections never overflow.
"""

# EduGraph AI | infographic.py - the Pillow layout engine that draws the final sheet.
# Flow: theme + validated content + illustrations -> render_infographic() (shrink-to-fit) -> high-resolution PNG.

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter

from ai_content import InfographicContent
from utils import (
    RGB,
    contrast_ratio,
    darken,
    get_logger,
    lighten,
    load_emoji_font,
    load_font,
    mix,
    parse_hex,
    readable_text_color,
    relative_luminance,
    text_height,
    text_width,
    wrap_text,
)

logger = get_logger(__name__)

#: Named canvas layouts -> (width, height) in pixels at 300 dpi.
LAYOUTS: Dict[str, Tuple[int, int]] = {
    "Portrait (A4)": (2480, 3508),
    "Landscape (A4)": (3508, 2480),
}


# ---------------------------------------------------------------------------
# Theming
# ---------------------------------------------------------------------------


@dataclass
class ThemeSettings:
    """Every visual knob the post-processing editor can change."""

    style: str = "Modern Academic"
    background: str = "#F5F7FB"
    surface: str = "#FFFFFF"
    accent: str = "#1F6FEB"
    secondary: str = "#6E56CF"
    heading_color: str = "#0B1B34"
    body_color: str = "#33415C"
    muted_color: str = "#64748B"
    font_scale: float = 1.0
    corner_radius: int = 36
    show_illustrations: bool = True
    footer_text: str = "Generated with EduGraph AI"

    @classmethod
    def from_style(cls, style_name: str) -> "ThemeSettings":
        """Build a theme from one of the built-in :data:`STYLE_PRESETS`."""
        preset = STYLE_PRESETS.get(style_name) or STYLE_PRESETS["Modern Academic"]
        return cls(style=style_name, **preset)

    def overrides(self, **changes: object) -> "ThemeSettings":
        """Return a copy with the given fields replaced (ignoring ``None``)."""
        clean = {key: value for key, value in changes.items() if value is not None}
        return replace(self, **clean)

    def as_dict(self) -> dict:
        return asdict(self)


#: Built-in style presets. ``heading_color`` / ``body_color`` are chosen for
#: WCAG-friendly contrast against ``background`` / ``surface``.
STYLE_PRESETS: Dict[str, dict] = {
    "Modern Academic": dict(
        background="#F5F7FB", surface="#FFFFFF", accent="#1F6FEB", secondary="#6E56CF",
        heading_color="#0B1B34", body_color="#33415C", muted_color="#64748B",
    ),
    "Vibrant Playful": dict(
        background="#FFF7ED", surface="#FFFFFF", accent="#F97316", secondary="#DB2777",
        heading_color="#7C2D12", body_color="#4A2C17", muted_color="#9A6B4A",
    ),
    "Dark Minimal": dict(
        background="#0B1220", surface="#141E33", accent="#38BDF8", secondary="#A78BFA",
        heading_color="#F8FAFC", body_color="#CBD5E1", muted_color="#94A3B8",
    ),
    "Corporate Blue": dict(
        background="#EEF4FD", surface="#FFFFFF", accent="#0B4F9E", secondary="#0EA5E9",
        heading_color="#0A2540", body_color="#334155", muted_color="#64748B",
    ),
    "Nature Green": dict(
        background="#F0FDF4", surface="#FFFFFF", accent="#16A34A", secondary="#65A30D",
        heading_color="#052E16", body_color="#365314", muted_color="#4D7C0F",
    ),
    "Warm Retro": dict(
        background="#FDF6EC", surface="#FFFBF3", accent="#C2410C", secondary="#B45309",
        heading_color="#432818", body_color="#5C4033", muted_color="#8B6F5C",
    ),
}

STYLE_NAMES: List[str] = list(STYLE_PRESETS.keys())


# ---------------------------------------------------------------------------
# Low-level drawing helpers
# ---------------------------------------------------------------------------


def _fit_cover(image: Image.Image, size: Tuple[int, int]) -> Image.Image:
    """Scale + centre-crop ``image`` so it exactly fills ``size`` (cover fit)."""
    target_w, target_h = size
    src_w, src_h = image.size
    if src_w == 0 or src_h == 0:
        return Image.new("RGB", size, (200, 200, 200))
    scale = max(target_w / src_w, target_h / src_h)
    new_size = (max(1, int(src_w * scale)), max(1, int(src_h * scale)))
    resized = image.resize(new_size, Image.LANCZOS)
    left = (new_size[0] - target_w) // 2
    top = (new_size[1] - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _contain_size(src_size: Tuple[int, int], max_w: int, max_h: int) -> Tuple[int, int]:
    """Largest size that shows the *whole* image inside ``max_w`` x ``max_h``.

    Unlike :func:`_fit_cover` this never crops, so diagrams keep their labels
    and edges; the caller centres the result inside the available box.
    """
    src_w, src_h = src_size
    if src_w <= 0 or src_h <= 0:
        return (max(1, max_w), max(1, max_h))
    scale = min(max_w / src_w, max_h / src_h)
    return (max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale))))


def _fit_width_size(src_size: Tuple[int, int], max_w: int, max_h: int) -> Tuple[int, int]:
    """Fill the full ``max_w`` width, capping the height at ``max_h`` (banners)."""
    src_w, src_h = src_size
    if src_w <= 0 or src_h <= 0:
        return (max(1, max_w), max(1, max_h))
    width = max_w
    height = int(round(max_w * src_h / src_w))
    if height > max_h:
        height = max_h
        width = int(round(max_h * src_w / src_h))
    return (max(1, width), max(1, height))


@lru_cache(maxsize=64)
def _rounded_mask(size: Tuple[int, int], radius: int) -> Image.Image:
    """Anti-aliased rounded-rectangle mask (upscaled then downsampled).

    Results are cached because the layout engine renders the same card geometry
    several times while shrinking type to fit.
    """
    supersample = 4 if max(size) <= 900 else 2
    big = (size[0] * supersample, size[1] * supersample)
    mask = Image.new("L", big, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, big[0] - 1, big[1] - 1), radius=min(radius, min(size) // 2) * supersample, fill=255
    )
    return mask.resize(size, Image.LANCZOS)


def paste_rounded(
    canvas: Image.Image,
    image: Image.Image,
    box: Tuple[int, int, int, int],
    radius: int,
    fit: str = "cover",
) -> Tuple[int, int]:
    """Paste ``image`` into ``box`` with rounded corners.

    ``fit`` selects how the source fills the box:

    * ``"cover"``   - fill the box and centre-crop (may crop the artwork);
    * ``"contain"`` - show the *whole* image, centred, keeping its aspect ratio;
    * ``"width"``   - fill the box width, capping the height (banner style).

    Returns the (width, height) actually drawn so callers can lay text out
    against the real image geometry rather than the raw box.
    """
    left, top, right, bottom = box
    max_w, max_h = max(1, right - left), max(1, bottom - top)
    source = image.convert("RGB")
    if fit == "cover":
        size = (max_w, max_h)
        fitted = _fit_cover(source, size)
    elif fit == "width":
        size = _fit_width_size(source.size, max_w, max_h)
        fitted = source.resize(size, Image.LANCZOS)
    else:  # "contain"
        size = _contain_size(source.size, max_w, max_h)
        fitted = source.resize(size, Image.LANCZOS)
    fitted.putalpha(_rounded_mask(size, radius))
    x = left + (max_w - size[0]) // 2
    y = top + (max_h - size[1]) // 2
    canvas.paste(fitted, (x, y), fitted)
    return size


def draw_shadow(
    canvas: Image.Image,
    box: Tuple[int, int, int, int],
    radius: int,
    spread: int = 18,
    alpha: int = 45,
    color: Tuple[int, int, int] = (8, 15, 30),
) -> None:
    """Draw a soft drop shadow behind a rounded rectangle.

    The blur is computed on a small local region rather than the whole canvas,
    which keeps composition fast even on 300 dpi A4 pages.
    """
    left, top, right, bottom = box
    pad = spread * 3
    rx0, ry0 = max(0, left - pad), max(0, top - pad)
    rx1, ry1 = min(canvas.width, right + pad), min(canvas.height, bottom + pad + spread)
    width, height = rx1 - rx0, ry1 - ry0
    if width <= 0 or height <= 0:
        return

    layer = Image.new("L", (width, height), 0)
    ImageDraw.Draw(layer).rounded_rectangle(
        (left - rx0 - spread, top - ry0 - spread + 6, right - rx0 + spread, bottom - ry0 + spread + 6),
        radius=radius + spread,
        fill=alpha,
    )
    layer = layer.filter(ImageFilter.GaussianBlur(spread))

    shadow = Image.new("RGBA", (width, height), color + (0,))
    shadow.putalpha(layer)
    canvas.alpha_composite(shadow, (rx0, ry0))


def draw_paragraph(
    draw: ImageDraw.ImageDraw,
    text: str,
    origin: Tuple[int, int],
    font,
    fill: RGB,
    max_width: int,
    line_spacing: float = 1.2,
) -> int:
    """Draw wrapped text and return the height it consumed (pixels)."""
    lines = wrap_text(text, font, max_width)
    line_h = int(text_height(font) * line_spacing)
    x, y = origin
    for index, line in enumerate(lines):
        draw.text((x, y + index * line_h), line, font=font, fill=fill)
    return line_h * max(1, len(lines))


def draw_label(
    draw: ImageDraw.ImageDraw,
    text: str,
    origin: Tuple[int, int],
    font,
    fill: RGB,
    background: RGB,
    padding: Tuple[int, int] = (22, 12),
) -> Tuple[int, int]:
    """Draw a pill-shaped label and return its (width, height)."""
    pad_x, pad_y = padding
    width = int(text_width(text, font)) + pad_x * 2
    height = int(text_height(font)) + pad_y * 2
    x, y = origin
    draw.rounded_rectangle((x, y, x + width, y + height), radius=height // 2, fill=background)
    draw.text((x + pad_x, y + pad_y - 2), text, font=font, fill=fill)
    return width, height


def _measure_lines(text: str, font, max_width: int, line_spacing: float = 1.2) -> int:
    """Height that :func:`draw_paragraph` would consume for ``text``."""
    lines = wrap_text(text, font, max_width)
    return int(text_height(font) * line_spacing) * max(1, len(lines))


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------


class InfographicRenderer:
    """Composes a finished infographic image from content + illustrations."""

    def __init__(
        self,
        content: InfographicContent,
        theme: ThemeSettings,
        layout: str = "Portrait (A4)",
        dpi: int = 300,
    ) -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}; choose one of {list(LAYOUTS)}.")
        self.content = content
        self.theme = theme
        self.layout = layout
        self.dpi = dpi
        base_w, base_h = LAYOUTS[layout]
        self.width = int(base_w * dpi / 300)
        self.height = int(base_h * dpi / 300)
        # Everything scales off the sheet's *short* side, so one design unit maps
        # to the same physical size in both portrait and landscape, and to the
        # same relative size at any DPI (a 2x DPI render is simply sharper).
        self.unit = min(self.width, self.height) / 2480.0

    # -- public API ---------------------------------------------------------

    def render(
        self,
        hero_image: Optional[Image.Image] = None,
        section_images: Optional[Sequence[Optional[Image.Image]]] = None,
    ) -> Image.Image:
        """Render the infographic, scaling type + art to best fill the sheet."""
        section_images = list(section_images or [])
        base = max(0.4, self.theme.font_scale)
        # Binary-search the largest scale whose composition still fits: short
        # topics (and two-column layouts, which split the content in half) grow
        # to fill the page with no dead space, while long ones shrink until
        # every card fits the fixed sheet height.
        lo, hi = base * 0.6, base * 2.4
        best: Optional[Image.Image] = None
        for _ in range(9):
            mid = (lo + hi) / 2
            candidate = self._compose(hero_image, section_images, mid)
            if candidate is not None:
                best = candidate
                lo = mid
            else:
                hi = mid
        if best is not None:
            return best
        # Nothing fits even at the smallest scale: render anyway, allowing
        # minimal overflow rather than failing outright.
        logger.warning("Content is long; rendering at minimum type scale.")
        return self._compose(hero_image, section_images, 0.6, force=True)  # type: ignore[return-value]

    # -- internals ----------------------------------------------------------

    def _t(self, value: float) -> int:
        """Scale a design unit to pixels."""
        return int(round(value * self.unit))

    def _font(self, size: float, bold: bool = False, font_scale: float = 1.0):
        """Build a font from design units, honouring the global type scale."""
        return load_font(max(10, int(size * self.unit * font_scale)), bold=bold)

    def _palette(self):
        """Resolve the theme into RGB tuples, guaranteeing card separation."""
        theme = self.theme
        surface = parse_hex(theme.surface)
        background = parse_hex(theme.background)
        if contrast_ratio(surface, background) < 1.04:
            surface = lighten(surface, 0.07) if relative_luminance(background) < 0.5 else darken(surface, 0.05)
        return {
            "accent": parse_hex(theme.accent),
            "secondary": parse_hex(theme.secondary),
            "surface": surface,
            "heading": parse_hex(theme.heading_color),
            "body": parse_hex(theme.body_color),
            "muted": parse_hex(theme.muted_color),
            "on_accent": readable_text_color(parse_hex(theme.accent)),
        }

    def _compose(
        self,
        hero_image: Optional[Image.Image],
        section_images: Sequence[Optional[Image.Image]],
        font_scale: float,
        force: bool = False,
    ) -> Optional[Image.Image]:
        """Dispatch to the layout-specific composer for this topic's variant."""
        variant = self._pick_variant(section_images)
        if self.layout.startswith("Landscape"):
            return self._compose_two_column(
                hero_image, section_images, font_scale, force,
                title_size=82, margin=self._t(96), gap=self._t(56),
                hero_h=self._t(360),
                section_head=58, section_body=48,
                section_thumb=200 * font_scale, section_padding=self._t(26),
                left_ratio=0.48,
            )
        if variant == "grid":
            return self._compose_portrait_grid(hero_image, section_images, font_scale, force)
        if variant == "split":
            return self._compose_two_column(
                hero_image, section_images, font_scale, force,
                title_size=100, margin=self._t(132), gap=self._t(60),
                hero_h=self._t(440),
                section_head=58, section_body=46,
                section_thumb=320 * font_scale, section_padding=self._t(38),
                left_ratio=0.46,
            )
        return self._compose_portrait(hero_image, section_images, font_scale, force)

    def _pick_variant(self, section_images: Sequence[Optional[Image.Image]]) -> str:
        """Choose a portrait layout that fits the topic.

        Gemini may suggest one (``content.layout_style``); otherwise fall back to
        a heuristic: diagram-heavy topics get the two-column ``grid`` so each
        illustration gets real space, everything else stays a linear ``list``.
        """
        hint = (getattr(self.content, "layout_style", "") or "").strip().lower()
        if hint in ("list", "grid", "split"):
            return hint
        count = len(self.content.sections)
        illustrated = sum(1 for image in section_images if image is not None)
        if count >= 4 and illustrated >= max(2, count - 1):
            return "grid"
        return "list"

    def _draw_header(self, canvas, draw, font, colors, x0, x1, title_size: float) -> int:
        """Draw the branding pill, title, subtitle and rule. Returns the new y."""
        cursor = self._t(132)
        pill_font = font(30, True)
        draw_label(
            draw,
            (self.content.visual_theme or self.theme.style).upper()[:38],
            (x0, cursor),
            pill_font,
            colors["on_accent"],
            colors["accent"],
        )
        cursor += self._t(66)

        title_font = font(title_size, True)
        cursor += draw_paragraph(draw, self.content.title, (x0, cursor), title_font, colors["heading"], x1 - x0, 1.12)
        cursor += self._t(12)

        subtitle_font = font(title_size * 0.44)
        cursor += draw_paragraph(draw, self.content.subtitle, (x0, cursor), subtitle_font, colors["muted"], x1 - x0, 1.3)
        cursor += self._t(26)

        draw.rounded_rectangle(
            (x0, cursor, x0 + self._t(240), cursor + self._t(12)), radius=self._t(6), fill=colors["accent"]
        )
        return cursor + self._t(40)

    def _draw_footer(self, canvas, draw, font, colors, margin, footer_h) -> None:
        footer_font = font(26)
        footer = f"{self.theme.footer_text}   |   {self.layout}   |   {self.dpi} DPI"
        draw.text((margin, self.height - footer_h), footer, font=footer_font, fill=colors["muted"])

    def _paste_hero(self, canvas, image, x0, x1, y, max_h, radius_units: float = 44) -> int:
        """Draw the hero as a *full-width* banner and return the y below it.

        The banner always spans the whole column and is cropped to fill (cover),
        so the illustration reads as a proper hero instead of a small picture
        floating in the middle of the page with dead space on either side.
        """
        max_w = max(1, x1 - x0)
        height = max(1, int(max_h))
        paste_rounded(canvas, image, (x0, y, x0 + max_w, y + height), self._t(radius_units), fit="cover")
        return y + height

    # -- portrait (single column, top-to-bottom) ---------------------------

    def _compose_portrait(self, hero_image, section_images, font_scale, force=False) -> Optional[Image.Image]:
        """Vertical A4 poster: header, hero, intro, sections, facts, takeaway."""
        theme, colors = self.theme, self._palette()
        canvas = Image.new("RGBA", (self.width, self.height), parse_hex(theme.background) + (255,))
        draw = ImageDraw.Draw(canvas)
        margin = self._t(138)
        footer_h = self._t(112)

        def font(size: float, bold: bool = False):
            return self._font(size, bold, font_scale)

        cursor = self._draw_header(canvas, draw, font, colors, margin, self.width - margin, 116)

        if hero_image is not None and theme.show_illustrations:
            cursor = self._paste_hero(
                canvas, hero_image, margin, self.width - margin, cursor, self._t(400)
            ) + self._t(32)
            draw = ImageDraw.Draw(canvas)

        cursor = self._text_card(
            canvas, draw, self.content.introduction, (margin, cursor, self.width - margin),
            {"font": font(44), "fill": colors["body"], "surface": colors["surface"],
             "accent": colors["accent"], "bar": None, "padding": self._t(40)},
        ) + self._t(26)

        for index, section in enumerate(self.content.sections):
            illustration = section_images[index] if index < len(section_images) else None
            if not theme.show_illustrations:
                illustration = None
            cursor = self._section_card(
                canvas, draw, section, illustration, (margin, cursor, self.width - margin),
                colors["accent"] if index % 2 == 0 else colors["secondary"], font, colors,
                head_size=66, body_size=52, thumb_size=300 * font_scale, padding=self._t(34),
            ) + self._t(20)

        cursor = self._facts_card(
            canvas, draw, self.content.key_facts, (margin, cursor, self.width - margin), font, colors,
            fact_size=52, heading_size=42, padding=self._t(30),
        ) + self._t(22)

        cursor = self._text_card(
            canvas, draw, self.content.conclusion, (margin, cursor, self.width - margin),
            {"heading": "TAKEAWAY", "heading_font": font(38, True), "font": font(54),
             "fill": colors["body"], "surface": colors["surface"], "accent": colors["accent"],
             "bar": colors["accent"], "padding": self._t(30)},
        ) + self._t(26)

        if cursor + footer_h > self.height and not force:
            return None
        self._draw_footer(canvas, draw, font, colors, margin, footer_h)
        return canvas.convert("RGB")

    # -- two columns (narrative beside sections) ---------------------------

    def _compose_two_column(
        self,
        hero_image,
        section_images,
        font_scale,
        force=False,
        *,
        title_size: float,
        margin: int,
        gap: int,
        hero_h: int,
        section_head: float,
        section_body: float,
        section_thumb: float,
        section_padding: int,
        left_ratio: float = 0.5,
    ) -> Optional[Image.Image]:
        """Narrative column (hero, intro, facts, takeaway) beside the sections.

        Shared by the landscape sheet and the portrait ``split`` variant.
        ``left_ratio`` sets the narrative column's share of the width; the
        section column takes the rest. Giving the *sections* more width lets
        their body text wrap onto fewer lines, which in turn lets the type scale
        grow, so text-heavy topics stay legible.
        """
        theme, colors = self.theme, self._palette()
        canvas = Image.new("RGBA", (self.width, self.height), parse_hex(theme.background) + (255,))
        draw = ImageDraw.Draw(canvas)
        footer_h = self._t(120)
        right_limit = self.height - footer_h

        def font(size: float, bold: bool = False):
            return self._font(size, bold, font_scale)

        cursor = self._draw_header(canvas, draw, font, colors, margin, self.width - margin, title_size)

        content_w = self.width - margin * 2
        left_w = int((content_w - gap) * left_ratio)
        left = (margin, margin + left_w)
        right = (margin + left_w + gap, self.width - margin)

        # --- left column: hero, introduction, key facts, takeaway -----------
        y = cursor
        if hero_image is not None and theme.show_illustrations:
            y = self._paste_hero(canvas, hero_image, left[0], left[1], y, hero_h, 40) + self._t(24)
            draw = ImageDraw.Draw(canvas)

        y = self._text_card(
            canvas, draw, self.content.introduction, (left[0], y, left[1]),
            {"font": font(44), "fill": colors["body"], "surface": colors["surface"],
             "accent": colors["accent"], "bar": None, "padding": self._t(40)},
        ) + self._t(20)

        y = self._facts_card(
            canvas, draw, self.content.key_facts, (left[0], y, left[1]), font, colors,
            fact_size=54, heading_size=42, padding=self._t(32),
        ) + self._t(20)

        y = self._text_card(
            canvas, draw, self.content.conclusion, (left[0], y, left[1]),
            {"heading": "TAKEAWAY", "heading_font": font(38, True), "font": font(56),
             "fill": colors["body"], "surface": colors["surface"], "accent": colors["accent"],
             "bar": colors["accent"], "padding": self._t(30)},
        )
        left_bottom = y

        # --- right column: the educational sections -------------------------
        y = cursor
        for index, section in enumerate(self.content.sections):
            illustration = section_images[index] if index < len(section_images) else None
            if not theme.show_illustrations:
                illustration = None
            y = self._section_card(
                canvas, draw, section, illustration, (right[0], y, right[1]),
                colors["accent"] if index % 2 == 0 else colors["secondary"],
                font, colors, head_size=section_head, body_size=section_body,
                thumb_size=section_thumb, padding=section_padding,
            ) + self._t(18)
        right_bottom = y

        if max(left_bottom, right_bottom) > right_limit and not force:
            return None
        self._draw_footer(canvas, draw, font, colors, margin, footer_h)
        return canvas.convert("RGB")

    # -- portrait grid (two columns of illustrated cards) ------------------

    def _compose_portrait_grid(self, hero_image, section_images, font_scale, force=False) -> Optional[Image.Image]:
        """Vertical A4 poster with the sections laid out as a two-column grid.

        Each section card stacks its illustration above the text, so diagrams get
        real width instead of a cropped thumbnail. Cards in a row share a height.
        """
        theme, colors = self.theme, self._palette()
        canvas = Image.new("RGBA", (self.width, self.height), parse_hex(theme.background) + (255,))
        draw = ImageDraw.Draw(canvas)
        margin = self._t(138)
        gap = self._t(46)
        footer_h = self._t(112)

        def font(size: float, bold: bool = False):
            return self._font(size, bold, font_scale)

        cursor = self._draw_header(canvas, draw, font, colors, margin, self.width - margin, 116)

        if hero_image is not None and theme.show_illustrations:
            cursor = self._paste_hero(
                canvas, hero_image, margin, self.width - margin, cursor, self._t(320)
            ) + self._t(30)
            draw = ImageDraw.Draw(canvas)

        cursor = self._text_card(
            canvas, draw, self.content.introduction, (margin, cursor, self.width - margin),
            {"font": font(50), "fill": colors["body"], "surface": colors["surface"],
             "accent": colors["accent"], "bar": None, "padding": self._t(36)},
        ) + self._t(28)

        content_w = self.width - margin * 2
        col_w = (content_w - gap) // 2
        head_size, body_size = 62.0, 48.0
        padding = self._t(34)
        max_img_h = int(self._t(300) * font_scale)

        sections = list(self.content.sections)
        for row_start in range(0, len(sections), 2):
            row = list(range(row_start, min(row_start + 2, len(sections))))
            heights = []
            for index in row:
                illustration = section_images[index] if index < len(section_images) else None
                if not theme.show_illustrations:
                    illustration = None
                heights.append(
                    self._measure_grid_card(sections[index], illustration, col_w, font,
                                            head_size, body_size, padding, max_img_h)
                )
            row_h = max(heights)
            for pos, index in enumerate(row):
                x_left = margin + pos * (col_w + gap)
                illustration = section_images[index] if index < len(section_images) else None
                if not theme.show_illustrations:
                    illustration = None
                self._section_card_boxed(
                    canvas, sections[index], illustration,
                    (x_left, cursor, x_left + col_w, cursor + row_h),
                    colors["accent"] if index % 2 == 0 else colors["secondary"],
                    font, colors, head_size=head_size, body_size=body_size,
                    padding=padding, max_img_h=max_img_h,
                )
                draw = ImageDraw.Draw(canvas)
            cursor += row_h + self._t(30)

        cursor = self._facts_card(
            canvas, draw, self.content.key_facts, (margin, cursor, self.width - margin), font, colors,
            fact_size=56, heading_size=42, padding=self._t(30),
        ) + self._t(24)

        cursor = self._text_card(
            canvas, draw, self.content.conclusion, (margin, cursor, self.width - margin),
            {"heading": "TAKEAWAY", "heading_font": font(40, True), "font": font(60),
             "fill": colors["body"], "surface": colors["surface"], "accent": colors["accent"],
             "bar": colors["accent"], "padding": self._t(30)},
        ) + self._t(28)

        if cursor + footer_h > self.height and not force:
            return None
        self._draw_footer(canvas, draw, font, colors, margin, footer_h)
        return canvas.convert("RGB")

    # -- card builders ------------------------------------------------------

    def _fit_heading(self, make_font, base_font, text: str, size: float, max_width: int):
        """Shrink a section heading so its longest word fits on one line.

        Headings are short labels; without this the generic wrapper hard-splits
        an over-long word with an ellipsis (e.g. "Condensati\u2026"), which looks
        broken. Reducing the type size instead keeps the label legible. The loop
        is needed because the width/point-size relation is not perfectly linear
        once the font is rasterised, so a single ratio can still be a pixel or
        two too wide.
        """
        longest = max((text or "").split(), key=len, default="")
        if not longest:
            return base_font
        candidate = base_font
        for _ in range(6):
            word_w = text_width(longest, candidate)
            if word_w <= max_width:
                break
            size = max(size * 0.55, size * max_width / word_w)
            candidate = make_font(size, True)
        return candidate

    def _bar_inset(self) -> int:
        """Left offset that clears the accent bar drawn by :meth:`_card_shell`."""
        return self._t(26) + self._t(16) + self._t(20)

    def _card_shell(
        self,
        canvas: Image.Image,
        box: Tuple[int, int, int, int],
        surface: RGB,
        bar: Optional[RGB],
        radius_scale: float = 1.0,
    ) -> ImageDraw.ImageDraw:
        radius = int(self.theme.corner_radius * self.unit * radius_scale)
        draw_shadow(canvas, box, radius)
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle(box, radius=radius, fill=surface)
        if bar is not None:
            left, top, _, bottom = box
            width = self._t(16)
            inset = self._t(26)
            draw.rounded_rectangle(
                (left + inset, top + inset, left + inset + width, bottom - inset),
                radius=width // 2,
                fill=bar,
            )
        return draw

    def _text_card(self, canvas, draw, text, box_x, options) -> int:
        """Generic single-column text card; returns the new cursor y."""
        x0, y0, x1 = box_x
        padding = options["padding"]
        inner_w = (x1 - x0) - padding * 2 - (self._t(40) if options.get("bar") else 0)
        text_x = x0 + padding + (self._t(40) if options.get("bar") else 0)
        height = padding * 2 + _measure_lines(text, options["font"], inner_w)
        heading = options.get("heading")
        heading_font = options.get("heading_font")
        if heading and heading_font:
            height += _measure_lines(heading, heading_font, inner_w) + self._t(16)
        box = (x0, y0, x1, y0 + height)
        draw = self._card_shell(canvas, box, options["surface"], options.get("bar"))
        y = y0 + padding
        if heading and heading_font:
            draw.text((text_x, y), heading, font=heading_font, fill=options["accent"])
            y += _measure_lines(heading, heading_font, inner_w) + self._t(16)
        draw_paragraph(draw, text, (text_x, y), options["font"], options["fill"], inner_w)
        return box[3]

    def _section_card(
        self,
        canvas,
        draw,
        section,
        illustration,
        box_x,
        accent,
        font,
        colors,
        head_size: float = 48,
        body_size: float = 34,
        thumb_size: float = 330,
        padding: Optional[int] = None,
    ) -> int:
        """One section card: accent bar, optional thumbnail, heading and body."""
        x0, y0, x1 = box_x
        padding = padding if padding is not None else self._t(46)
        bar_gap = self._t(30)
        thumb = self._t(thumb_size) if illustration is not None else 0
        # Never let the thumbnail take more than a third of the card width, or a
        # narrow column squeezes the heading into mid-word line breaks.
        thumb = min(thumb, int((x1 - x0) * 0.33))

        text_x = x0 + padding + bar_gap + (thumb + self._t(40) if thumb else 0)
        inner_w = (x1 - padding) - text_x

        heading_font = font(head_size, True)
        body_font = font(body_size)

        # Draw the emoji icon with a dedicated colour-emoji font, then the heading
        # with the text font. If no emoji font is installed the icon is skipped
        # rather than rendered as a "tofu" box.
        icon = (section.icon or "").strip()
        emoji_font = load_emoji_font(getattr(heading_font, "size", self._t(head_size)))
        icon_w = 0
        if icon and emoji_font is not None:
            try:
                icon_w = int(emoji_font.getlength(icon)) + self._t(22)
            except Exception:  # noqa: BLE001 - never let a missing glyph break layout
                icon_w = 0

        heading_text = section.heading
        heading_w = max(self._t(120), inner_w - icon_w)
        heading_font = self._fit_heading(font, heading_font, heading_text, head_size, heading_w)
        text_h = _measure_lines(heading_text, heading_font, heading_w, 1.2) + self._t(12)
        text_h += _measure_lines(section.body, body_font, inner_w)

        height = padding * 2 + max(thumb, text_h)
        box = (x0, y0, x1, y0 + height)
        draw = self._card_shell(canvas, box, colors["surface"], accent)

        if illustration is not None:
            # "contain" keeps the *whole* diagram visible (labels and edges
            # intact) instead of centre-cropping it to fill the square.
            paste_rounded(
                canvas,
                illustration,
                (x0 + padding + bar_gap, y0 + padding, x0 + padding + bar_gap + thumb, y0 + padding + thumb),
                self._t(28),
                fit="contain",
            )
            draw = ImageDraw.Draw(canvas)

        y = y0 + (height - text_h) // 2
        if icon_w:
            draw.text((text_x, y), icon, font=emoji_font, embedded_color=True)
        draw_paragraph(draw, heading_text, (text_x + icon_w, y), heading_font, colors["heading"], heading_w, 1.2)
        y += _measure_lines(heading_text, heading_font, heading_w, 1.2) + self._t(12)
        draw_paragraph(draw, section.body, (text_x, y), body_font, colors["body"], inner_w)
        return box[3]

    def _grid_card_parts(self, section, illustration, col_w, font, head_size, body_size, padding, max_img_h):
        """Measure one illustrated grid card: returns (inner_w, img_h, text_h).

        ``img_h`` is the height the illustration will occupy; it is derived from
        the artwork's own aspect ratio (never wider than the card, never taller
        than ``max_img_h``) so the *whole* image fits without cropping.
        ``text_h`` is the heading + body height below it.
        """
        inset = max(padding, self._bar_inset())
        inner_w = max(1, col_w - inset - padding)
        heading_font = font(head_size, True)
        body_font = font(body_size)
        text_h = _measure_lines(section.heading, heading_font, inner_w, 1.2) + self._t(14)
        text_h += _measure_lines(section.body, body_font, inner_w)
        img_h = 0
        if illustration is not None:
            # Size the artwork to its own aspect ratio so wide diagrams stay
            # legible end-to-end and tall ones use the full height budget.
            src_w, src_h = illustration.size
            if src_w > 0 and src_h > 0:
                img_h = min(max_img_h, max(1, int(round(inner_w * src_h / src_w))))
            else:
                img_h = max_img_h
        return inner_w, img_h, text_h

    def _measure_grid_card(self, section, illustration, col_w, font, head_size, body_size, padding, max_img_h) -> int:
        """Natural height of one illustrated grid card (used to size a row)."""
        _, img_h, text_h = self._grid_card_parts(
            section, illustration, col_w, font, head_size, body_size, padding, max_img_h
        )
        gap = self._t(28) if img_h else 0
        return padding * 2 + img_h + gap + text_h

    def _section_card_boxed(
        self,
        canvas,
        section,
        illustration,
        box,
        accent,
        font,
        colors,
        head_size: float = 42,
        body_size: float = 30,
        padding: Optional[int] = None,
        max_img_h: Optional[int] = None,
    ) -> None:
        """Grid section card: illustration stacked above heading + body.

        Unlike :meth:`_section_card` the box height is fixed by the caller (all
        cards in a row share one height), so the content is vertically centred
        inside the card instead of growing it.
        """
        x0, y0, x1, y1 = box
        padding = padding if padding is not None else self._t(42)
        max_img_h = max_img_h if max_img_h is not None else self._t(540)
        inner_w, img_h, text_h = self._grid_card_parts(
            section, illustration, x1 - x0, font, head_size, body_size, padding, max_img_h
        )

        heading_font = font(head_size, True)
        body_font = font(body_size)
        icon = (section.icon or "").strip()
        emoji_font = load_emoji_font(getattr(heading_font, "size", self._t(head_size)))
        icon_w = 0
        if icon and emoji_font is not None:
            try:
                icon_w = int(emoji_font.getlength(icon)) + self._t(20)
            except Exception:  # noqa: BLE001 - never let a missing glyph break layout
                icon_w = 0
        heading_w = max(self._t(120), inner_w - icon_w)
        heading_font = self._fit_heading(font, heading_font, section.heading, head_size, heading_w)

        draw = self._card_shell(canvas, (x0, y0, x1, y1), colors["surface"], accent)
        gap = self._t(28) if img_h else 0
        content_h = img_h + gap + text_h
        y = y0 + max(padding, (y1 - y0 - content_h) // 2)
        content_x = x0 + max(padding, self._bar_inset())

        if illustration is not None:
            _, drawn_h = paste_rounded(
                canvas,
                illustration,
                (content_x, y, content_x + inner_w, y + img_h),
                self._t(24),
                fit="contain",
            )
            draw = ImageDraw.Draw(canvas)
            y += drawn_h + gap

        if icon_w:
            draw.text((content_x, y), icon, font=emoji_font, embedded_color=True)
        draw_paragraph(draw, section.heading, (content_x + icon_w, y), heading_font, colors["heading"], heading_w, 1.2)
        y += _measure_lines(section.heading, heading_font, heading_w, 1.2) + self._t(14)
        draw_paragraph(draw, section.body, (content_x, y), body_font, colors["body"], inner_w)

    def _facts_card(
        self,
        canvas,
        draw,
        facts,
        box_x,
        font,
        colors,
        fact_size: float = 34,
        heading_size: float = 30,
        padding: Optional[int] = None,
    ) -> int:
        """A tinted card listing the AI-generated key facts."""
        x0, y0, x1 = box_x
        padding = padding if padding is not None else self._t(50)
        fact_font = font(fact_size)
        heading_font = font(heading_size, True)
        inner_w = (x1 - x0) - padding * 2

        height = padding * 2 + _measure_lines("KEY FACTS", heading_font, inner_w) + self._t(18)
        for fact in facts:
            height += _measure_lines(fact, fact_font, inner_w - self._t(40)) + self._t(16)
        box = (x0, y0, x1, y0 + height)

        tint = mix(colors["accent"], self.theme.background, 0.86)
        draw_shadow(canvas, box, int(self.theme.corner_radius * self.unit))
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle(box, radius=int(self.theme.corner_radius * self.unit), fill=tint)

        text_color = readable_text_color(tint)
        y = y0 + padding
        draw.text((x0 + padding, y), "KEY FACTS", font=heading_font, fill=colors["accent"])
        y += _measure_lines("KEY FACTS", heading_font, inner_w) + self._t(18)
        for fact in facts:
            y = _draw_bullet(draw, fact, (x0 + padding, y), fact_font, text_color, colors["accent"], inner_w)
            y += self._t(16)
        return box[3]


def _draw_bullet(draw, text, origin, font, fill, bullet_color, max_width) -> int:
    """Draw a bulleted fact and return the y coordinate after it."""
    x, y = origin
    indent = int(text_height(font) * 0.9)
    dot = max(5, int(text_height(font) * 0.16))
    dot_y = y + int(text_height(font) * 0.34)
    draw.ellipse((x, dot_y, x + dot * 2, dot_y + dot * 2), fill=bullet_color)
    used = draw_paragraph(draw, text, (x + indent, y), font, fill, max_width - indent)
    return y + used


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------


def render_infographic(
    content: InfographicContent,
    theme: Optional[ThemeSettings] = None,
    layout: str = "Portrait (A4)",
    hero_image: Optional[Image.Image] = None,
    section_images: Optional[Sequence[Optional[Image.Image]]] = None,
    dpi: int = 300,
) -> Image.Image:
    """Render ``content`` into a finished infographic image.

    This is the single entry point used by the UI and by :mod:`editor`.
    """
    theme = theme or ThemeSettings.from_style("Modern Academic")
    renderer = InfographicRenderer(content, theme, layout=layout, dpi=dpi)
    return renderer.render(hero_image=hero_image, section_images=section_images)


def save_infographic(image: Image.Image, path) -> str:
    """Save ``image`` as a PNG (with the DPI tag embedded) and return the path."""
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG", dpi=(300, 300), optimize=True)
    logger.info("Infographic saved to %s", target)
    return str(target)


def available_layouts() -> List[str]:
    return list(LAYOUTS.keys())
