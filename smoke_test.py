"""End-to-end smoke test for EduGraph AI (not part of the app).

Usage:  python smoke_test.py [section_illustrations]
"""

# EduGraph AI | smoke_test.py - headless end-to-end check of the whole pipeline (not part of the app).
# Flow: content -> illustrations -> both layouts -> editor round-trip -> writes outputs/smoke-*.png.

from __future__ import annotations

import sys
import time

from ai_content import generate_content
from editor import apply_content_edits, apply_theme_edits, build_infographic, regenerate_illustrations
from infographic import LAYOUTS, ThemeSettings, save_infographic

TOPIC = "How photosynthesis converts sunlight into chemical energy"
SECTION_COUNT = int(sys.argv[1]) if len(sys.argv) > 1 else 2


def main() -> None:
    print("=" * 70)
    print("STEP 1  Gemini content generation")
    print("=" * 70)
    t0 = time.time()
    content = generate_content(TOPIC, "High School", "Modern Academic")
    print(f"title      : {content.title}")
    print(f"sections   : {len(content.sections)} -> {[s.heading for s in content.sections]}")
    print(f"key facts  : {len(content.key_facts)}")
    print(f"palette    : {content.suggested_palette}")
    print(f"elapsed    : {time.time() - t0:.1f}s")

    print()
    print("=" * 70)
    print(f"STEP 2  FLUX.1-schnell illustrations (hero + {SECTION_COUNT} sections)")
    print("=" * 70)
    t0 = time.time()

    def on_progress(done, total, label):
        print(f"  [{done}/{total}] {label}")

    illustrations = regenerate_illustrations(
        content,
        style="Modern Academic",
        include_hero=True,
        section_count=SECTION_COUNT,
        progress_callback=on_progress,
    )
    print(f"providers  : {illustrations.provider_summary()}")
    print(f"missing    : {illustrations.missing_count()}")
    print(f"elapsed    : {time.time() - t0:.1f}s")

    theme = ThemeSettings.from_style("Modern Academic")

    print()
    print("=" * 70)
    print("STEP 3  Compose both layouts")
    print("=" * 70)
    for layout in LAYOUTS:
        t0 = time.time()
        image = build_infographic(content, theme, layout, illustrations, dpi=300)
        path = save_infographic(image, f"outputs/smoke-{layout.split()[0].lower()}.png")
        print(f"{layout:16s} {image.size}  {time.time() - t0:.1f}s -> {path}")

    print()
    print("=" * 70)
    print("STEP 4  Editor: text + design edits, then rebuild")
    print("=" * 70)
    edited = apply_content_edits(
        content,
        {
            "title": content.title + " (edited)",
            "key_facts": "Edited fact one\nEdited fact two\nEdited fact three",
        },
    )
    print(f"edited title: {edited.title}")
    print(f"edited facts: {edited.key_facts}")

    new_theme = apply_theme_edits(theme, {"background": "#FFF7ED", "accent": "#F97316", "font_scale": 0.9})
    print(f"edited theme: bg={new_theme.background} accent={new_theme.accent} font_scale={new_theme.font_scale}")

    image = build_infographic(edited, new_theme, "Portrait (A4)", illustrations, dpi=150)
    path = save_infographic(image, "outputs/smoke-edited.png")
    print(f"edited render: {image.size} -> {path}")

    print()
    print("SMOKE TEST COMPLETE")


if __name__ == "__main__":
    main()
