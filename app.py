"""EduGraph AI - Streamlit web application.

Run with::

    streamlit run app.py

The UI is deliberately thin: all AI calls live in :mod:`ai_content` and
:mod:`image_generator`, all layout work in :mod:`infographic`, and every edit a
user makes is applied by :mod:`editor`.
"""

# EduGraph AI | app.py - Streamlit entry point and web UI (run: `streamlit run app.py`).
# Flow: user input -> generate_content() -> regenerate_illustrations() -> build_infographic() -> edit tabs -> PNG export.

from __future__ import annotations

import hashlib
import io
from datetime import datetime
from typing import Dict, List

import streamlit as st
from PIL import Image

from ai_content import (
    eden_available,
    gemini_available,
    generate_content,
    puter_available,
)
from editor import (
    IllustrationSet,
    apply_content_edits,
    apply_theme_edits,
    build_infographic,
    regenerate_illustrations,
)
from image_generator import providers_available
from infographic import LAYOUTS, STYLE_NAMES, ThemeSettings, save_infographic
from utils import (
    EDUCATIONAL_LEVELS,
    OUTPUT_DIR,
    EduGraphError,
    MissingCredentialError,
    get_logger,
    slugify,
)
from web_images import web_search_available

LOGGER = get_logger("edugraph.app")

st.set_page_config(
    page_title="EduGraph AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
      :root{
        --eg-primary:#4F46E5; --eg-primary-2:#7C3AED; --eg-ink:#0F172A;
        --eg-muted:#64748B; --eg-line:#E2E8F0;
      }
      /* Apply the app font everywhere EXCEPT Streamlit's icon elements - those
         must keep their icon font, or the glyphs render as literal words
         (e.g. "upload", "arrow") and overlap the surrounding labels. */
      html, body,
      [class*="st-"]:not([data-testid="stIconMaterial"]):not([class*="material-symbols"]) {
        font-family:"Inter","Segoe UI",-apple-system,Roboto,Helvetica,Arial,sans-serif;
      }
      /* Belt-and-braces: force the Material icon font back on icon elements. */
      [data-testid="stIconMaterial"],
      [class*="material-symbols"] {
        font-family:"Material Symbols Rounded" !important;
      }
      .block-container {padding-top:2rem; padding-bottom:4rem; max-width:1180px;}

      /* Hero banner */
      .eg-hero{
        position:relative; overflow:hidden;
        background:radial-gradient(120% 150% at 0% 0%, #4338CA 0%, #4F46E5 45%, #7C3AED 100%);
        color:#fff; padding:2.3rem 2.2rem; border-radius:22px; margin-bottom:1.5rem;
        box-shadow:0 24px 50px -24px rgba(79,70,229,.6);
      }
      .eg-hero::after{
        content:""; position:absolute; right:-60px; top:-70px; width:240px; height:240px;
        background:radial-gradient(closest-side, rgba(255,255,255,.22), transparent);
        border-radius:50%;
      }
      .eg-brand{display:flex; align-items:center; gap:.55rem; font-weight:700; font-size:.95rem; letter-spacing:.2px;}
      .eg-logo{width:30px; height:30px; border-radius:9px; background:rgba(255,255,255,.18);
        display:grid; place-items:center; font-size:16px;}
      .eg-hero h1{margin:.85rem 0 0; font-size:2.25rem; line-height:1.15; letter-spacing:-.6px; font-weight:750;}
      .eg-hero p{margin:.6rem 0 0; opacity:.92; font-size:1.03rem; max-width:62ch;}

      /* Cards */
      .eg-card{border:1px solid var(--eg-line); border-radius:16px; padding:1.05rem 1.15rem;
        background:#fff; box-shadow:0 1px 2px rgba(15,23,42,.04); margin-bottom:.6rem;}
      .eg-muted{color:var(--eg-muted); font-size:.88rem;}
      .eg-step{display:flex; align-items:center; gap:.6rem; margin-bottom:.5rem; font-weight:600;}
      .eg-step-num{flex:0 0 auto; display:grid; place-items:center; width:26px; height:26px;
        border-radius:8px; background:#EEF2FF; color:var(--eg-primary); font-weight:700; font-size:.8rem;}

      /* Loading card */
      .eg-loader{display:flex; align-items:center; gap:1.1rem; border:1px solid var(--eg-line);
        border-radius:16px; padding:1.1rem 1.3rem; margin:.6rem 0;
        background:linear-gradient(120deg,#F5F3FF,#EEF2FF);}
      .eg-spinner{width:42px; height:42px; flex:0 0 auto; border-radius:50%;
        background:conic-gradient(from 0deg,#4F46E5,#7C3AED,#06B6D4,#4F46E5);
        -webkit-mask:radial-gradient(farthest-side, transparent calc(100% - 5px), #000 calc(100% - 4px));
        mask:radial-gradient(farthest-side, transparent calc(100% - 5px), #000 calc(100% - 4px));
        animation:eg-spin .9s linear infinite;}
      @keyframes eg-spin{to{transform:rotate(360deg);}}
      .eg-loader-title{font-weight:650; font-size:1.02rem; color:var(--eg-ink);}
      .eg-loader-sub{color:var(--eg-muted); font-size:.85rem; margin-top:.18rem;}

      /* Primary buttons */
      div[data-testid="stButton"]>button[kind="primary"],
      div[data-testid="stDownloadButton"]>button[kind="primary"],
      [data-testid="stBaseButton-primary"]{
        background:linear-gradient(120deg,#4F46E5,#7C3AED); border:0; border-radius:12px;
        font-weight:650; padding:.6rem 1rem; box-shadow:0 10px 22px -12px rgba(79,70,229,.75);
      }
      div[data-testid="stButton"]>button[kind="primary"]:hover,
      div[data-testid="stDownloadButton"]>button[kind="primary"]:hover{
        filter:brightness(1.07);
      }
      .stTextArea textarea, .stTextInput input, .stSelectbox div[data-baseweb="select"]>div{
        border-radius:12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


def _init_state() -> None:
    """Create the keys the app relies on, once per session."""
    defaults = {
        "content": None,
        "theme": ThemeSettings.from_style("Modern Academic"),
        "layout": "Portrait (A4)",
        "illustrations": IllustrationSet(),
        "image": None,
        "png_bytes": None,
        "topic": "",
        "level": EDUCATIONAL_LEVELS[2],
        "style": "Modern Academic",
        "rev": 0,
        "last_error": None,
        "last_notice": None,
        # Fixed defaults - these stay off the UI so the app stays simple.
        "hero_count": True,
        "section_count": 4,
        "provider": "auto",
        "image_source": "auto",
        "dpi": 300,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _bump_revision() -> None:
    """Invalidate editor widgets so they pick up the latest model values."""
    st.session_state.rev += 1


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", dpi=(300, 300), optimize=True)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------


def _loader_html(title: str, subtitle: str) -> str:
    """A single friendly loading card with an animated gradient spinner."""
    return (
        '<div class="eg-loader"><div class="eg-spinner"></div>'
        f'<div><div class="eg-loader-title">{title}</div>'
        f'<div class="eg-loader-sub">{subtitle}</div></div></div>'
    )


def _run_generation(topic: str, level: str, style: str, layout: str) -> None:
    """Full generation pipeline: content -> illustrations -> composition."""
    slot = st.empty()
    slot.markdown(
        _loader_html("Crafting your infographic…", "Writing the lesson and finding diagrams. Expected time: about 1–2 minutes."),
        unsafe_allow_html=True,
    )
    try:
        content = generate_content(topic, level, style)
        theme = ThemeSettings.from_style(style)
        illustrations = regenerate_illustrations(
            content,
            style=style,
            include_hero=bool(st.session_state.hero_count),
            section_count=int(st.session_state.section_count),
            provider=None,
            source=st.session_state.image_source,
        )
        image = build_infographic(content, theme, layout, illustrations, dpi=int(st.session_state.dpi))

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = OUTPUT_DIR / f"edugraph-{slugify(content.title)}-{timestamp}.png"
        save_infographic(image, path)
        slot.empty()

        notice = f"Infographic ready and saved to {path.name}"
        if illustrations.missing_count():
            notice += f" — {illustrations.missing_count()} illustration(s) missing; retry from the Illustrations tab."
        st.session_state.update(
            content=content,
            theme=theme,
            layout=layout,
            illustrations=illustrations,
            image=image,
            png_bytes=_png_bytes(image),
            last_error=None,
            last_notice=notice,
        )
        _bump_revision()
    except MissingCredentialError as exc:
        slot.empty()
        st.session_state.last_error = str(exc)
    except EduGraphError as exc:
        slot.empty()
        st.session_state.last_error = str(exc)
    except Exception as exc:  # noqa: BLE001 - never let the UI die silently
        LOGGER.exception("Unexpected failure during generation")
        slot.empty()
        st.session_state.last_error = f"Unexpected error: {exc}"


def _rebuild() -> None:
    """Re-render the infographic from the current session state."""
    content = st.session_state.content
    if content is None:
        return
    image = build_infographic(
        content,
        st.session_state.theme,
        st.session_state.layout,
        st.session_state.illustrations,
        dpi=int(st.session_state.dpi),
    )
    st.session_state.image = image
    st.session_state.png_bytes = _png_bytes(image)


# ---------------------------------------------------------------------------
# Main area - header + input
# ---------------------------------------------------------------------------


def _render_header(show_steps: bool) -> None:
    st.markdown(
        """
        <div class="eg-hero">
          <div class="eg-brand"><span class="eg-logo">🎓</span> EduGraph AI</div>
          <h1>Turn any topic into a beautiful infographic.</h1>
          <p>Describe what you want to teach — EduGraph AI writes the lesson, adds the
             illustrations and designs a ready-to-download infographic.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if show_steps:
        col_a, col_b, col_c = st.columns(3)
        steps = [
            ("1", "Describe your topic", "Enter a topic and choose the audience level and look."),
            ("2", "Generate", "The lesson and illustrations are created for you."),
            ("3", "Refine & export", "Fine-tune the text and design, then download your PNG."),
        ]
        for column, (num, title, body) in zip((col_a, col_b, col_c), steps):
            with column:
                st.markdown(
                    f'<div class="eg-card"><div class="eg-step">'
                    f'<span class="eg-step-num">{num}</span>{title}</div>'
                    f'<span class="eg-muted">{body}</span></div>',
                    unsafe_allow_html=True,
                )


def _input_panel() -> bool:
    """The main-area writing space. Returns True when the user asked to generate."""
    with st.container(border=True):
        st.markdown("### Create your infographic")
        st.caption("Describe the topic — you can refine everything afterwards.")
        st.session_state.topic = st.text_area(
            "Topic or educational brief",
            value=st.session_state.topic,
            height=120,
            placeholder="e.g. How photosynthesis converts sunlight into chemical energy",
            label_visibility="collapsed",
        )
        col_level, col_style, col_layout = st.columns(3)
        st.session_state.level = col_level.selectbox(
            "Educational level",
            EDUCATIONAL_LEVELS,
            index=EDUCATIONAL_LEVELS.index(st.session_state.level),
        )
        st.session_state.style = col_style.selectbox(
            "Infographic style",
            STYLE_NAMES,
            index=STYLE_NAMES.index(st.session_state.style),
        )
        layout_names = list(LAYOUTS.keys())
        st.session_state.layout = col_layout.radio(
            "Layout",
            layout_names,
            index=layout_names.index(st.session_state.layout),
        )
        return st.button("✨ Generate infographic", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Result - preview + editor
# ---------------------------------------------------------------------------


def _content_tab() -> None:
    content = st.session_state.content
    rev = st.session_state.rev
    st.caption("Edit the text that appears on your infographic.")

    title = st.text_input("Title", value=content.title, key=f"ed_title_{rev}")
    subtitle = st.text_input("Subtitle", value=content.subtitle, key=f"ed_sub_{rev}")
    introduction = st.text_area("Introduction", value=content.introduction, height=90, key=f"ed_intro_{rev}")

    st.markdown("**Sections**")
    section_edits: List[Dict[str, str]] = []
    for index, section in enumerate(content.sections):
        with st.container(border=True):
            cols = st.columns([1, 6])
            icon = cols[0].text_input("Icon", value=section.icon, key=f"ed_icon_{rev}_{index}", label_visibility="collapsed")
            heading = cols[1].text_input("Heading", value=section.heading, key=f"ed_head_{rev}_{index}")
            body = st.text_area("Body", value=section.body, height=80, key=f"ed_body_{rev}_{index}")
            section_edits.append({"heading": heading, "body": body, "icon": icon})

    facts_text = st.text_area(
        "Key facts (one per line)", value="\n".join(content.key_facts), height=110, key=f"ed_facts_{rev}"
    )
    conclusion = st.text_area("Conclusion", value=content.conclusion, height=80, key=f"ed_concl_{rev}")

    if st.button("💾 Apply content & rebuild", type="primary"):
        try:
            st.session_state.content = apply_content_edits(
                content,
                {
                    "title": title,
                    "subtitle": subtitle,
                    "introduction": introduction,
                    "conclusion": conclusion,
                    "sections": section_edits,
                    "key_facts": facts_text,
                },
            )
            _rebuild()
            _bump_revision()
            st.session_state.last_notice = "Content updated."
            st.success("Content updated - infographic rebuilt.")
            st.rerun()
        except EduGraphError as exc:
            st.error(str(exc))


def _design_tab() -> None:
    theme: ThemeSettings = st.session_state.theme
    rev = st.session_state.rev

    style = st.selectbox("Style preset", STYLE_NAMES, index=STYLE_NAMES.index(theme.style), key=f"ed_style_{rev}")
    if st.button("↺ Load preset colours"):
        st.session_state.theme = ThemeSettings.from_style(style)
        _rebuild()
        _bump_revision()
        st.rerun()

    cols = st.columns(3)
    background = cols[0].color_picker("Background", theme.background, key=f"ed_bg_{rev}")
    surface = cols[1].color_picker("Card surface", theme.surface, key=f"ed_surf_{rev}")
    accent = cols[2].color_picker("Accent", theme.accent, key=f"ed_acc_{rev}")
    secondary = cols[0].color_picker("Secondary accent", theme.secondary, key=f"ed_sec_{rev}")
    heading_color = cols[1].color_picker("Heading text", theme.heading_color, key=f"ed_head_col_{rev}")
    body_color = cols[2].color_picker("Body text", theme.body_color, key=f"ed_body_col_{rev}")

    font_scale = st.slider("Font size", 0.6, 1.4, float(theme.font_scale), 0.05, key=f"ed_font_{rev}")
    footer_text = st.text_input("Footer text", value=theme.footer_text, key=f"ed_footer_{rev}")

    if st.button("🎨 Apply design & rebuild", type="primary"):
        st.session_state.theme = apply_theme_edits(
            theme,
            {
                "style": style,
                "background": background,
                "surface": surface,
                "accent": accent,
                "secondary": secondary,
                "heading_color": heading_color,
                "body_color": body_color,
                "muted_color": theme.muted_color,
                "font_scale": font_scale,
                "corner_radius": theme.corner_radius,
                "show_illustrations": theme.show_illustrations,
                "footer_text": footer_text,
            },
        )
        _rebuild()
        _bump_revision()
        st.session_state.last_notice = "Design updated."
        st.success("Design updated - infographic rebuilt.")
        st.rerun()


def _illustrations_tab() -> None:
    content = st.session_state.content
    illustrations: IllustrationSet = st.session_state.illustrations
    st.caption(
        f"Hero {'✅' if illustrations.hero else '❌'} · "
        f"{sum(1 for image in illustrations.sections if image)}/{len(content.sections)} sections illustrated"
    )

    columns = st.columns(4)
    for index, image in enumerate(illustrations.sections):
        with columns[index % 4]:
            if image is not None:
                st.image(image, caption=f"Section {index + 1}", use_container_width=True)
            else:
                st.markdown('<div class="eg-card eg-muted">No illustration</div>', unsafe_allow_html=True)
    if illustrations.hero is not None:
        st.image(illustrations.hero, caption="Hero", use_container_width=True)

    credits = illustrations.credits()
    if credits:
        with st.expander(f"Image sources ({len(credits)})", expanded=False):
            st.caption("Web results are third-party images - credit/verify before publishing.")
            for url in credits:
                st.markdown(f"- {url}")

    st.divider()
    st.markdown("**Hero image**")
    st.caption("Upload any image to use as the hero banner instead of the generated one.")
    uploaded = st.file_uploader(
        "Custom hero image",
        type=["png", "jpg", "jpeg", "webp"],
        key="hero_upload",
        label_visibility="collapsed",
    )
    if uploaded is not None:
        raw = uploaded.getvalue()
        marker = hashlib.sha1(raw).hexdigest()
        if st.session_state.get("hero_upload_marker") != marker:
            try:
                custom = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read that image: {exc}")
            else:
                st.session_state.illustrations.hero = custom
                st.session_state.illustrations.hero_provider = "custom upload"
                st.session_state.illustrations.hero_credit = ""
                st.session_state.hero_upload_marker = marker
                _rebuild()
                st.success("Custom hero image applied - infographic rebuilt.")
                st.rerun()

    if st.session_state.illustrations.hero_provider == "custom upload":
        if st.button("↺ Remove custom hero image"):
            st.session_state.illustrations.hero = None
            st.session_state.illustrations.hero_provider = None
            st.session_state.hero_upload_marker = None
            _rebuild()
            st.info("Custom hero removed - use 'Regenerate all' to fetch a new one.")
            st.rerun()

    st.divider()
    col_a, col_b = st.columns(2)
    retry_missing = col_a.button("🔁 Regenerate missing only", use_container_width=True)
    regenerate_all = col_b.button("🖼️ Regenerate all", type="primary", use_container_width=True)

    if retry_missing or regenerate_all:
        slot = st.empty()
        slot.markdown(
            _loader_html("Refreshing illustrations…", "Expected time: about 30–60 seconds."),
            unsafe_allow_html=True,
        )
        try:
            fresh = regenerate_illustrations(
                content,
                style=st.session_state.style,
                include_hero=True,
                section_count=len(content.sections),
                provider=None,
                source=st.session_state.image_source,
            )
            slot.empty()
            if retry_missing:
                # Keep the good images, only fill the gaps.
                merged = st.session_state.illustrations.resize_to(len(content.sections))
                if merged.hero is None and fresh.hero is not None:
                    merged.hero, merged.hero_provider = fresh.hero, fresh.hero_provider
                    merged.hero_credit = fresh.hero_credit
                for index, image in enumerate(fresh.sections):
                    if index < len(merged.sections) and merged.sections[index] is None and image is not None:
                        merged.sections[index] = image
                        merged.section_providers[index] = fresh.section_providers[index]
                        merged.section_credits[index] = fresh.section_credits[index]
                st.session_state.illustrations = merged
            else:
                st.session_state.illustrations = fresh.resize_to(len(content.sections))
            _rebuild()
            _bump_revision()
            st.success("Illustrations updated - infographic rebuilt.")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            slot.empty()
            st.error(f"Illustration regeneration failed: {exc}")


def _export_tab() -> None:
    image: Image.Image = st.session_state.image
    content = st.session_state.content
    st.caption(f"{st.session_state.layout} · {st.session_state.dpi} DPI · {image.size[0]}×{image.size[1]} px")
    filename = f"edugraph-{slugify(content.title)}-{datetime.now().strftime('%Y%m%d')}.png"
    st.download_button(
        "⬇️ Download high-resolution PNG",
        data=st.session_state.png_bytes,
        file_name=filename,
        mime="image/png",
        type="primary",
        use_container_width=True,
    )
    illustrated = sum(1 for img in st.session_state.illustrations.sections if img is not None)
    st.markdown(
        f'<div class="eg-card"><strong>Export details</strong><br>'
        f'<span class="eg-muted">File: {filename}<br>'
        f'Layout: {st.session_state.layout}<br>'
        f'Resolution: {image.size[0]}×{image.size[1]} px at {st.session_state.dpi} DPI<br>'
        f'Illustrations: {illustrated} of {len(content.sections)}</span></div>',
        unsafe_allow_html=True,
    )


def _render_result() -> None:
    content = st.session_state.content
    st.markdown(
        f'<div class="eg-hero"><h1>{content.title}</h1><p>{content.subtitle}</p></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        if st.session_state.image is not None:
            st.image(st.session_state.image, caption="Infographic preview", use_container_width=True)
    with right:
        if st.session_state.last_notice:
            st.success(st.session_state.last_notice)
        tabs = st.tabs(["📝 Content", "🎨 Design", "🖼️ Illustrations", "⬇️ Export"])
        with tabs[0]:
            _content_tab()
        with tabs[1]:
            _design_tab()
        with tabs[2]:
            _illustrations_tab()
        with tabs[3]:
            _export_tab()

        if st.button("🔄 Start a new infographic"):
            st.session_state.update(
                content=None, image=None, png_bytes=None, illustrations=IllustrationSet(),
                last_error=None, last_notice=None,
            )
            _bump_revision()
            st.rerun()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    _init_state()
    has_result = st.session_state.content is not None
    _render_header(show_steps=not has_result)

    if not eden_available() and not puter_available() and not gemini_available():
        st.error(
            "Content generation is not set up yet — set EDEN_API_KEY (or "
            "GEMINI_API_KEY) in your `.env` file locally, or in the app's "
            "**Secrets** on Streamlit Cloud, then reload the app."
        )
    elif not web_search_available() and not providers_available():
        st.warning("No illustration source is available - the infographic will render without images.")

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    generate_clicked = _input_panel()

    if generate_clicked:
        topic = st.session_state.topic.strip()
        if not topic:
            st.warning("Please enter a topic or brief.")
        else:
            _run_generation(topic, st.session_state.level, st.session_state.style, st.session_state.layout)

    if st.session_state.content is not None:
        st.divider()
        _render_result()


main()
