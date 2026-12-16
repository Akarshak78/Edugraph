# EduGraph AI — Educational Infographic Generator

EduGraph AI turns a topic or a short educational brief into a **publication-ready
infographic**. A large language model plans and writes the lesson, a diffusion
model illustrates it, and Pillow composes the final high-resolution sheet — with
a full post-processing editor for refining text, colours and artwork before
export.

---

## How it works

```
topic + level + style
        │
        ▼
ai_content.generate_content()       # Eden AI (free models) → Gemini; Pydantic-validated
        │
        ▼
editor.regenerate_illustrations()   # per section: web_images (real diagram) or image_generator (FLUX art)
        │
        ▼
infographic.render_infographic()    # Pillow draws every word; auto shrink-to-fit; 300 DPI PNG
        │
        ▼
app.py (Streamlit)                  # preview → edit Content / Design / Illustrations → export
```

| Module | One-line role |
|--------|---------------|
| `app.py` | Streamlit UI + entry point; drives the whole flow and hosts the editor tabs. |
| `ai_content.py` | Turns the topic into schema-validated lesson copy (Eden AI → Gemini, with one repair pass). |
| `web_images.py` | Finds accurate, labelled diagrams on the web (Google CSE / keyless DuckDuckGo). |
| `image_generator.py` | Generates decorative FLUX.1-schnell art through a provider failover chain. |
| `infographic.py` | Pillow layout engine: draws all text + art onto the sheet (auto shrink-to-fit). |
| `editor.py` | Applies every user edit and rebuilds the artefact. |
| `utils.py` | Shared helpers: env/secrets, logging, colour maths, fonts, text wrapping. |

---

## 1. Problem statement

Educational content is expensive to produce. A teacher or content designer who
wants a single well-structured visual summary of a topic must:

1. research and distil the topic into an appropriate scope for a given audience,
2. design a visual hierarchy (title, sections, key facts, takeaway),
3. source or commission relevant illustrations,
4. typeset and export the result at print quality.

Each of these is a separate skill and a separate tool. Generic AI image
generators make the problem worse: they render text unreliably, producing
garbled words and invented facts that cannot be trusted in an educational
setting.

**EduGraph AI removes the whole chain.** It takes one sentence of input and
returns a validated, editable, print-resolution infographic in which *all*
factual text is model-written and programmatically typeset — never painted by a
pixel model.

---

## 2. Objectives

| # | Objective |
|---|-----------|
| O1 | Convert a topic/brief into structured educational copy (title, subtitle, introduction, 3–5 sections, key facts, conclusion) using a free LLM (Eden AI, with Google Gemini as fallback). |
| O2 | Enforce that output with a strict Pydantic schema so downstream stages never receive malformed content. |
| O3 | Generate supporting illustrations with FLUX.1-schnell through a hosted inference provider, with automatic provider failover. |
| O4 | Compose a high-resolution infographic with Pillow in both a vertical A4 and a landscape A4 layout. |
| O5 | Guarantee that no educational text is ever rendered by the image model. |
| O6 | Provide a post-processing editor (text, palette, font size, style, illustration regeneration) with instant rebuild. |
| O7 | Export a 300 DPI PNG. |
| O8 | Degrade gracefully: a missing or failing image provider must not break the application. |

---

## 3. System architecture

```
                    ┌──────────────────────────────┐
                    │  app.py  (Streamlit UI)      │
                    │  topic · level · style ·     │
                    │  preview · editor · export   │
                    └───────────────┬──────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
        ▼                           ▼                           ▼
┌───────────────┐          ┌────────────────┐          ┌────────────────┐
│ ai_content.py │          │image_generator │          │  editor.py     │
│               │          │     .py        │          │                │
│ Eden / Gemini │          │ FLUX.1-schnell │          │ content edits  │
│ + Pydantic    │          │ provider chain │          │ theme edits    │
│ schema        │          │ + failover     │          │ regen + rebuild│
└───────┬───────┘          └───────┬────────┘          └───┬────────┬───┘
        │                          │                       │        │
        │                          │        ┌──────────────▼────┐   │
        │                          │        │  web_images.py    │   │
        │                          │        │ Google CSE / DDG  │   │
        │                          │        │ real diagram search│  │
        │                          │        └─────────┬─────────┘   │
        │   InfographicContent     │  PIL.Image       │            │
        └──────────────┬───────────┴──────────────────┴────────────┘
                       ▼
              ┌──────────────────┐        ┌──────────────────┐
              │ infographic.py   │        │   utils.py       │
              │ Pillow layout    │◄───────┤ fonts · colours  │
              │ engine           │        │ env · logging    │
              └────────┬─────────┘        └──────────────────┘
                       ▼
              outputs/*.png  (300 DPI)
```

### Module responsibilities

| Module | Responsibility |
|--------|----------------|
| `app.py` | Streamlit interface: input, sidebar customisation, progress, preview, editor tabs, download. |
| `ai_content.py` | Prompt engineering, content-provider call (Eden AI free models, then Gemini), Pydantic schema + validation, one automatic repair pass on invalid JSON. |
| `image_generator.py` | Provider abstraction for FLUX.1-schnell (Hugging Face router, fal.ai, Replicate, Together AI, keyless Pollinations) with ordered failover. |
| `web_images.py` | Web image search for **real, labelled technical diagrams** (Google Programmable Search / Custom Search JSON API, with a keyless DuckDuckGo fallback) plus download, validation and attribution. |
| `infographic.py` | Style presets, theming, and the Pillow layout engine for both A4 layouts, including an automatic type-shrink-to-fit loop. |
| `editor.py` | Applies user edits to the content model and theme, resolves the illustration source, regenerates illustrations, rebuilds the artefact. |
| `utils.py` | Environment/secret loading, logging, colour maths (blending, WCAG contrast), font + emoji-font discovery, word wrapping. |

### Data flow

1. **Input** — topic text, educational level, infographic style, layout, illustration source.
2. **Content** — a content provider (Eden AI's free models first, then Gemini)
   returns JSON constrained to the `InfographicContent` schema; Pydantic
   validates it (section count, key-fact count, capped titles, hex-colour
   palette). A failed parse triggers one repair round-trip.
3. **Illustration** — for each image the source strategy is resolved
   (`auto` / `web` / `flux`). `web` searches for an existing diagram and
   downloads the first usable result (falling back to generation if the search
   fails); `flux` builds a descriptive prompt and walks the provider failover
   chain.
4. **Composition** — Pillow draws the page: header, hero, introduction, section
   cards, key-facts panel, takeaway and footer. The engine re-renders at a
   smaller type scale until the content fits the fixed canvas.
5. **Editing** — the user edits text, design or the illustration source; the
   model is re-validated and the page is re-composed.
6. **Export** — PNG written to `outputs/` and offered as a download.

---

## 4. AI models and their purpose

| Model | Role | Why this model |
|-------|------|----------------|
| **Eden AI** (free text models, e.g. `north-mini-code-1.0`) | Default provider: topic analysis and generation of all educational text as schema-constrained JSON. | OpenAI-compatible API whose free models are billed at **$0**; a fallback chain covers several free models. |
| **Google Gemini** (`gemini-3.5-flash` by default, configurable) | Fallback for the same educational text when Eden AI is unset or unavailable. | Strong instruction-following, native structured-output support, fast and inexpensive for short educational passages. |
| **FLUX.1-schnell** (`black-forest-labs/FLUX.1-schnell`) | *Generative* illustrations for the hero banner and each section. | Open-weights, few-step (1–4 step) text-to-image model that is fast and cheap enough for interactive use, and is served by several hosted inference providers. |
| **Web image search** (Google Programmable Search / keyless DuckDuckGo) | Fetches **real, labelled architecture diagrams** for technical topics (RNN, CNN, transformer, pipelines). | Diffusion models *illustrate* but do not *depict* structure: asked for "an unrolled RNN" FLUX returns a plausible abstraction, never a correct labelled schematic. Existing diagrams are accurate. |

**Illustration sources.** The app offers three modes (sidebar → *Illustration source*):

* `auto` (default) — web search when a backend is configured, otherwise FLUX.
* `web` — search the web for a real diagram; if the search fails, fall back to generation.
* `flux` — original AI-generated artwork.

**Explicit division of labour:** the language model owns every word; the image
stage owns every picture. FLUX prompts explicitly forbid text, letters, numbers
and watermarks, and all typography is drawn with Pillow using real TrueType
fonts. This eliminates the most common failure mode of "AI generated
infographics" — hallucinated or garbled text — while web diagrams (which carry
their own labels) are used only as images, never as the source of the copy.

---

## 5. Dataset sources

**No training dataset is used, and none is required.** EduGraph AI performs no
model training or fine-tuning. It is an *inference-time orchestration system*
built on pre-trained foundation models (a text LLM and an image model).

* The pedagogical content comes from the **content LLM's pre-trained knowledge**
  (Eden AI, or Google Gemini as fallback), shaped
  at request time by a prompt that encodes the audience level, the required
  section count and a strict accuracy instruction ("only state well-established
  facts; never invent statistics, dates or citations").
* The illustrations come from **FLUX.1-schnell's pre-trained weights**.
* Everything else — layout, palette, typography, section cards — is produced
  deterministically by code from the validated JSON.

Consequently there is no train/validation/test split, no data collection, and no
personal data processing. The only persisted artefacts are the generated PNGs in
`outputs/` and the local `.env` credentials.

Rendering quality is governed by (a) the prompt, (b) the schema constraints in
`ai_content.py`, and (c) the layout engine's fit-to-page loop — all deterministic
and unit-testable, unlike a learned model.

---

## 6. Licences

### Models and APIs

| Item | Licence / terms |
|------|-----------------|
| FLUX.1-schnell | **Apache-2.0** (open weights) — https://huggingface.co/black-forest-labs/FLUX.1-schnell |
| Eden AI | Proprietary model aggregator; usage governed by Eden AI's Terms of Service. Its free models are billed at $0, but each underlying model keeps its own licence (see the Eden AI model catalogue). |
| Google Gemini API | Proprietary; usage governed by the Google APIs Terms of Service and the Gemini API Additional Terms. Generated content is subject to Google's Generative AI Prohibited Use Policy. |
| Google Programmable Search (Custom Search JSON API) | Proprietary; governed by the Google APIs Terms of Service and the Custom Search quotas/limits. |
| DuckDuckGo image results (via `ddgs`) | Third-party results returned by an unofficial client; no API key. Respect DuckDuckGo's terms and the source sites' terms. |

> Generated images are produced by FLUX.1-schnell (Apache-2.0). Review your
> inference provider's own terms (Hugging Face, fal.ai, Replicate, Together AI,
> Pollinations) before commercial use, since they may add service-level
> conditions on top of the model licence.

> **Web images are third-party content.** When `IMAGE_SOURCE=web` (or `auto`
> with a backend available) the app embeds images it downloaded from the public
> web. These carry their own copyrights and are **not** covered by this
> project's licence. The app records each image's originating page URL so you
> can attribute it (see the *Image sources* panel in the Illustrations tab), and
> `GOOGLE_CSE_RIGHTS` can restrict Google results to reusable licences (e.g.
> `cc_publicdomain|cc_attribute`). Verify licensing before publishing.

### Python libraries

| Library | Licence |
|---------|---------|
| Streamlit | Apache-2.0 |
| google-genai | Apache-2.0 |
| Pillow | MIT-CMU |
| Pydantic / pydantic-core | MIT |
| python-dotenv | BSD-3-Clause |
| requests | Apache-2.0 |
| ddgs (web image search) | MIT |
| Tenacity (transitive) | Apache-2.0 |

### Fonts

The layout engine discovers fonts at runtime. The preferred fallback is
**DejaVu Sans** (Bitstream Vera / public-domain-style licence, redistributable),
which ships with matplotlib. On Windows it will use **Segoe UI** and on macOS
**Helvetica/Arial**, which carry their own OEM licences and are *not*
redistributed by this project. If you need a licence-clean, self-contained build,
drop `Inter-Regular.ttf` and `Inter-Bold.ttf` (SIL Open Font License 1.1) into
`assets/fonts/` — they take priority automatically.

---

## 7. API dependencies

| Dependency | Required? | Purpose | Where to get it |
|------------|-----------|---------|-----------------|
| `EDEN_API_KEY` | **Yes**¹ | Educational content generation (default provider, free models). OpenAI-compatible endpoint at `api.edenai.run/v3`. | https://app.edenai.run → Settings → API keys |
| `GEMINI_API_KEY` | Recommended¹ | Fallback content generation when Eden AI is unset or unavailable. | https://aistudio.google.com/app/apikey |
| `HF_TOKEN` | Optional | FLUX.1-schnell via the Hugging Face Inference Providers router (`fal-ai` / `wavespeed`). Requires PRO or pre-paid credits. | https://huggingface.co/settings/tokens |
| `FAL_KEY` | Optional | FLUX.1-schnell via fal.ai. | https://fal.ai/dashboard/keys |
| `REPLICATE_API_TOKEN` | Optional | FLUX.1-schnell via Replicate. | https://replicate.com/account/api-tokens |
| `TOGETHER_API_KEY` | Optional | FLUX.1-schnell-Free via Together AI. | https://api.together.xyz/settings/api-keys |
| *(none)* | Fallback | Keyless hosted FLUX endpoint (Pollinations). Used automatically so the app always produces real generated imagery. | — |
| `GOOGLE_CSE_API_KEY` + `GOOGLE_CSE_ID` | Optional | **Web image search** for real, labelled diagrams (technical topics). Google Programmable Search / Custom Search JSON API. | Key: https://console.cloud.google.com/apis/credentials · Engine: https://programmablesearchengine.google.com/ |
| *(none)* | Fallback | Keyless web image search via DuckDuckGo (the `ddgs` package). Used when Google CSE is not configured, so real diagrams work out of the box. | — |

¹ At least one content key is required. The app tries **Eden AI first, then
Gemini**; set both for automatic failover.

Only **one** image provider needs to be configured. Set `IMAGE_PROVIDER` to
select the primary, and `IMAGE_PROVIDER_FALLBACKS` for the failover order.
`pollinations` is always appended as a final, keyless safety net.

Illustrations come from one of two strategies, chosen by `IMAGE_SOURCE`
(`auto` | `web` | `flux`):

* **`web`** — search the web for an existing diagram matching the topic/heading
  (`web_images.py`). Backends are tried in the order in `WEB_IMAGE_BACKENDS`
  (default `google,duckduckgo`): Google Programmable Search first (needs the two
  keys above), then the keyless DuckDuckGo backend. This is the accurate choice
  for architecture/structure topics.
* **`flux`** — generate decorative art with FLUX.1-schnell (provider chain above).
* **`auto`** (default) — use web search when any backend is available, otherwise
  fall back to FLUX.

### Secrets handling

* Keys are read **only** from environment variables / `.env` (loaded by
  `utils.py`).
* `.env` is listed in `.gitignore`; only `.env.example` is committed.
* No key is ever logged, echoed to the UI, or embedded in exported artefacts.

---

## 8. Installation and execution

### Prerequisites

* Python **3.10+** (developed and tested on 3.11)
* Network access to `api.edenai.run`, `generativelanguage.googleapis.com` and one image provider
* ~500 MB free disk for dependencies

### Install

```bash
cd EduGraphAI
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Configure

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Edit `.env`:

```ini
EDEN_API_KEY=your_eden_key              # required (default content provider, free models)
EDEN_MODEL=                             # blank = north-mini-code-1.0

GEMINI_API_KEY=your_gemini_key          # fallback if Eden AI is unset/unavailable
GEMINI_MODEL=gemini-3.5-flash
# Auto-retried when the above is rate-limited (429) or unavailable. Every model
# has its own quota, and the app additionally auto-discovers any other text
# model the key can call, so a fallback usually succeeds immediately.
# GEMINI_MODEL_FALLBACKS=gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash

IMAGE_SOURCE=auto                       # auto | web | flux
IMAGE_PROVIDER=pollinations             # or huggingface | fal | replicate | together
HF_TOKEN=                               # if using the Hugging Face router
FAL_KEY=                                # if using fal.ai

# Web image search relevance guard (results below the threshold are skipped
# and fall back to FLUX, so unrelated images are never used).
WEB_IMAGE_MIN_RELEVANCE=1
WEB_IMAGE_ALLOW_PHOTOS=0

# Optional: real diagrams via Google Programmable Search.
# Leave blank to use the keyless DuckDuckGo backend instead.
GOOGLE_CSE_API_KEY=
GOOGLE_CSE_ID=
```

`IMAGE_PROVIDER` and the FLUX keys are only needed when `IMAGE_SOURCE` resolves
to `flux`; with the default `auto` the app uses web image search for diagrams.

### Run

```bash
streamlit run app.py
```

Streamlit prints a local URL (default `http://localhost:8501`). Open it, then:

1. Type a topic in the sidebar (e.g. *"How photosynthesis converts sunlight into
   chemical energy"*).
2. Choose the **educational level**, **infographic style** and **layout**
   (Portrait A4 / Landscape A4).
3. Optionally open **Advanced options** to control the number of illustrations,
   pick a provider, or change the export DPI.
4. Press **✨ Generate infographic** and watch the progress panel.
5. Use the tabs to edit **Content**, **Design** and **Illustrations**, then
   download the PNG from the **Export** tab.

### Headless end-to-end check

```bash
python smoke_test.py 4      # 4 section illustrations (+ hero)
```

It runs the content LLM (Eden AI → Gemini) → FLUX → both layouts → editor
round-trip and writes `outputs/smoke-*.png`.

---

## 9. Hosting requirements

The app is a normal Streamlit process; it needs no database and no GPU.

| Resource | Minimum | Notes |
|----------|---------|-------|
| CPU | 1 vCPU | Pillow composition is CPU-only. |
| RAM | 512 MB | Peak usage during a 300 DPI render is ~250 MB. |
| Disk | 1 GB | Dependencies plus generated PNGs (~2–6 MB each). |
| Egress | Outbound HTTPS | Eden AI / Gemini + image provider. |

**Streamlit Community Cloud:** push the repo, then open the app and go to
**Manage app → Settings → Secrets**. Paste the same keys from your local `.env`
in TOML form and save (the app reads them via `st.secrets`, so no `.env` file is
needed on the cloud host):

```toml
EDEN_API_KEY = "sk-eden-live-..."
EDEN_MODEL = ""                     # blank = default free model
GEMINI_API_KEY = "AQ...."
GEMINI_MODEL = "gemini-3.5-flash"
IMAGE_PROVIDER = "huggingface"
HF_TOKEN = "hf_..."
HF_IMAGE_ROUTE = "fal-ai/fal-ai/flux/schnell"
IMAGE_SOURCE = "auto"
WEB_IMAGE_BACKENDS = "duckduckgo"
```

Set the entry point to `app.py`. The included `.gitignore` prevents accidental
secret commits — never commit `.env` or `secrets.toml`.

**Docker (sketch):**

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Pass secrets as environment variables (`-e EDEN_API_KEY=... -e GEMINI_API_KEY=...`)
rather than baking them into the image.

---

## 10. Limitations and future scope

### Known limitations

1. **No factual verification.** The content LLM is instructed to avoid invented
   facts, but the output is not checked against any knowledge base. A human
   should review content before classroom use.
2. **Keyless image tier is slow.** The fallback provider throttles anonymous
   traffic to roughly one image per 45 seconds, so a five-illustration run can
   take several minutes. A keyed provider removes this bottleneck.
3. **Provider availability varies.** HF Inference Providers require PRO or
   credits for FLUX.1-schnell; models get deprecated on the free tier. The
   failover chain mitigates but does not eliminate this.
4. **Layout is fixed-form.** Two A4 templates, portrait and landscape. Very long
   section bodies trigger automatic type shrinking rather than pagination.
5. **No caching.** Identical topics re-query the content LLM and re-generate art.
6. **English-first.** Prompts and fonts are optimised for Latin scripts; full
   RTL/CJK typography is not handled.
7. **Web diagrams are third-party content.** Diffusion models are not
   diagram-exact, so technical structure is sourced via web image search
   (`IMAGE_SOURCE=web`) — accurate but licence-encumbered: review each source
   before commercial reuse. FLUX output, by contrast, remains decorative and is
   not guaranteed to depict the section accurately.

### Future scope

* **Fact-checking pass** — second content-LLM call that verifies each claim and
  flags or rewrites unsupported statements.
* **Coverage map** — render the `suggested_palette` from the content LLM as an
  accent scheme so the palette adapts to the topic rather than the preset.
* **More templates** — comparison charts, timelines, process flows and
  two-column scientific layouts.
* **Localisation** — RTL and CJK fonts plus locale-aware prompts.
* **Caching layer** — hash topic + level + style and reuse content and art.
* **Vector export** — emit SVG/PDF in addition to PNG.
* **Interactive editing** — drag-and-drop section reordering and per-card image
  cropping in the browser.
* **Batch mode** — generate a whole unit of infographics from a syllabus.
* **Background rendering** — move generation to a worker queue so the UI returns
  immediately.

---

## 11. Project layout

```
EduGraphAI/
├── app.py                 # Streamlit application
├── ai_content.py          # content generation (Eden AI / Gemini) + Pydantic schema
├── image_generator.py     # FLUX.1-schnell providers + failover
├── web_images.py          # web image search (Google CSE / DuckDuckGo)
├── infographic.py         # Pillow layout engine + themes
├── editor.py              # post-processing editor logic
├── utils.py               # env, logging, colours, fonts, text
├── smoke_test.py          # headless end-to-end check
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── assets/fonts/          # optional bundled fonts (auto-detected)
└── outputs/               # generated PNGs
```

---

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `No content provider is configured` | Neither `EDEN_API_KEY` nor `GEMINI_API_KEY` is set. | Set `EDEN_API_KEY` (free Eden AI models) and/or `GEMINI_API_KEY`. |
| `401` / `Unauthorized` (Eden AI) | Eden key missing, revoked or mistyped. | Re-copy `EDEN_API_KEY` from app.edenai.run → Settings → API keys. |
| `429 ... rate limiting` (Eden AI) | The selected free model is throttled at its upstream provider. | The app auto-retries other free models; or set `EDEN_MODEL` to another free model. |
| `404 NOT_FOUND ... no longer available to new users` | The configured Gemini model was retired. | Set `GEMINI_MODEL` to a model from your `models.list` (the app defaults to `gemini-3.5-flash`). |
| `429 RESOURCE_EXHAUSTED ... quota exceeded` | The free-tier daily request limit for that model is used up. | The app auto-retries the `GEMINI_MODEL_FALLBACKS` models (separate per-model quotas). If all are exhausted, wait for the reset, point `GEMINI_MODEL` at another model, or enable billing. |
| `HTTP 402 ... Purchase pre-paid credits` | Hugging Face account has no Inference Provider credits. | Add credits/PRO, or set `IMAGE_PROVIDER=fal` / `replicate` / `together`, or rely on the keyless fallback. |
| Illustrations take ~45 s each | Anonymous fallback tier is rate-limited. | Expected; use a keyed provider or fewer illustrations. |
| `All image providers failed` | Network issue or every provider unavailable. | The infographic still renders without images; press **Regenerate illustrations** to retry. |
| Diagrams look like random AI art | `IMAGE_SOURCE` is `flux`, or no web backend is available. | Set `IMAGE_SOURCE=web` (or `auto`), and install `ddgs` (`pip install ddgs`) or configure `GOOGLE_CSE_API_KEY` + `GOOGLE_CSE_ID`. |
| `No web image backend available` | Neither Google CSE keys nor the `ddgs` package are present. | `pip install -r requirements.txt` (installs `ddgs`), or add the Google CSE keys. |
| `Google CSE ... HTTP 403` | The Custom Search API is not enabled, the key is wrong, or the engine is not set to search the whole web. | Enable *Custom Search API* in Google Cloud Console and set the engine to search the entire web. |
| Web diagrams are irrelevant | The heading + "diagram" query was ambiguous. | Results are now relevance-gated; raise `WEB_IMAGE_MIN_RELEVANCE` (e.g. 2-3), or force `IMAGE_SOURCE=flux` for that topic. |
| Photos instead of diagrams | A scenic/stock photo matched the query. | Already rejected by the built-in photo heuristic; set `WEB_IMAGE_ALLOW_PHOTOS=0` (default) to keep it on. |
| Can I reuse a web diagram commercially? | Web images are third-party content. | Filter to reusable licences with `GOOGLE_CSE_RIGHTS=cc_publicdomain\|cc_attribute` and verify each source. |
