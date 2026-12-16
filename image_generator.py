"""AI illustration generation with FLUX.1-schnell.

FLUX.1-schnell is an open-weights text-to-image model. EduGraph AI never runs
the weights locally; instead it calls a **hosted inference provider** through a
small pluggable provider layer:

===============  ================================================================
Provider          Notes
===============  ================================================================
``huggingface``   HF Inference Providers router (FLUX.1-schnell is routed to
                  ``fal-ai`` / ``wavespeed``; needs PRO or pre-paid credits).
``fal``           fal.ai ``fal-ai/flux/schnell`` synchronous REST endpoint.
``replicate``     Replicate ``black-forest-labs/flux-schnell`` predictions API.
``together``      Together AI ``black-forest-labs/FLUX.1-schnell-Free``.
``pollinations``  Keyless hosted FLUX endpoint, used as an automatic last-resort
                  fallback so the app still produces *real* generated imagery
                  when no keyed provider is configured or available.
===============  ================================================================

Every provider returns a PIL ``Image``. Failures are collected and surfaced as a
single :class:`ImageGenerationError` so the UI can show a clear message and
offer a retry. No stock images or static placeholders are ever substituted.
"""

# EduGraph AI | image_generator.py - generates decorative illustrations with FLUX.1-schnell.
# Flow: build prompt -> walk the provider failover chain (huggingface/fal/replicate/together/pollinations) -> return a PIL image.

from __future__ import annotations

import base64
import io
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import requests
from PIL import Image

from utils import (
    EduGraphError,
    get_env,
    get_logger,
    get_secret,
)

logger = get_logger(__name__)

DEFAULT_TIMEOUT = int(get_env("IMAGE_TIMEOUT", "120") or 120)
_MIN_SIDE, _MAX_SIDE = 256, 1536

#: Suffix appended to every illustration prompt. Image models are unreliable at
#: rendering words, so text is explicitly forbidden - all educational copy is
#: drawn later with Pillow (see :mod:`infographic`).
NEGATIVE_TEXT_SUFFIX = (
    "flat vector educational illustration, clean uncluttered background, generous negative "
    "space, modern editorial style, vibrant but harmonious colours, crisp shapes, soft shading. "
    "Absolutely no text, no words, no letters, no numbers, no captions, no labels, "
    "no watermark, no signature, no logo."
)


class ImageGenerationError(EduGraphError):
    """Raised when no configured provider could generate an image."""


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class GeneratedImage:
    """An illustration returned by a provider."""

    image: Image.Image
    provider: str
    prompt: str
    seed: Optional[int] = None


@dataclass
class ProviderStatus:
    """Human-readable availability of one provider, for the UI."""

    name: str
    available: bool
    detail: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalise_side(value: int) -> int:
    """Round a requested side length to the nearest multiple of 8 within bounds."""
    value = max(_MIN_SIDE, min(_MAX_SIDE, int(value)))
    return int(round(value / 8.0) * 8)


_THROTTLE_LOCK = threading.Lock()
_LAST_CALL: Dict[str, float] = {}


def _throttle(name: str, min_interval: float) -> None:
    """Block until at least ``min_interval`` seconds have passed since the last
    call to provider ``name``. Keyless providers enforce strict rate limits, so
    spacing requests out is cheaper than being rejected."""
    if min_interval <= 0:
        return
    with _THROTTLE_LOCK:
        wait = min_interval - (time.time() - _LAST_CALL.get(name, 0.0))
        if wait > 0:
            logger.info("Rate-limit pacing: waiting %.0fs before calling %s.", wait, name)
            time.sleep(wait)
        _LAST_CALL[name] = time.time()


def _retry_after_seconds(response: requests.Response, default: float) -> float:
    """Extract a retry delay from a provider's 402/429/503 response."""
    header = response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    match = re.search(r"retry after\s+(\d+)\s*s", response.text or "", flags=re.IGNORECASE)
    if match:
        return float(match.group(1)) + 2.0
    return default


def _image_from_response(response: requests.Response) -> Image.Image:
    """Turn an HTTP response into a PIL image (raw bytes or base64/url JSON)."""
    content_type = (response.headers.get("content-type") or "").lower()
    if content_type.startswith("image/"):
        return Image.open(io.BytesIO(response.content)).convert("RGB")

    try:
        payload = response.json()
    except ValueError as exc:  # not JSON and not an image
        raise ImageGenerationError(
            f"Provider returned an unexpected response (content-type={content_type!r})."
        ) from exc

    # Providers disagree on where they put the result; probe the common shapes.
    candidate = None
    for key in ("image", "b64_json", "image_url", "url"):
        if isinstance(payload.get(key), str):
            candidate = payload[key]
            break
    if candidate is None and isinstance(payload.get("data"), list) and payload["data"]:
        item = payload["data"][0]
        candidate = item.get("b64_json") or item.get("url") if isinstance(item, dict) else None
    if candidate is None and isinstance(payload.get("images"), list) and payload["images"]:
        item = payload["images"][0]
        candidate = item.get("url") if isinstance(item, dict) else item

    if candidate is None:
        raise ImageGenerationError(f"Provider response contained no image: {str(payload)[:300]}")

    if candidate.startswith("http"):
        download = requests.get(candidate, timeout=DEFAULT_TIMEOUT)
        download.raise_for_status()
        return Image.open(io.BytesIO(download.content)).convert("RGB")

    return Image.open(io.BytesIO(base64.b64decode(candidate))).convert("RGB")


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------


class BaseProvider(ABC):
    """Common behaviour for all hosted image providers."""

    name: str = "base"

    def __init__(self) -> None:
        self.timeout = DEFAULT_TIMEOUT

    @abstractmethod
    def available(self) -> bool:
        """True when the provider is configured (usually: key present)."""

    @abstractmethod
    def _request(self, prompt: str, width: int, height: int, seed: Optional[int]) -> Image.Image:
        """Perform a single generation request and return a PIL image."""

    def status(self) -> ProviderStatus:
        return ProviderStatus(self.name, self.available(), "")

    def generate(self, prompt: str, width: int, height: int, seed: Optional[int] = None) -> Image.Image:
        """Generate with up to two attempts, retrying transient transport errors."""
        last_error: Optional[Exception] = None
        for attempt in range(2):
            try:
                return self._request(prompt, width, height, seed)
            except Exception as exc:  # noqa: BLE001 - providers raise many types
                last_error = exc
                if attempt == 0:
                    logger.warning("%s attempt %d failed (%s); retrying.", self.name, attempt + 1, exc)
                    time.sleep(1.5)
        raise ImageGenerationError(f"{self.name}: {last_error}") from last_error


class HuggingFaceProvider(BaseProvider):
    """FLUX.1-schnell through the Hugging Face Inference Providers router."""

    name = "huggingface"

    def __init__(self) -> None:
        super().__init__()
        self.token = get_secret(("HF_TOKEN", "HUGGINGFACE_API_KEY", "HUGGINGFACEHUB_API_TOKEN"))
        route = get_env("HF_IMAGE_ROUTE", "fal-ai/fal-ai/flux/schnell")
        self.route = (route or "").strip("/")
        self.url = f"https://router.huggingface.co/{self.route}"

    def available(self) -> bool:
        return bool(self.token)

    def status(self) -> ProviderStatus:
        if not self.token:
            return ProviderStatus(self.name, False, "HF_TOKEN not set")
        return ProviderStatus(self.name, True, f"{self.route} (needs Inference Provider credits)")

    def _request(self, prompt: str, width: int, height: int, seed: Optional[int]) -> Image.Image:
        payload: Dict[str, object] = {
            "prompt": prompt,
            "image_size": {"width": width, "height": height},
            "num_inference_steps": 4,  # schnell is designed for 1-4 steps
            "num_images": 1,
            "enable_safety_checker": False,
        }
        if seed is not None:
            payload["seed"] = seed
        response = requests.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "image/png, application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise ImageGenerationError(f"HTTP {response.status_code}: {response.text[:200]}")
        return _image_from_response(response)


class FalProvider(BaseProvider):
    """fal.ai synchronous REST endpoint for ``fal-ai/flux/schnell``."""

    name = "fal"

    def __init__(self) -> None:
        super().__init__()
        self.key = get_secret(("FAL_KEY", "FAL_API_KEY"))
        self.url = get_env("FAL_IMAGE_URL", "https://fal.run/fal-ai/flux/schnell")

    def available(self) -> bool:
        return bool(self.key)

    def status(self) -> ProviderStatus:
        return ProviderStatus(self.name, bool(self.key), "fal-ai/flux/schnell")

    def _request(self, prompt: str, width: int, height: int, seed: Optional[int]) -> Image.Image:
        payload: Dict[str, object] = {
            "prompt": prompt,
            "image_size": {"width": width, "height": height},
            "num_inference_steps": 4,
            "num_images": 1,
            "output_format": "png",
        }
        if seed is not None:
            payload["seed"] = seed
        response = requests.post(
            self.url,
            headers={"Authorization": f"Key {self.key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise ImageGenerationError(f"HTTP {response.status_code}: {response.text[:200]}")
        return _image_from_response(response)


class ReplicateProvider(BaseProvider):
    """Replicate predictions API for ``black-forest-labs/flux-schnell``."""

    name = "replicate"

    def __init__(self) -> None:
        super().__init__()
        self.token = get_secret(("REPLICATE_API_TOKEN", "REPLICATE_API_KEY"))
        self.model = get_env("REPLICATE_IMAGE_MODEL", "black-forest-labs/flux-schnell")

    def available(self) -> bool:
        return bool(self.token)

    def status(self) -> ProviderStatus:
        return ProviderStatus(self.name, bool(self.token), self.model)

    def _request(self, prompt: str, width: int, height: int, seed: Optional[int]) -> Image.Image:
        headers = {"Authorization": f"Bearer {self.token}", "Prefer": "wait"}
        body: Dict[str, object] = {
            "input": {
                "prompt": prompt,
                "num_inference_steps": 4,
                "output_format": "png",
                "aspect_ratio": "1:1" if abs(width - height) <= 16 else ("16:9" if width > height else "9:16"),
            }
        }
        if seed is not None:
            body["input"]["seed"] = seed  # type: ignore[index]
        response = requests.post(
            f"https://api.replicate.com/v1/models/{self.model}/predictions",
            headers=headers,
            json=body,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise ImageGenerationError(f"HTTP {response.status_code}: {response.text[:200]}")
        prediction = response.json()

        # `Prefer: wait` returns a finished prediction; otherwise poll politely.
        deadline = time.time() + self.timeout
        while prediction.get("status") not in {"succeeded", "failed", "canceled"}:
            if time.time() > deadline:
                raise ImageGenerationError("Timed out waiting for Replicate prediction.")
            time.sleep(2)
            poll = requests.get(
                prediction["urls"]["get"], headers={"Authorization": f"Bearer {self.token}"}, timeout=30
            )
            poll.raise_for_status()
            prediction = poll.json()

        if prediction.get("status") != "succeeded":
            raise ImageGenerationError(f"Replicate prediction {prediction.get('status')}: {prediction.get('error')}")

        output = prediction.get("output")
        url = output[0] if isinstance(output, list) and output else output
        if not isinstance(url, str):
            raise ImageGenerationError("Replicate returned no image URL.")
        download = requests.get(url, timeout=self.timeout)
        download.raise_for_status()
        return Image.open(io.BytesIO(download.content)).convert("RGB")


class TogetherProvider(BaseProvider):
    """Together AI images API for ``black-forest-labs/FLUX.1-schnell-Free``."""

    name = "together"

    def __init__(self) -> None:
        super().__init__()
        self.key = get_secret(("TOGETHER_API_KEY", "TOGETHER_KEY"))
        self.model = get_env("TOGETHER_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell-Free")

    def available(self) -> bool:
        return bool(self.key)

    def status(self) -> ProviderStatus:
        return ProviderStatus(self.name, bool(self.key), self.model)

    def _request(self, prompt: str, width: int, height: int, seed: Optional[int]) -> Image.Image:
        payload: Dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "width": width,
            "height": height,
            "steps": 4,
            "n": 1,
            "response_format": "b64_json",
        }
        if seed is not None:
            payload["seed"] = seed
        response = requests.post(
            "https://api.together.xyz/v1/images/generations",
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            raise ImageGenerationError(f"HTTP {response.status_code}: {response.text[:200]}")
        return _image_from_response(response)


class PollinationsProvider(BaseProvider):
    """Keyless hosted FLUX endpoint, used as an automatic fallback.

    The anonymous tier is throttled per network, so this provider paces its
    requests and honours the provider's own "retry after Ns" hints instead of
    hammering the endpoint.
    """

    name = "pollinations"

    def __init__(self) -> None:
        super().__init__()
        self.model = get_env("POLLINATIONS_MODEL", "flux")
        self.base_url = get_env("POLLINATIONS_BASE_URL", "https://image.pollinations.ai/prompt/")
        # The anonymous tier allows ~1 image every 45s per network; pace a little
        # above that so requests are not rejected in the first place.
        self.min_interval = float(get_env("POLLINATIONS_MIN_INTERVAL", "50") or 50)
        self.max_attempts = int(get_env("POLLINATIONS_MAX_ATTEMPTS", "6") or 6)

    def available(self) -> bool:
        return True

    def status(self) -> ProviderStatus:
        return ProviderStatus(
            self.name, True, f"keyless hosted FLUX ({self.model}); anonymous tier is rate-limited"
        )

    def generate(self, prompt: str, width: int, height: int, seed: Optional[int] = None) -> Image.Image:
        """Generate with pacing + adaptive backoff (overrides the base retry loop)."""
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_attempts + 1):
            _throttle(self.name, self.min_interval)
            try:
                return self._request(prompt, width, height, seed)
            except _RateLimited as limited:
                last_error = limited
                delay = max(limited.delay, self.min_interval)
                logger.warning("pollinations rate-limited (attempt %d/%d); waiting %.0fs.", attempt, self.max_attempts, delay)
                time.sleep(delay)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning("pollinations attempt %d/%d failed: %s", attempt, self.max_attempts, exc)
                time.sleep(min(10.0, 2.0 * attempt))
        raise ImageGenerationError(f"pollinations: {last_error}") from last_error

    def _request(self, prompt: str, width: int, height: int, seed: Optional[int]) -> Image.Image:
        import urllib.parse

        query = {
            "width": width,
            "height": height,
            "model": self.model,
            "nologo": "true",
            "safe": "false",
            "referrer": "edugraph-ai",
        }
        if seed is not None:
            query["seed"] = seed
        url = self.base_url + urllib.parse.quote(prompt, safe="")
        response = requests.get(url, params=query, timeout=self.timeout)
        if response.status_code >= 400:
            message = f"HTTP {response.status_code}: {response.text[:200]}"
            if response.status_code in (402, 429, 503):
                raise _RateLimited(message, _retry_after_seconds(response, default=45.0))
            raise ImageGenerationError(message)
        return _image_from_response(response)


class _RateLimited(ImageGenerationError):
    """Internal signal that a provider asked us to back off."""

    def __init__(self, message: str, delay: float) -> None:
        super().__init__(message)
        self.delay = delay


#: Registry of every known provider, keyed by its configuration name.
PROVIDERS: Dict[str, type[BaseProvider]] = {
    "huggingface": HuggingFaceProvider,
    "fal": FalProvider,
    "replicate": ReplicateProvider,
    "together": TogetherProvider,
    "pollinations": PollinationsProvider,
}


def provider_statuses() -> List[ProviderStatus]:
    """Return availability information for every known provider (for the UI)."""
    return [cls().status() for cls in PROVIDERS.values()]


def _build_chain(preferred: Optional[str] = None) -> List[BaseProvider]:
    """Return the ordered list of providers to try."""
    primary = (preferred or get_env("IMAGE_PROVIDER", "huggingface") or "huggingface").lower()
    fallbacks = [
        name.strip().lower()
        for name in (get_env("IMAGE_PROVIDER_FALLBACKS", "pollinations") or "").split(",")
        if name.strip()
    ] + ["pollinations"]  # keyless real generation is always the final safety net

    order: List[str] = []
    for name in [primary, *fallbacks]:
        if name in PROVIDERS and name not in order:
            order.append(name)

    return [PROVIDERS[name]() for name in order]


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def build_illustration_prompt(
    topic: str,
    section_heading: str,
    section_body: str,
    style: str,
    base_prompt: str = "",
) -> str:
    """Compose a descriptive illustration prompt for one section.

    The AI content layer may already supply a tailored ``base_prompt``; if so we
    enrich it with the style and the text-suppression suffix.
    """
    subject = (base_prompt or "").strip()
    if not subject:
        subject = (
            f"An educational illustration about '{section_heading}' as part of a lesson on "
            f"'{topic}'. Concept summary: {section_body[:180]}."
        )
    return f"{subject} Visual style: {style}. {NEGATIVE_TEXT_SUFFIX}"


def build_hero_prompt(topic: str, title: str, style: str) -> str:
    """Compose the prompt for the wide hero/banner illustration."""
    return (
        f"A wide banner illustration for an educational infographic titled '{title}' about '{topic}'. "
        f"Depict a rich symbolic scene capturing the whole topic. Visual style: {style}. "
        f"{NEGATIVE_TEXT_SUFFIX}"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_illustration(
    prompt: str,
    width: int = 768,
    height: int = 768,
    seed: Optional[int] = None,
    provider: Optional[str] = None,
) -> GeneratedImage:
    """Generate one illustration, trying providers in order until one succeeds.

    Raises
    ------
    ImageGenerationError
        When prompt is empty or every candidate provider failed. The message
        aggregates the per-provider errors so the UI can explain what happened.
    """
    if not (prompt or "").strip():
        raise ImageGenerationError("Cannot generate an illustration from an empty prompt.")

    width, height = _normalise_side(width), _normalise_side(height)
    chain = _build_chain(provider)
    errors: List[str] = []

    for candidate in chain:
        if not candidate.available():
            errors.append(f"{candidate.name}: not configured")
            continue
        try:
            image = candidate.generate(prompt, width, height, seed)
            logger.info("Illustration generated with '%s' (%dx%d).", candidate.name, width, height)
            return GeneratedImage(image=image, provider=candidate.name, prompt=prompt, seed=seed)
        except Exception as exc:  # noqa: BLE001 - failover is the whole point
            logger.warning("Provider '%s' failed: %s", candidate.name, exc)
            errors.append(f"{candidate.name}: {exc}")

    raise ImageGenerationError(
        "All image providers failed. Tried -> " + " | ".join(errors)
    )


def generate_illustrations(
    prompts: Sequence[str],
    width: int = 768,
    height: int = 768,
    base_seed: Optional[int] = None,
    provider: Optional[str] = None,
    progress_callback=None,
) -> List[Optional[GeneratedImage]]:
    """Generate several illustrations, returning ``None`` for any that fail.

    Partial failure is tolerated: the infographic still renders (without that
    illustration) instead of the whole workflow collapsing.
    """
    results: List[Optional[GeneratedImage]] = []
    for index, prompt in enumerate(prompts):
        seed = None if base_seed is None else base_seed + index
        try:
            results.append(generate_illustration(prompt, width, height, seed=seed, provider=provider))
        except ImageGenerationError as exc:
            logger.warning("Illustration %d/%d failed: %s", index + 1, len(prompts), exc)
            results.append(None)
        if progress_callback:
            progress_callback(index + 1, len(prompts))
    return results


def providers_available() -> bool:
    """True when at least one provider can currently serve a request."""
    return any(provider.available() for provider in _build_chain())
