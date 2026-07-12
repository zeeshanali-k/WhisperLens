"""VLM integration for scene summarization and styled caption generation.

Supports two backends, selected via the ``VLM_PROVIDER`` environment variable:
- ``fireworks``: Fireworks AI OpenAI-compatible chat completions API.
- ``ollama``: local Ollama ``/api/chat`` endpoint.

Environment variables (best kept in a ``.env`` file):
    VLM_PROVIDER=fireworks|ollama
    FIREWORKS_API_KEY
    FIREWORKS_BASE_URL=https://api.fireworks.ai/inference/v1
    FIREWORKS_MODEL=accounts/fireworks/models/gemma3-4b-it
    OLLAMA_BASE_URL=http://localhost:11434
    OLLAMA_MODEL=llava
    VLM_MAX_IMAGE_SIZE=512
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from PIL import Image

# Load environment variables from .env before reading them.
load_dotenv()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_MAX_IMAGE_SIZE = int(os.getenv("VLM_MAX_IMAGE_SIZE", "512"))

FIREWORKS_BASE_URL = os.getenv(
    "FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1"
)
FIREWORKS_API_KEY = os.getenv("FIREWORKS_API_KEY", "")
FIREWORKS_MODEL = os.getenv(
    "FIREWORKS_MODEL", "accounts/fireworks/models/gemma3-4b-it"
)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3-vl:8b")
OLLAMA_REQUEST_TIMEOUT = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "600"))

STYLE_DESCRIPTIONS = {
    "formal": "Professional, objective, factual tone.",
    "sarcastic": "Dry, ironic, lightly mocking.",
    "humorous_tech": "Funny, with technology or programming references.",
    "humorous_non_tech": "Funny, everyday humour with no technical jargon.",
}
#(1-3 sentences) but
SCENE_SUMMARY_SYSTEM_PROMPT = (
    "You are a video scene understanding assistant. Summarize the following "
    "video scene based on the provided frames and audio transcription. Be concise "
    "and include key visual details, actions, setting, people, "
    "objects, and any relevant audio context. If the transcription is empty, "
    "describe only what is visible."
)

SCENE_AUDIO_CONTEXT_PROMPT = (
    "The audio transcription is split into timestamped utterances. "
    "Utterances at different times may be spoken by different people. "
    "Use the timestamps to understand the flow of dialogue, but do not assume "
    "all utterances are from the same speaker."
)

CAPTION_SYSTEM_PROMPT = (
    "You are a creative video captioning assistant. You are given a sequence of scene "
    "summaries from ONE video. Write ONE single caption for the ENTIRE video in each "
    "requested style. Do NOT describe individual scenes. Synthesize all scenes into a "
    "coherent caption that captures the overall video. "
    "Each caption should accurately reflect the full video content and match the requested "
    "tone. Keep captions concise (1-3 sentences). "
    "CRITICAL: Return ONLY a single-line JSON object. "
    "No markdown, no code fences, no explanations, no commentary, no bullet points, "
    "no preamble, no text before or after the JSON. "
    "The JSON object must map each style name to its caption string. "
    'Example format: {"formal": "...", "sarcastic": "...", "humorous_tech": "...", "humorous_non_tech": "..."}'
)

CAPTION_USER_PROMPT_SUFFIX = (
    "\n\nIMPORTANT: Your entire response must be valid JSON only. "
    "Do not output anything except the JSON object."
)


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def encode_image(image_path: str, max_size: int = DEFAULT_MAX_IMAGE_SIZE) -> str:
    """Resize an image and return it as a base64-encoded JPEG string."""
    img = Image.open(image_path)
    img = img.convert("RGB")

    # Resize so the longest edge is at most max_size pixels.
    width, height = img.size
    if max(width, height) > max_size:
        ratio = max_size / max(width, height)
        new_size = (int(width * ratio), int(height * ratio))
        img = img.resize(new_size, Image.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# VLM client abstraction
# ---------------------------------------------------------------------------

class BaseVLMClient(ABC):
    """Abstract interface for a vision-language model chat client."""

    @abstractmethod
    def chat(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat request and return the model's text response."""
        ...


class FireworksVLMClient(BaseVLMClient):
    """Fireworks AI backend using the OpenAI-compatible chat completions API."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None, model: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for the Fireworks backend. "
                "Install it with: pip install openai"
            ) from exc

        self._client = OpenAI(
            api_key=api_key or FIREWORKS_API_KEY,
            base_url=base_url or FIREWORKS_BASE_URL,
        )
        self._model = model or FIREWORKS_MODEL

    def chat(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        images = images or []
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for b64 in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            max_tokens=max_tokens or 500,
            temperature=0.3,
        )
        return response.choices[0].message.content or ""


class OllamaVLMClient(BaseVLMClient):
    """Local Ollama backend using the /api/chat endpoint."""

    def __init__(self, base_url: str | None = None, model: str | None = None):
        self._base_url = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self._model = model or OLLAMA_MODEL

    def chat(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        images = images or []
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text, "images": images},
            ],
            "stream": False,
            "options": {
                "num_predict": max_tokens or 500,
                "temperature": 0.3,
            },
        }
        response = requests.post(
            f"{self._base_url}/api/chat",
            json=payload,
            timeout=OLLAMA_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "")


def create_vlm_client(
    provider: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> BaseVLMClient:
    """Factory that returns the configured VLM client."""
    provider = (provider or os.getenv("VLM_PROVIDER", "ollama")).lower()

    if provider == "fireworks":
        return FireworksVLMClient(api_key=api_key, base_url=base_url, model=model)
    if provider == "ollama":
        return OllamaVLMClient(base_url=base_url, model=model)

    raise ValueError(f"Unsupported VLM_PROVIDER: {provider}. Use 'fireworks' or 'ollama'.")


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _format_timestamp(seconds: float | None) -> str:
    """Format seconds as MM:SS.mmm or HH:MM:SS.mmm."""
    if seconds is None:
        return "??:??"
    seconds = max(0.0, float(seconds))
    millis = int((seconds % 1) * 1000)
    total_seconds = int(seconds)
    hrs = total_seconds // 3600
    mins = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}.{millis:03d}"
    return f"{mins:02d}:{secs:02d}.{millis:03d}"


def _format_transcription(scene: dict[str, Any]) -> str:
    """Return a VLM-friendly transcript representation for a scene.

    Prefer the structured ``transcription_segments`` list so the VLM can see
    timestamped utterances. Fall back to the flat ``transcription`` string for
    backward compatibility with older scenes_data.json files.
    """
    segments = scene.get("transcription_segments") or []
    if segments:
        lines = []
        for segment in segments:
            text = segment.get("text", "").strip()
            if not text:
                continue
            start = segment.get("start")
            end = segment.get("end")
            lines.append(f"[{_format_timestamp(start)} - {_format_timestamp(end)}] {text}")
        if lines:
            return "\n".join(lines)

    transcript = scene.get("transcription", "").strip()
    if transcript:
        return transcript
    return "[No audio transcription available for this scene.]"


def build_scene_summary_prompt(scene: dict[str, Any]) -> str:
    """Build the user-text portion of a per-scene summary request."""
    start = scene.get("start_timecode", "")
    end = scene.get("end_timecode", "")
    transcript = _format_transcription(scene)
    has_segments = bool(scene.get("transcription_segments"))

    prompt = f"Scene time: {start} - {end}\n"
    if has_segments:
        prompt += f"Audio transcription (timestamped utterances):\n{transcript}\n\n"
    else:
        prompt += f"Audio transcription: {transcript}\n\n"
    prompt += (
        f"{SCENE_AUDIO_CONTEXT_PROMPT}\n\n"
        "Provide a concise summary of this scene."
    )
    return prompt


def build_caption_prompt(scene_summaries: list[str], styles: list[str]) -> str:
    """Build the user-text portion of the final styled-caption request."""
    summaries_text = "\n".join(
        f"{i + 1}. {summary}" for i, summary in enumerate(scene_summaries)
    )

    style_lines = []
    for style in styles:
        desc = STYLE_DESCRIPTIONS.get(style, "")
        style_lines.append(f'- "{style}" ({desc})' if desc else f'- "{style}"')
    style_lines_text = "\n".join(style_lines)

    return (
        "Below are summaries of all scenes from a single video. "
        "Write ONE caption for the WHOLE video in each requested style. "
        "Do NOT list or describe individual scenes. Synthesize everything into a single, "
        "coherent caption per style that represents the overall video.\n\n"
        "Scene summaries:\n"
        f"{summaries_text}\n\n"
        "Requested styles (one caption per style for the entire video):\n"
        f"{style_lines_text}\n\n"
        "Return ONLY a JSON object like:\n"
        '{"formal": "...", "sarcastic": "...", "humorous_tech": "...", "humorous_non_tech": "..."}\n'
        "Every requested style must be a top-level key. No extra text."
        f"{CAPTION_USER_PROMPT_SUFFIX}"
    )


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

def extract_json_object(text: str) -> str:
    """Return the first balanced JSON object found in the text."""
    # Strip common markdown fences.
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text.strip())

    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response.")

    depth = 0
    for i, char in enumerate(text[start:], start=start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ValueError("Unbalanced JSON object in response.")


def _extract_style_values_regex(text: str, styles: list[str]) -> dict[str, str]:
    """Best-effort regex extraction of style captions from a malformed response."""
    result: dict[str, str] = {}
    for style in styles:
        # Match "style": "..." allowing the value to span multiple lines.
        pattern = rf'"{re.escape(style)}"\s*:\s*"(.*?)"(?:\s*,|\s*}}|\Z)'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            value = match.group(1).replace('\\"', '"').replace('\\\\', '\\')
            value = re.sub(r"\s+", " ", value).strip()
            if value:
                result[style] = value
    return result


def _repair_truncated_json(text: str) -> str | None:
    """Try to repair a JSON object that was cut off mid-value.

    Returns a repaired JSON string, or None if no repair is possible.
    """
    # Strip trailing noise and find the last complete key:value pair.
    text = text.strip().rstrip(",")
    # If the text ends inside a string value, try to close it and the object.
    # Heuristic: remove any trailing incomplete string content after the last
    # fully closed quoted value.
    repaired = re.sub(r'"[^"]*$', '"}', text)
    if repaired != text:
        return repaired
    # If the text ends with an open brace and some keys, just close it.
    if text.endswith('{"') or re.search(r':\s*"[^"]*$', text):
        return text + '"}'
    return None


def parse_caption_response(text: str, styles: list[str]) -> dict[str, str]:
    """Parse the VLM response into a {style: caption} dict."""
    text = text.strip()
    if not text:
        raise ValueError("VLM returned an empty response.")

    captions: dict[str, Any] | None = None
    parse_error: Exception | None = None

    # Normalize the response to improve parsing robustness.
    normalized = re.sub(r"\n\s*", " ", text)

    # 1. Try the standard balanced JSON extractor.
    try:
        json_str = extract_json_object(normalized)
        captions = json.loads(json_str)
    except (ValueError, json.JSONDecodeError) as exc:
        parse_error = exc

    # 2. If that failed, try to repair truncated JSON.
    if captions is None:
        repaired = _repair_truncated_json(normalized)
        if repaired:
            try:
                captions = json.loads(repaired)
            except json.JSONDecodeError:
                pass

    # 3. Last resort: regex extraction of whatever style values are present.
    if captions is None:
        regex_captions = _extract_style_values_regex(normalized, styles)
        if regex_captions:
            print(
                f"Warning: VLM response was not valid JSON; extracted {len(regex_captions)}/{len(styles)} "
                "style captions with regex."
            )
            captions = regex_captions

    if captions is None:
        raise ValueError(
            f"Could not parse caption JSON: {parse_error}\nResponse was:\n{text}"
        ) from parse_error

    if not isinstance(captions, dict):
        raise ValueError(f"Expected JSON object, got {type(captions).__name__}")

    # Ensure every requested style is present; fall back to the raw value or a placeholder.
    result: dict[str, str] = {}
    for style in styles:
        value = captions.get(style)
        if isinstance(value, str) and value.strip():
            result[style] = value.strip()
        else:
            result[style] = "[Caption generation failed for this style.]"
    return result


# ---------------------------------------------------------------------------
# Core orchestration
# ---------------------------------------------------------------------------

def summarize_scene(
    client: BaseVLMClient,
    scene: dict[str, Any],
    scenes_dir: Path,
    max_image_size: int = DEFAULT_MAX_IMAGE_SIZE,
) -> str:
    """Generate a VLM summary for a single scene."""
    image_paths = scene.get("images", [])
    encoded_images: list[str] = []
    for rel_path in image_paths:
        full_path = scenes_dir / rel_path
        if full_path.exists():
            try:
                encoded_images.append(encode_image(str(full_path), max_image_size))
            except Exception as exc:
                print(f"Warning: could not encode image {full_path}: {exc}")

    user_text = build_scene_summary_prompt(scene)

    # If there are no images and no transcription, avoid an expensive/pointless VLM call.
    if not encoded_images and not scene.get("transcription", "").strip():
        return "[No visual or audio information available for this scene.]"

    return client.chat(SCENE_SUMMARY_SYSTEM_PROMPT, user_text, encoded_images)


def process_video_captions(
    scenes_data_path: str | Path,
    styles: list[str],
    client: BaseVLMClient | None = None,
    max_image_size: int = DEFAULT_MAX_IMAGE_SIZE,
    max_retries: int = 2,
) -> dict[str, str]:
    """Summarize each scene and then generate styled captions.

    Args:
        scenes_data_path: Path to the ``scenes_data.json`` file produced by the pipeline.
        styles: List of requested caption styles (e.g. ["formal", "sarcastic"]).
        client: VLM client to use. If None, one is created from environment variables.
        max_image_size: Longest edge in pixels for images sent to the VLM.
        max_retries: Number of retries if the final caption response is empty/unparseable.

    Returns:
        A dictionary mapping each style to its caption string.
    """
    scenes_data_path = Path(scenes_data_path)
    scenes_dir = scenes_data_path.parent

    if client is None:
        client = create_vlm_client()

    with open(scenes_data_path, "r", encoding="utf-8") as f:
        scenes: list[dict[str, Any]] = json.load(f)

    # 1. Per-scene summaries.
    summaries: list[str] = []
    for scene in scenes:
        print(f"Summarizing scene {scene.get('scene_number', '?')}...")
        summary = summarize_scene(client, scene, scenes_dir, max_image_size)
        scene["summary"] = summary.strip()
        summaries.append(summary.strip())

    with open(scenes_data_path, "w", encoding="utf-8") as f:
        json.dump(scenes, f, indent=2, ensure_ascii=False)
    print(f"Updated scene summaries in: {scenes_data_path}")

    # 2. Final styled captions from the combined summaries.
    print("Generating styled captions...")
    user_text = build_caption_prompt(summaries, styles)

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        response_text = client.chat(CAPTION_SYSTEM_PROMPT, user_text, max_tokens=1500)
        try:
            return parse_caption_response(response_text, styles)
        except ValueError as exc:
            last_error = exc
            print(f"Caption parse failed on attempt {attempt + 1}/{max_retries + 1}: {exc}")
            if attempt < max_retries:
                print("Retrying final caption generation...")

    # All retries exhausted: return placeholders so the pipeline can continue.
    print("All caption generation retries exhausted; returning placeholders.")
    return {style: "[Caption generation failed for this style.]" for style in styles}


def _video_filename_to_scenes_data_path(video_url: str) -> Path:
    """Map a task video URL to the expected scenes_data.json path."""
    filename = os.path.basename(video_url)
    name = Path(filename).stem
    return Path("sample_videos") / f"{name}_scenes" / "scenes_data.json"


def generate_results(
    tasks_path: str | Path = "input/tasks.json",
    output_path: str | Path = "output/results.json",
) -> list[dict[str, Any]]:
    """Read tasks, run VLM captioning, and write the Track 2 results file.

    Args:
        tasks_path: Path to ``tasks.json``.
        output_path: Path where ``results.json`` will be written.

    Returns:
        The results list that was written to disk.
    """
    tasks_path = Path(tasks_path)
    output_path = Path(output_path)

    with open(tasks_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    client = create_vlm_client()
    results: list[dict[str, Any]] = []

    for task in tasks:
        task_id = task["task_id"]
        video_url = task["video_url"]
        styles = task.get("styles", list(STYLE_DESCRIPTIONS.keys()))

        scenes_data_path = _video_filename_to_scenes_data_path(video_url)
        if not scenes_data_path.exists():
            raise FileNotFoundError(
                f"Expected scenes_data.json not found: {scenes_data_path}\n"
                f"Make sure the video pipeline has processed the video from {video_url}."
            )

        print(f"\nProcessing task {task_id} ({video_url})...")
        captions = process_video_captions(scenes_data_path, styles, client=client)
        results.append({"task_id": task_id, "captions": captions})

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults written to: {output_path}")
    return results
