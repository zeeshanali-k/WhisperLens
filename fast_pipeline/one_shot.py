"""One-shot VLM captioning: keyframes + transcript -> styled captions.

This module is designed to be a drop-in replacement for the per-scene
summarization flow in ``vlm_integration.py``. It sends a small number of
representative frames and the full audio transcript to the VLM in a single
call per video, dramatically reducing total VLM calls.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from vlm_integration import (
    BaseVLMClient,
    STYLE_DESCRIPTIONS,
    create_vlm_client,
    encode_image,
    parse_caption_response,
)

from .keyframes import extract_keyframes


ONE_SHOT_CAPTION_SYSTEM_PROMPT = (
    "You are a creative video captioning assistant. You are given a set of "
    "representative frames from ONE video and the full audio transcription. "
    "Write ONE single caption for the ENTIRE video in each requested style. "
    "Synthesize the visual content and audio into a coherent caption that "
    "captures the overall video. "
    "Each caption should accurately reflect the full video content and match "
    "the requested tone. Keep captions concise (1-3 sentences). "
    "CRITICAL: Return ONLY a single-line JSON object. "
    "No markdown, no code fences, no explanations, no commentary, no bullet points, "
    "no preamble, no text before or after the JSON. "
    "The JSON object must map each style name to its caption string. "
    'Example format: {"formal": "...", "sarcastic": "...", "humorous_tech": "...", "humorous_non_tech": "..."}'
)


def build_one_shot_caption_prompt(
    keyframe_count: int,
    full_transcript: str,
    styles: list[str],
) -> str:
    """Build the user-text portion of a one-shot end-to-end caption request."""
    style_lines = []
    for style in styles:
        desc = STYLE_DESCRIPTIONS.get(style, "")
        style_lines.append(f'- "{style}" ({desc})' if desc else f'- "{style}"')
    style_lines_text = "\n".join(style_lines)

    transcript_section = (
        f"Full audio transcription:\n{full_transcript}\n\n"
        if full_transcript.strip()
        else "No audio transcription is available for this video.\n\n"
    )

    return (
        f"You are shown {keyframe_count} representative frames from ONE video, "
        "evenly spaced across its duration. Use these frames together with the "
        "audio transcription to understand the overall video.\n\n"
        f"{transcript_section}"
        "Requested styles (one caption per style for the entire video):\n"
        f"{style_lines_text}\n\n"
        "Return ONLY a JSON object like:\n"
        '{"formal": "...", "sarcastic": "...", "humorous_tech": "...", "humorous_non_tech": "..."}\n'
        "Every requested style must be a top-level key. No extra text.\n\n"
        "IMPORTANT: Your entire response must be valid JSON only. "
        "Do not output anything except the JSON object."
    )


def _concatenate_transcript(scenes: list[dict[str, Any]]) -> str:
    """Build a single full-transcript string from per-scene transcription data."""
    parts: list[str] = []
    for scene in scenes:
        text = scene.get("transcription", "").strip()
        if text:
            parts.append(text)
    # Deduplicate while preserving order.
    seen: set[str] = set()
    deduped: list[str] = []
    for part in parts:
        if part not in seen:
            seen.add(part)
            deduped.append(part)
    return "\n".join(deduped)


def caption_video_one_shot(
    video_path: str | Path,
    scenes_data_path: str | Path,
    styles: list[str],
    client: BaseVLMClient | None = None,
    keyframe_count: int = 2,
    keyframe_interval_seconds: float = 30.0,
    max_keyframes: int = 8,
    max_image_size: int = 512,
    max_retries: int = 2,
) -> dict[str, str]:
    """Generate styled captions for a video using one VLM call.

    Args:
        video_path: Path to the source video file.
        scenes_data_path: Path to the ``scenes_data.json`` produced by the pipeline.
        styles: List of requested caption styles.
        client: VLM client to use. If None, one is created from environment variables.
        keyframe_count: Number of keyframes per ``keyframe_interval_seconds``.
        keyframe_interval_seconds: Duration window used to scale keyframe_count.
        max_keyframes: Hard upper bound on frames sent to the VLM per video.
        max_image_size: Longest edge in pixels for images sent to the VLM.
        max_retries: Number of retries if the response is empty/unparseable.

    Returns:
        A dictionary mapping each style to its caption string.
    """
    video_path = Path(video_path)
    scenes_data_path = Path(scenes_data_path)

    if client is None:
        client = create_vlm_client()

    with open(scenes_data_path, "r", encoding="utf-8") as f:
        scenes: list[dict[str, Any]] = json.load(f)

    # Extract keyframes into a cache directory next to scenes_data.json.
    keyframe_dir = scenes_data_path.parent / "keyframes"
    print(
        f"Extracting keyframes from {video_path.name} "
        f"({keyframe_count} per {keyframe_interval_seconds}s window)..."
    )
    keyframe_paths = extract_keyframes(
        video_path,
        keyframe_dir,
        count=keyframe_count,
        interval_seconds=keyframe_interval_seconds,
    )

    # Cap the number of frames sent to the VLM to avoid OOM on large models.
    if len(keyframe_paths) > max_keyframes:
        print(
            f"Sampling {max_keyframes} keyframe(s) from {len(keyframe_paths)} "
            f"extracted for {video_path.name}."
        )
        keyframe_paths = _sample_evenly(keyframe_paths, max_keyframes)

    print(f"Extracted {len(keyframe_paths)} keyframe(s) from {video_path.name}.")

    encoded_images: list[str] = []
    for path in keyframe_paths:
        try:
            encoded_images.append(encode_image(path, max_image_size))
        except Exception as exc:
            print(f"Warning: could not encode keyframe {path}: {exc}")

    full_transcript = _concatenate_transcript(scenes)
    user_text = build_one_shot_caption_prompt(len(encoded_images), full_transcript, styles)

    print(
        f"Generating one-shot captions for {video_path.name} "
        f"using {len(encoded_images)} frame(s)..."
    )
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        response_text = client.chat(
            ONE_SHOT_CAPTION_SYSTEM_PROMPT,
            user_text,
            encoded_images,
            max_tokens=1500,
        )
        try:
            return parse_caption_response(response_text, styles)
        except ValueError as exc:
            last_error = exc
            print(f"Caption parse failed on attempt {attempt + 1}/{max_retries + 1}: {exc}")
            if attempt < max_retries:
                print("Retrying one-shot caption generation...")

    print("All one-shot caption retries exhausted; returning placeholders.")
    return {style: "[Caption generation failed for this style.]" for style in styles}


def _sample_evenly(items: list[str], target_count: int) -> list[str]:
    """Return ``target_count`` evenly spaced items from ``items``."""
    if target_count >= len(items):
        return items
    if target_count <= 0:
        return []
    if target_count == 1:
        return [items[len(items) // 2]]
    step = (len(items) - 1) / (target_count - 1)
    return [items[round(step * i)] for i in range(target_count)]
