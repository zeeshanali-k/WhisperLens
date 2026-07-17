"""Entry point for the one-shot captioning strategy."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from vlm_integration import BaseVLMClient, create_vlm_client

from .one_shot import caption_video_one_shot


VLM_KEYFRAME_COUNT = max(1, int(os.getenv("VLM_KEYFRAME_COUNT", "2")))
VLM_KEYFRAME_INTERVAL_SECONDS = max(1.0, float(os.getenv("VLM_KEYFRAME_INTERVAL_SECONDS", "30")))
VLM_MAX_KEYFRAMES = max(1, int(os.getenv("VLM_MAX_KEYFRAMES", "8")))


SAMPLE_VIDEOS_DIR = Path("sample_videos")


def _video_filename_to_paths(video_url: str) -> tuple[Path, Path]:
    """Map a task video URL to the expected video path and scenes_data.json path.

    Remote URLs are assumed to have been downloaded into ``sample_videos/`` by
    ``main.py``; local paths are used as-is.
    """
    filename = os.path.basename(video_url)
    name = Path(filename).stem

    if video_url.startswith("http"):
        video_path = SAMPLE_VIDEOS_DIR / filename
    else:
        video_path = Path(video_url)

    scenes_data_path = SAMPLE_VIDEOS_DIR / f"{name}_scenes" / "scenes_data.json"
    return video_path, scenes_data_path


def generate_results_one_shot(
    tasks_path: str | Path = "input/tasks.json",
    output_path: str | Path = "output/results.json",
    client: BaseVLMClient | None = None,
    keyframe_count: int = VLM_KEYFRAME_COUNT,
    keyframe_interval_seconds: float = VLM_KEYFRAME_INTERVAL_SECONDS,
    max_keyframes: int = VLM_MAX_KEYFRAMES,
    max_image_size: int | None = None,
) -> list[dict[str, Any]]:
    """Read tasks, run one-shot VLM captioning, and write the results file.

    Args:
        tasks_path: Path to ``tasks.json``.
        output_path: Path where ``results.json`` will be written.
        client: VLM client to use. If None, one is created from environment variables.
        keyframe_count: Number of keyframes per ``keyframe_interval_seconds``.
        keyframe_interval_seconds: Duration window used to scale keyframe_count.
        max_keyframes: Hard upper bound on frames sent to the VLM per video.
        max_image_size: Longest edge in pixels for images sent to the VLM.
            Defaults to the ``VLM_MAX_IMAGE_SIZE`` environment variable or 512.

    Returns:
        The results list that was written to disk.
    """
    tasks_path = Path(tasks_path)
    output_path = Path(output_path)

    with open(tasks_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if client is None:
        client = create_vlm_client()

    if max_image_size is None:
        from vlm_integration import DEFAULT_MAX_IMAGE_SIZE
        max_image_size = DEFAULT_MAX_IMAGE_SIZE

    results: list[dict[str, Any]] = []
    for task in tasks:
        task_id = task["task_id"]
        video_url = task["video_url"]
        styles = task.get("styles", list(_style_keys()))

        video_path, scenes_data_path = _video_filename_to_paths(video_url)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if not scenes_data_path.exists():
            raise FileNotFoundError(
                f"Expected scenes_data.json not found: {scenes_data_path}\n"
                f"Make sure the video pipeline has processed the video from {video_url}."
            )

        print(f"\nProcessing task {task_id} ({video_url})...")
        captions = caption_video_one_shot(
            video_path,
            scenes_data_path,
            styles,
            client=client,
            keyframe_count=keyframe_count,
            keyframe_interval_seconds=keyframe_interval_seconds,
            max_keyframes=max_keyframes,
            max_image_size=max_image_size,
        )
        results.append({"task_id": task_id, "captions": captions})

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults written to: {output_path}")
    return results


def _style_keys() -> list[str]:
    """Return the default style keys from ``vlm_integration``."""
    from vlm_integration import STYLE_DESCRIPTIONS
    return list(STYLE_DESCRIPTIONS.keys())
