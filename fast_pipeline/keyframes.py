"""Keyframe extraction helpers for one-shot captioning."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


# Use the ffmpeg binary found on PATH (works in Docker and in a venv where
# venv/bin is on PATH). Falls back to the old hard-coded path for backward
# compatibility only when no system ffmpeg is available.
FFMPEG_PATH = shutil.which("ffmpeg") or "venv/bin/ffmpeg"


def get_video_duration(video_path: str | Path) -> float | None:
    """Return the duration of a video file in seconds, or None if unknown."""
    probe_cmd = [
        FFMPEG_PATH,
        "-hide_banner",
        "-i", str(video_path),
    ]
    result = subprocess.run(
        probe_cmd,
        capture_output=True,
        text=True,
        timeout=30,
    )
    # FFmpeg prints stream info to stderr when no output is specified.
    probe_output = result.stderr + result.stdout

    for line in probe_output.splitlines():
        if "Duration:" in line:
            try:
                time_str = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = time_str.split(":")
                return int(h) * 3600 + int(m) * 60 + float(s)
            except Exception:
                return None
    return None


def extract_keyframes(
    video_path: str | Path,
    output_dir: str | Path,
    count: int = 3,
    interval_seconds: float = 30.0,
) -> list[str]:
    """Extract keyframes from a video as JPEG files.

    The video is divided into ``interval_seconds``-long windows. From each
    window, ``count`` evenly spaced frames are extracted. This ensures every
    part of the video is represented, not just the beginning.

    For example, with ``count=3`` and ``interval_seconds=30``, a 90-second
    video yields 9 frames (3 frames from each 30-second window).

    Returns a list of absolute paths to the extracted frames, sorted by
    timestamp. Returns an empty list if extraction fails.
    """
    if count <= 0 or interval_seconds <= 0:
        return []

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    duration = get_video_duration(video_path)
    if not duration or duration <= 0:
        print(f"Warning: could not determine duration for {video_path}; skipping keyframes.")
        return []

    # Generate timestamps for each window, excluding the very start and end of
    # the window to avoid boundary artifacts.
    timestamps: list[float] = []
    start = 0.0
    while start < duration:
        end = min(start + interval_seconds, duration)
        window_duration = end - start
        if window_duration <= 0:
            break

        # Exclude the exact window edges.
        usable_start = start + window_duration * 0.05
        usable_end = end - window_duration * 0.05
        if usable_end <= usable_start:
            usable_start = start
            usable_end = end

        if count == 1:
            timestamps.append((usable_start + usable_end) / 2)
        else:
            step = (usable_end - usable_start) / (count + 1)
            for i in range(count):
                timestamps.append(usable_start + step * (i + 1))

        start = end

    if not timestamps:
        return []

    frame_paths: list[str] = []
    for idx, ts in enumerate(timestamps, start=1):
        output_path = output_dir / f"keyframe_{idx:03d}.jpg"
        extract_cmd = [
            FFMPEG_PATH,
            "-hide_banner",
            "-loglevel", "error",
            "-ss", str(ts),
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            "-y",
            str(output_path),
        ]
        try:
            subprocess.run(extract_cmd, capture_output=True, text=True, timeout=30, check=True)
            if output_path.exists():
                frame_paths.append(str(output_path))
        except subprocess.CalledProcessError as exc:
            print(f"Warning: failed to extract keyframe at {ts}s: {exc.stderr}")
        except subprocess.TimeoutExpired:
            print(f"Warning: timeout extracting keyframe at {ts}s")

    return frame_paths
