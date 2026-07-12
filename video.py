import csv
import io
import os
from typing import Any

import cv2
import numpy as np
from PIL import Image


# Scene image size targets. These are applied after scene detection so the
# saved preview files stay small and cheap to send to a local VLM, while still
# preserving enough detail for a human to review the frames.
MAX_SCENE_IMAGE_SIZE_BYTES = int(os.getenv("MAX_SCENE_IMAGE_SIZE_BYTES", "512000"))  # 500 KB
MAX_SCENE_IMAGE_LONG_EDGE = int(os.getenv("MAX_SCENE_IMAGE_LONG_EDGE", "1024"))
SCENE_IMAGE_JPEG_QUALITY = int(os.getenv("SCENE_IMAGE_JPEG_QUALITY", "85"))


class Video:
    def __init__(self, path, title):
        self.path = path
        self.title = title
        self.extension = path.split('.')[-1]


def is_black_image(path: str, threshold: float = 10.0) -> bool:
    """Return True if the image's mean grayscale brightness is below threshold."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    return float(np.mean(img)) < threshold


def find_black_scenes(
    image_filenames: dict[Any, list[str]], threshold: float = 10.0
) -> list[Any]:
    """Return scene keys that have at least one black preview image."""
    black_scenes = []
    for scene, paths in image_filenames.items():
        if paths and any(is_black_image(p, threshold) for p in paths):
            black_scenes.append(scene)
    return black_scenes


def merge_scenes(scene_list: list, scenes_to_remove: list) -> list:
    """Merge removed scenes into the preceding non-removed scene.

    If the first scene is removed, it is dropped entirely because there is no
    preceding scene to merge it into.
    """
    if not scenes_to_remove:
        return scene_list

    to_remove = set(scenes_to_remove)
    merged = []
    for scene in scene_list:
        if scene in to_remove:
            if merged:
                # Extend the previous scene to cover this removed scene.
                merged[-1] = (merged[-1][0], scene[1])
            # If nothing to merge back into (first scene is black), drop it.
        else:
            merged.append(scene)
    return merged


def consolidate_short_scenes(scene_list: list, min_duration_seconds: float) -> list:
    """Merge any scene shorter than min_duration_seconds into a neighbor."""
    if len(scene_list) <= 1:
        return scene_list

    consolidated = []
    for scene in scene_list:
        duration = (scene[1] - scene[0]).get_seconds()
        if duration >= min_duration_seconds or not consolidated:
            consolidated.append(scene)
        else:
            # Merge back into the previous scene.
            prev = consolidated[-1]
            consolidated[-1] = (prev[0], scene[1])

    # Handle a short first scene by merging it into the second one.
    if len(consolidated) >= 2:
        first_duration = (consolidated[0][1] - consolidated[0][0]).get_seconds()
        if first_duration < min_duration_seconds:
            second = consolidated[1]
            consolidated[1] = (consolidated[0][0], second[1])
            consolidated.pop(0)

    return consolidated


def read_scene_list(csv_path: str) -> list[dict]:
    """Read a PySceneDetect scene-list CSV into a list of dicts."""
    with open(csv_path, newline="") as f:
        next(f)  # discard the "Timecode List:" summary row
        reader = csv.DictReader(f)
        return [row for row in reader]


def compress_image_if_needed(
    path: str,
    max_size_bytes: int = MAX_SCENE_IMAGE_SIZE_BYTES,
    max_long_edge: int = MAX_SCENE_IMAGE_LONG_EDGE,
    initial_quality: int = SCENE_IMAGE_JPEG_QUALITY,
) -> bool:
    """Compress an image in place if it exceeds ``max_size_bytes``.

    The image is first resized so its longest edge is at most ``max_long_edge``
    pixels, then saved as a JPEG. If the resulting file is still too large, the
    JPEG quality is reduced in 10-point steps down to 40. As a last resort the
    image is progressively halved in size until it fits.

    Returns True if the file was compressed, False if it was already under the
    limit.
    """
    if not os.path.exists(path) or os.path.getsize(path) <= max_size_bytes:
        return False

    img = Image.open(path)
    img = img.convert("RGB")

    width, height = img.size
    if max(width, height) > max_long_edge:
        ratio = max_long_edge / max(width, height)
        img = img.resize((int(width * ratio), int(height * ratio)), Image.LANCZOS)

    buffer = io.BytesIO()
    quality = initial_quality
    img.save(buffer, format="JPEG", quality=quality, optimize=True)

    while quality > 40 and buffer.tell() > max_size_bytes:
        buffer.seek(0)
        buffer.truncate()
        quality -= 10
        img.save(buffer, format="JPEG", quality=quality, optimize=True)

    # If quality reduction alone was not enough, downsample further.
    while max(img.size) > 256 and buffer.tell() > max_size_bytes:
        width, height = img.size
        img = img.resize((width // 2, height // 2), Image.LANCZOS)
        buffer.seek(0)
        buffer.truncate()
        img.save(buffer, format="JPEG", quality=quality, optimize=True)

    with open(path, "wb") as f:
        f.write(buffer.getvalue())
    return True


def rename_final_scene_images(
    image_filenames: dict[Any, list[str]],
    original_scene_list: list,
    final_scene_list: list,
    output_dir: str,
) -> list[str]:
    """Keep images for scenes that survived cleanup and rename them to match final numbering.

    Images for removed scenes are deleted. Returns the list of final image paths.
    """
    final_paths: list[str] = []
    # Map start frame to the original scene images.
    start_to_paths: dict[int, list[str]] = {}
    for key, paths in image_filenames.items():
        scene = original_scene_list[key] if isinstance(key, int) else key
        start_frame = scene[0].get_frames()
        start_to_paths.setdefault(start_frame, []).extend(paths)

    used: set[str] = set()
    for idx, scene in enumerate(final_scene_list, start=1):
        start_frame = scene[0].get_frames()
        paths = start_to_paths.get(start_frame, [])
        if not paths:
            continue
        used.update(paths)
        for path in paths:
            base = os.path.basename(path)
            # PySceneDetect format: <name>-Scene-NNN-MM<ext>
            parts = base.split("-")
            if len(parts) >= 4 and parts[1] == "Scene":
                parts[2] = f"{idx:03d}"
                new_base = "-".join(parts)
            else:
                ext = os.path.splitext(path)[1]
                new_base = f"Scene-{idx:03d}-{base[: -len(ext)]}{ext}" if ext else f"Scene-{idx:03d}-{base}"
            new_path = os.path.join(output_dir, new_base)
            if path != new_path:
                os.rename(path, new_path)
            final_paths.append(new_path)

    # Delete images belonging to scenes that were removed.
    for paths in image_filenames.values():
        for path in paths:
            if path not in used and os.path.exists(path):
                os.remove(path)

    return final_paths
