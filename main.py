import json
import os
import urllib.request
from pathlib import Path

import video_captioning_pipeline as vcp
from vlm_integration import generate_results
from fast_pipeline import generate_results_one_shot

TASKS_PATH = Path(os.getenv("TASKS_PATH", "input/tasks.json"))
RESULTS_PATH = Path(os.getenv("RESULTS_PATH", "output/results.json"))
SAMPLE_VIDEOS_DIR = Path("sample_videos")

# Captioning strategy: "one_shot" (fast, default) or "scene_by_scene" (legacy).
CAPTION_STRATEGY = os.getenv("CAPTION_STRATEGY", "one_shot").lower()


def ensure_tasks_json():
    """Create a local dev tasks.json from sample_videos if no tasks file exists."""
    if TASKS_PATH.exists():
        return

    print(f"{TASKS_PATH} not found; creating dev fallback from {SAMPLE_VIDEOS_DIR}...")
    TASKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_VIDEOS_DIR.mkdir(exist_ok=True)

    tasks = []
    for i, mp4 in enumerate(sorted(SAMPLE_VIDEOS_DIR.glob("*.mp4")), start=1):
        tasks.append(
            {
                "task_id": f"v{i}",
                "video_url": str(mp4),
                "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"],
            }
        )

    with open(TASKS_PATH, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)
    print(f"Dev tasks written to {TASKS_PATH}")


def download_task_videos():
    """Download any remote task videos into sample_videos/ for processing."""
    with open(TASKS_PATH, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    SAMPLE_VIDEOS_DIR.mkdir(exist_ok=True)

    for task in tasks:
        url = task.get("video_url", "")
        if not url.startswith("http"):
            continue

        filename = Path(url).name
        if not filename:
            print(f"Warning: could not determine filename for {url}; skipping download.")
            continue

        dest = SAMPLE_VIDEOS_DIR / filename
        if dest.exists():
            print(f"Already present: {dest}")
            continue

        print(f"Downloading {url} to {dest}...")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"Saved: {dest}")
        except Exception as exc:
            print(f"Error downloading {url}: {exc}")
            raise


if __name__ == "__main__":
    ensure_tasks_json()
    download_task_videos()
    vcp.load_videos_from_tasks_and_start(tasks_path=TASKS_PATH)

    if CAPTION_STRATEGY == "scene_by_scene":
        print("Using legacy scene-by-scene captioning strategy...")
        generate_results(tasks_path=TASKS_PATH, output_path=RESULTS_PATH)
    else:
        print("Using one-shot keyframe captioning strategy (default)...")
        generate_results_one_shot(tasks_path=TASKS_PATH, output_path=RESULTS_PATH)
