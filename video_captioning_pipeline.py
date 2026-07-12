import json
import os
from pathlib import Path

from scenedetect import open_video, SceneManager, AdaptiveDetector, StatsManager
from scenedetect.scene_manager import save_images, write_scene_list

from audio_extraction import extract_audio, clip_audio_for_scenes, build_scenes_data
from pipeline_log import PipelineLogger
from video import (
    Video,
    read_scene_list,
    find_black_scenes,
    merge_scenes,
    consolidate_short_scenes,
    rename_final_scene_images,
    compress_image_if_needed,
    MAX_SCENE_IMAGE_SIZE_BYTES,
)


PROCESSING_OUTPUT_DIR_SUFFIX = "_scenes"

# Scene-detector tuning knobs.
MIN_SCENE_DURATION_SECONDS = 2.0
ADAPTIVE_THRESHOLD = 6.0
MIN_CONTENT_VAL = 20.0
WINDOW_WIDTH = 5

# Mean grayscale brightness (0-255) below which a saved preview image is considered black.
BLACK_FRAME_THRESHOLD = 10.0


def process_task(task: dict, logger: PipelineLogger):
    """Process a single video task defined by the hackathon tasks.json."""
    video_url = task["video_url"]
    video_path = video_url if not video_url.startswith("http") else f"sample_videos/{Path(video_url).name}"
    title = f"Task {task['task_id']}"

    video = Video(video_path, title)
    return process(video, logger)


def process_from_tasks(tasks_path: str | Path, logger: PipelineLogger):
    """Process only the videos referenced by tasks.json."""
    with open(tasks_path, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    for task in tasks:
        print(f"Processing task {task.get('task_id', '?')}...")
        process_task(task, logger)


def load_vids():
    """Return Video objects for every .mp4 in sample_videos/."""
    if os.path.exists("sample_videos") or os.mkdir("sample_videos"):
        all_files = [f for f in os.listdir("sample_videos") if f.endswith(".mp4")]
        return [Video(f"sample_videos/{f}", f"Video {i+1}") for i, f in enumerate(all_files)]
    return []

def load_videos_and_start():
    """Legacy entry point: process every video in sample_videos/."""
    logger = PipelineLogger()
    logger.start_pipeline()
    try:
        vids = load_vids()
        for v in vids:
            print(f"Processing {v.title}...")
            caption = process(v, logger)
            print(caption)
    finally:
        logger.end_pipeline()


def load_videos_from_tasks_and_start(tasks_path: str | Path = "input/tasks.json"):
    """Main entry point for the hackathon: process only tasks.json videos."""
    logger = PipelineLogger()
    logger.start_pipeline()
    try:
        process_from_tasks(tasks_path, logger)
    finally:
        logger.end_pipeline()


def process(video, logger: PipelineLogger):
    logger.start_video(video.path, video.title)
    try:
        audio_output_path = video.path.replace(".mp4", ".ogg")
        logger.start_action("extract_audio", {"audio_output_path": audio_output_path})
        try:
            audio_path = extract_audio(video.path, audio_output_path)
            logger.end_action({"success": True, "audio_path": audio_path})
        except RuntimeError as e:
            audio_path = None
            logger.end_action({"success": False, "error": str(e)})
            print(f"Skipping {video.path}: {e}")

        video_output_dir = f"{video.path[:-len('.mp4')]}{PROCESSING_OUTPUT_DIR_SUFFIX}"

        logger.start_action("process_video", {"video_output_dir": video_output_dir})
        try:
            scene_counts = process_video(video.path, video_output_dir)
            logger.end_action({"success": True, **scene_counts})
        except Exception as e:
            logger.end_action({"success": False, "error": str(e)})
            raise

        logger.start_action("read_scene_list", {"csv_path": f"{video_output_dir}/scenes_list.csv"})
        scene_list = read_scene_list(f"{video_output_dir}/scenes_list.csv")
        logger.end_action({"num_scenes": len(scene_list)})
        print(f"Scene list for {video.path}: {scene_list}")

        if audio_path:
            logger.start_action(
                "clip_audio_for_scenes",
                {"audio_dir": os.path.join(video_output_dir, "clipped_audio")},
            )
            try:
                clip_result = clip_audio_for_scenes(audio_path, video_output_dir, scene_list)
                logger.end_action({"success": True, **clip_result})
            except Exception as e:
                logger.end_action({"success": False, "error": str(e)})
                raise
        else:
            logger.start_action("build_scenes_data_no_audio", {})
            try:
                scenes_result = build_scenes_data(video_output_dir, scene_list)
                logger.end_action({"success": True, **scenes_result})
            except Exception as e:
                logger.end_action({"success": False, "error": str(e)})
                raise
    finally:
        logger.end_video()


def process_video(video_path, video_output_dir):
    video = open_video(video_path)
    # stat_manager = StatsManager()
    scene_manager = SceneManager()
    scene_manager.add_detector(
        AdaptiveDetector(
            adaptive_threshold=ADAPTIVE_THRESHOLD,
            min_scene_len=f"{int(MIN_SCENE_DURATION_SECONDS)}s",
            min_content_val=MIN_CONTENT_VAL,
            window_width=WINDOW_WIDTH,
        )
    )
    scene_manager.detect_scenes(video, show_progress=True)
    scene_list = scene_manager.get_scene_list(start_in_scene=True)

    os.makedirs(video_output_dir, exist_ok=True)
    original_count = len(scene_list)

    # Save preview images for the original detected scenes.
    original_scene_list = scene_list
    image_filenames = save_images(
        scene_list,
        video,
        num_images=2,
        output_dir=video_output_dir,
        show_progress=True,
    )
    # PySceneDetect returns relative filenames; make them absolute.
    image_filenames = {
        scene: [os.path.join(video_output_dir, p) for p in paths]
        for scene, paths in image_filenames.items()
    }

    # Remove all-black scenes and merge their time ranges into neighbors.
    black_scenes = find_black_scenes(image_filenames, threshold=BLACK_FRAME_THRESHOLD)
    removed_black_count = len(black_scenes)
    if black_scenes:
        # Convert integer image_filenames keys to scene tuples for merging.
        black_scenes = [
            original_scene_list[scene] if isinstance(scene, int) else scene
            for scene in black_scenes
        ]
        print(f"Removing {len(black_scenes)} black-frame scene(s)...")
        scene_list = merge_scenes(scene_list, black_scenes)

    # Consolidate any remaining scenes shorter than the configured minimum.
    scene_list = consolidate_short_scenes(scene_list, MIN_SCENE_DURATION_SECONDS)

    final_count = len(scene_list)
    if final_count != original_count:
        print(f"Scenes: {original_count} original -> {final_count} after cleanup")

    # Rewrite scene list CSV with the cleaned-up scenes.
    with open(f"{video_output_dir}/scenes_list.csv", "w") as f:
        write_scene_list(f, scene_list)

    # Save detector stats for debugging.
    # with open(f"{video_output_dir}/scene_stats_list.csv", "w") as f:
    #     stat_manager.save_to_csv(f)

    # Rename original images to match the final scene numbering and delete
    # images that belonged to removed scenes. We do not re-save images here
    # because re-saving merged scenes can pick up the black frames we just
    # removed, putting black images back into the output directory.
    final_image_paths = rename_final_scene_images(image_filenames, original_scene_list, scene_list, video_output_dir)

    # Post-process: compress any oversized scene images so they stay cheap to
    # send to a local VLM and do not waste disk space.
    compressed_count = 0
    for path in final_image_paths:
        if compress_image_if_needed(path):
            compressed_count += 1
    if compressed_count:
        print(
            f"Compressed {compressed_count} oversized scene image(s) to under "
            f"{MAX_SCENE_IMAGE_SIZE_BYTES / 1024:.0f} KB"
        )

    return {
        "original_scene_count": original_count,
        "final_scene_count": final_count,
        "removed_black_scenes": removed_black_count,
        "compressed_images": compressed_count,
    }
