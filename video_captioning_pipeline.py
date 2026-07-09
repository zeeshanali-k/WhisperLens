import csv
from audio_extraction import extract_audio,split_audio_segment
from video import Video
import os
from scenedetect import detect, AdaptiveDetector, split_video_ffmpeg,save_images,write_scene_list
from scenedetect import open_video, SceneManager, AdaptiveDetector, StatsManager
from scenedetect.scene_manager import save_images, write_scene_list

PROCESSING_OUTPUT_DIR_SUFFIX = "_scenes"

def load_videos_and_start():
    vids : list[Video] = load_vids()
    for v in vids:
        print(f"Processing {v.title}...")
        caption = process(v)
        print(caption)


def load_vids():
    if os.path.exists("sample_videos") or os.mkdir("sample_videos"):
        all_files = [f for f in os.listdir("sample_videos") if f.endswith(".mp4")]
        vids = [Video(f"sample_videos/{f}", f"Video {i+1}") for i, f in enumerate(all_files)]
        return vids

    return []


def process(video):
    try:
        audio_path = extract_audio(video.path, video.path.replace(".mp4", ".ogg"))
    except RuntimeError as e:
        audio_path = None
        print(f"Skipping {video.path}: {e}")
    video_output_dir = f"{video.path.replace('.mp4', f'_{PROCESSING_OUTPUT_DIR_SUFFIX}')}"
    process_video(video.path,video_output_dir)

    scene_list = read_scene_list(f"{video_output_dir}/scenes_list.csv")
    print(f"Scene list for {video.path}: {scene_list}")
    if audio_path:
        clip_audio(audio_path,video_output_dir, scene_list)
    
    

def clip_audio(audio_path,video_out_path, scene_list):

    # Ensure the output directory exists
    audio_dir = os.path.dirname(f"{video_out_path}/clipped_audio")
    os.makedirs(audio_dir, exist_ok=True)
    # Construct the output file path

    for scene in scene_list:
        start_time = float(scene['Start Timecode'].split(':')[-1])
        end_time = float(scene['End Timecode'].split(':')[-1])
        output_filename = f"scene_{scene['Scene Number']}.ogg"
        output_path = os.path.join(audio_dir, output_filename)
        
        split_audio_segment(audio_path, start_time, end_time, output_path)
    
    
    print(f"Clipped audio saved to: {audio_dir}")

def process_video(video_path,video_output_dir):
    # Detect scene changes
    
    # -- detect-adaptive --
    video = open_video(video_path)
    stat_manager = StatsManager()
    scene_manager = SceneManager(stat_manager)
    scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=6,
                                                 min_scene_len = "2s",
                                                 min_content_val=20,
                                                 window_width=5))
    scene_manager.detect_scenes(video, show_progress=True)
    scene_list = scene_manager.get_scene_list(start_in_scene=True)

    os.makedirs(video_output_dir, exist_ok=True)
    # -- list-scenes --
    with open(f"{video_output_dir}/scenes_list.csv", "w") as f:
        write_scene_list(f, scene_list)
    
    with open(f"{video_output_dir}/scene_stats_list.csv", "w") as f:
        stat_manager.save_to_csv(f)
    
    # -- save-images --
    image_filenames = save_images(
        scene_list,
        video,
        num_images = 2,       # matches the CLI default you just saw in action
        output_dir = video_output_dir,
        show_progress = True,
    )

def read_scene_list(csv_path: str) -> list[dict]:
    with open(csv_path, newline="") as f:
        next(f)  # discard the "Timecode List:" summary row
        reader = csv.DictReader(f)
        return [row for row in reader]