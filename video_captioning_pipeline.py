
from numpy import clip

from audio_extraction import extract_audio
from video import Video
import os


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
        print(f"Skipping {video.path}: {e}")
        return None
    