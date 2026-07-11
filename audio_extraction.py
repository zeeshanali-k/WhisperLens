import glob
import json
import os
import shutil
import subprocess

from typing import Any

import torch
import whisper

model_size = os.getenv("WHISPER_MODEL_SIZE", "small")

# Use the ffmpeg binary found on PATH (works in Docker and in a venv where
# venv/bin is on PATH). Falls back to the old hard-coded path for backward
# compatibility only when no system ffmpeg is available.
FFMPEG_PATH = shutil.which("ffmpeg") or "venv/bin/ffmpeg"


def pick_whisper_device() -> str:
    """Pick the best available torch device for Whisper.

    Order of preference: CUDA > MPS (Apple Silicon) > ROCm > CPU.
    """
    if torch.cuda.is_available() and torch.version.cuda:
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.version.hip and torch.cuda.is_available():
        return "cuda"  # PyTorch exposes ROCm as cuda:N on HIP builds
    return "cpu"


def has_audio_track(video_path: str) -> bool:
    """Check if a video file contains at least one audio stream."""
    result = subprocess.run(
        [FFMPEG_PATH, "-hide_banner", "-i", video_path],
        capture_output=True, text=True, timeout=30,
    )
    # FFmpeg exits with an error when no output is specified, but it still
    # prints stream information to stderr; an audio stream is listed as
    # "Stream #...: Audio: ...".
    output = result.stderr + result.stdout
    return "Audio:" in output


def extract_audio(video_path: str, output_path: str) -> str | None:
    """Extract mono 16kHz opus audio. Returns output_path, or None if the clip has no audio."""
    if not has_audio_track(video_path):
        return None
    result = subprocess.run(
        [FFMPEG_PATH, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "libopus", "-b:a", "32k", output_path],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {video_path}: {result.stderr}")
    return output_path


def split_audio_segment(audio_path: str, start_sec: float, end_sec: float, output_path: str):
    subprocess.run([
        FFMPEG_PATH, "-y", "-ss", str(start_sec), "-i", audio_path,
        "-t", str(end_sec - start_sec), "-c:a", "libopus", "-b:a", "32k", output_path
    ], capture_output=True, text=True, timeout=60)


def timecode_to_seconds(tc: str) -> float:
    """Convert a PySceneDetect HH:MM:SS.sss timecode to seconds."""
    h, m, s = tc.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def load_whisper_model(model_name: str | None = None):
    """Load and return an OpenAI Whisper model on the best available device."""
    name = model_name or model_size
    device = pick_whisper_device()
    print(f"Loading Whisper model: {name} on device={device}")
    return whisper.load_model(name, device=device)


def clip_asr(audio_path: str, output_path: str | None = None, model=None) -> str:
    """Run ASR on a single audio clip. Optionally save the transcript to a text file.

    Returns the transcript string.
    """
    if model is None:
        model = load_whisper_model()
    result = model.transcribe(audio_path)
    language = result.get("language", "unknown")
    print(f"Detected language: {language}")
    transcript = "\n".join(segment["text"].strip() for segment in result.get("segments", []))
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(transcript)
    return transcript


def find_scene_image_paths(video_out_path: str, scene_number: int) -> list[str]:
    """Find the reference images for a scene in the output directory."""
    pattern = os.path.join(video_out_path, f"*Scene-{scene_number:03d}-*.jpg")
    return sorted(glob.glob(pattern))


def build_scenes_data(
    video_out_path: str,
    scene_list: list[dict],
    audio_path: str | None = None,
    model=None,
) -> dict[str, str]:
    """Build scenes_data.json for a video, with or without audio.

    If ``audio_path`` is provided, each scene gets a clipped audio file and a
    transcription. Otherwise, ``audio_clip`` is null and ``transcription`` is
    an empty string.

    Returns the output directory path for clipped audio (if any) and the JSON path.
    """
    audio_dir = os.path.join(video_out_path, "clipped_audio")
    os.makedirs(audio_dir, exist_ok=True)

    whisper_model = None
    if audio_path:
        whisper_model = model or load_whisper_model()

    scenes_data = []
    for scene in scene_list:
        scene_number = int(scene["Scene Number"])
        start_time = timecode_to_seconds(scene["Start Timecode"])
        end_time = timecode_to_seconds(scene["End Timecode"])
        image_paths = find_scene_image_paths(video_out_path, scene_number)

        scene_entry: dict[str, Any] = {
            "scene_number": scene_number,
            "start_timecode": scene["Start Timecode"],
            "end_timecode": scene["End Timecode"],
            "images": [os.path.relpath(p, video_out_path) for p in image_paths],
            "transcription": "",
        }

        if audio_path:
            output_filename = f"scene_{scene_number:03d}.ogg"
            output_path = os.path.join(audio_dir, output_filename)
            split_audio_segment(audio_path, start_time, end_time, output_path)
            transcript = clip_asr(output_path, model=whisper_model)
            scene_entry["audio_clip"] = os.path.relpath(output_path, video_out_path)
            scene_entry["transcription"] = transcript
        else:
            scene_entry["audio_clip"] = None

        scenes_data.append(scene_entry)

    json_path = os.path.join(video_out_path, "scenes_data.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scenes_data, f, indent=2, ensure_ascii=False)
    print(f"Scene data JSON saved to: {json_path}")

    if audio_path:
        print(f"Clipped audio saved to: {audio_dir}")
        return {"audio_dir": audio_dir, "json_path": json_path}
    return {"json_path": json_path}


def clip_audio_for_scenes(audio_path: str, video_out_path: str, scene_list: list[dict]) -> dict[str, str]:
    """Clip audio into one file per scene, transcribe each, and write a JSON file.

    The JSON is written to the parent directory of the clipped audio output
    (i.e. ``video_out_path``), so it sits next to the reference images and
    contains relative paths to both the audio clips and the images.

    Returns the output directory path for clipped audio.
    """
    return build_scenes_data(video_out_path, scene_list, audio_path=audio_path)
