import os
import subprocess
from faster_whisper import WhisperModel
model_size = "large-v3"



def has_audio_track(video_path: str) -> bool:
    """Check if a video file contains at least one audio stream."""
    result = subprocess.run(
        ["venv/bin/ffmpeg", "-hide_banner", "-i", video_path],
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
        ["venv/bin/ffmpeg", "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "libopus", "-b:a", "32k", output_path],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {video_path}: {result.stderr}")
    return output_path


def split_audio_segment(audio_path: str, start_sec: float, end_sec: float, output_path: str):
    subprocess.run([
        "venv/bin/ffmpeg", "-y", "-ss", str(start_sec), "-i", audio_path,
        "-t", str(end_sec - start_sec), "-c:a", "libopus", "-b:a", "32k", output_path
    ], capture_output=True, text=True, timeout=60)


def timecode_to_seconds(tc: str) -> float:
    """Convert a PySceneDetect HH:MM:SS.sss timecode to seconds."""
    h, m, s = tc.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def clip_audio_for_scenes(audio_path: str, video_out_path: str, scene_list: list[dict]) -> str:
    """Clip audio into one file per scene. Returns the output directory path."""
    audio_dir = os.path.join(video_out_path, "clipped_audio")
    os.makedirs(audio_dir, exist_ok=True)

    for scene in scene_list:
        start_time = timecode_to_seconds(scene["Start Timecode"])
        end_time = timecode_to_seconds(scene["End Timecode"])
        output_filename = f"scene_{scene['Scene Number']}.ogg"
        output_path = os.path.join(audio_dir, output_filename)
        split_audio_segment(audio_path, start_time, end_time, output_path)

    print(f"Clipped audio saved to: {audio_dir}")
    return audio_dir

def clip_asr(audio_path: str, output_path: str):
    """Run ASR on a single audio clip and save the transcript to a text file."""

    model = WhisperModel(model_size, device="cuda", compute_type="float16")
    segments, info = model.transcribe(audio_path, beam_size=5)
    print("Detected language '%s' with probability %f" % (info.language, info.language_probability))
    transcript = "\n".join([segment.text for segment in segments])
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcript)
    # for segment in segments:
    #     print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
