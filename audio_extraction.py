import subprocess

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
        "ffmpeg", "-y", "-ss", str(start_sec), "-i", audio_path,
        "-t", str(end_sec - start_sec), "-c:a", "libopus", "-b:a", "32k", output_path
    ], capture_output=True, text=True, timeout=60)