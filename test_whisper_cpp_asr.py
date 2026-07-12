#!/usr/bin/env python3
"""Standalone test script for the whisper.cpp ASR module.

This script does **not** depend on the rest of the pipeline. It can:

* Download a whisper.cpp GGML model if missing.
* Extract audio from a video file using the project's FFmpeg helpers.
* Transcribe the full audio or a list of scene clips with ``whisper_cpp_asr``.

Examples
--------

Test ASR on an existing audio file (download model if needed):

    ./test_whisper_cpp_asr.py sample_videos/test_sound.ogg --model base

Extract audio from a video first, then transcribe:

    ./test_whisper_cpp_asr.py sample_videos/clip1.mp4 --extract-audio --model small

Transcribe per-scene clips using a scenes_list.csv:

    ./test_whisper_cpp_asr.py sample_videos/dune3.mp4 \
        --extract-audio \
        --scenes sample_videos/dune3_scenes/scenes_list.csv \
        --model base
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Make sure project modules are importable when run from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from audio_extraction import extract_audio, split_audio_segment
from video import read_scene_list
import whisper_cpp_asr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test whisper.cpp ASR independently of the main pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Environment variables:
  WHISPER_CPP_MODEL   Path or built-in model name (default: base).
  WHISPER_CPP_BIN     Optional path to whisper-cli/main binary.
  WHISPER_CPP_LANGUAGE Default language for transcription (default: auto).
        """,
    )
    parser.add_argument(
        "input",
        help="Path to an audio file, video file, or directory containing scene audio clips.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("WHISPER_CPP_MODEL", "base"),
        help="Built-in model name (tiny/base/small/medium/large-v3) or path to a GGML/GGUF file.",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="Download the requested built-in model if it is not already present.",
    )
    parser.add_argument(
        "--extract-audio",
        action="store_true",
        help="If INPUT is a video, extract its audio to a .ogg file first.",
    )
    parser.add_argument(
        "--scenes",
        metavar="CSV",
        help="Path to a PySceneDetect scenes_list.csv. If provided, clip and transcribe per scene.",
    )
    parser.add_argument(
        "--language",
        default=os.getenv("WHISPER_CPP_LANGUAGE", "auto"),
        help="Language hint passed to whisper.cpp (default: auto).",
    )
    parser.add_argument(
        "--bin",
        default=os.getenv("WHISPER_CPP_BIN", ""),
        help="Path to a whisper.cpp CLI binary (whisper-cli or main).",
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Optional path to write the transcript(s) as JSON.",
    )
    return parser.parse_args()


def _resolve_audio_path(input_path: str, extract_audio_flag: bool) -> str:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")

    if path.is_dir():
        return str(path)

    suffix = path.suffix.lower()
    if suffix in {".mp4",".mov",".avi",".mkv",".webm",".m4v",".ogv"}:
        if extract_audio_flag:
            audio_out = path.with_suffix(".ogg")
            print(f"Extracting audio from {path} -> {audio_out}")
            extracted = extract_audio(str(path), str(audio_out))
            if extracted is None:
                raise RuntimeError(f"Video has no audio track: {path}")
            return extracted
        raise RuntimeError(
            f"{path} is a video. Pass --extract-audio to extract its audio first."
        )

    return str(path)


def _timecode_to_seconds(tc: str) -> float:
    h, m, s = tc.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def transcribe_full_audio(audio_path: str, model, language: str) -> dict:
    print(f"\nTranscribing full audio: {audio_path}")
    result = whisper_cpp_asr.transcribe_audio(audio_path, model=model, language=language)
    print(f"Language: {result.get('language', 'unknown')}")
    print("Transcript:")
    print(result.get("text", "").strip())
    return result


def transcribe_scenes(audio_path: str, scenes_csv: str, model, language: str) -> list[dict]:
    scene_list = read_scene_list(scenes_csv)
    print(f"\nTranscribing {len(scene_list)} scene(s) from {scenes_csv}")

    out_dir = Path(audio_path).parent / "whisper_cpp_test_clips"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for scene in scene_list:
        scene_number = int(scene["Scene Number"])
        start = _timecode_to_seconds(scene["Start Timecode"])
        end = _timecode_to_seconds(scene["End Timecode"])
        clip_path = out_dir / f"scene_{scene_number:03d}.ogg"

        split_audio_segment(audio_path, start, end, str(clip_path))
        result = whisper_cpp_asr.transcribe_audio(
            str(clip_path), model=model, language=language
        )
        result["scene_number"] = scene_number
        result["start_timecode"] = scene["Start Timecode"]
        result["end_timecode"] = scene["End Timecode"]
        result["audio_clip"] = str(clip_path)
        results.append(result)

        print(f"\nScene {scene_number} ({scene['Start Timecode']} -> {scene['End Timecode']}):")
        print(result.get("text", "").strip())

    print(f"\nClipped audio saved to: {out_dir}")
    return results


def main() -> int:
    args = parse_args()

    # Optional model download.
    if args.download_model and args.model in whisper_cpp_asr._BUILTIN_MODELS:
        whisper_cpp_asr.download_builtin_model(args.model)

    # Resolve input to an audio path (or directory).
    audio_input = _resolve_audio_path(args.input, args.extract_audio)

    # Load model once and reuse.
    print(f"Loading whisper.cpp model: {args.model}")
    model = whisper_cpp_asr.load_whisper_cpp_model(args.model, bin_path=args.bin or None)

    all_results = {}

    if Path(audio_input).is_dir():
        # Transcribe every audio file in the directory.
        for audio_file in sorted(Path(audio_input).glob("*")):
            if audio_file.suffix.lower() not in {".wav",".mp3",".ogg",".flac",".m4a",".wma"}:
                continue
            key = f"clip_{audio_file.stem}"
            all_results[key] = transcribe_full_audio(str(audio_file), model, args.language)
    elif args.scenes:
        all_results["scenes"] = transcribe_scenes(audio_input, args.scenes, model, args.language)
        all_results["full"] = transcribe_full_audio(audio_input, model, args.language)
    else:
        all_results["full"] = transcribe_full_audio(audio_input, model, args.language)

    if args.output:
        import json
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\nResults written to: {args.output}")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        sys.exit(1)
