#!/usr/bin/env python3
"""Standalone test script for the VLM integration.

This script lets you run just the VLM summarization + caption generation step
against an existing ``scenes_data.json`` file, without running the full
scene-detection / ASR pipeline.

Usage examples:

    # Test with local Ollama
    ./test_vlm.py --scenes sample_videos/dune3_scenes/scenes_data.json \
        --provider ollama \
        --model llava

    # Test with Fireworks
    ./test_vlm.py --scenes sample_videos/dune3_scenes/scenes_data.json \
        --provider fireworks \
        --model accounts/fireworks/models/gemma3-4b-it \
        --api-key $FIREWORKS_API_KEY

    # Test only the final caption step by reusing summaries already in scenes_data.json
    ./test_vlm.py --scenes sample_videos/dune3_scenes/scenes_data.json \
        --provider ollama \
        --skip-summaries
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from vlm_integration import (
    BaseVLMClient,
    create_vlm_client,
    process_video_captions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test VLM integration against an existing scenes_data.json"
    )
    parser.add_argument(
        "--scenes",
        type=Path,
        required=True,
        help="Path to scenes_data.json",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "fireworks"],
        default=os.getenv("VLM_PROVIDER", "ollama"),
        help="VLM backend (default: ollama)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_MODEL") or os.getenv("FIREWORKS_MODEL"),
        help="Model name to use",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("FIREWORKS_API_KEY"),
        help="Fireworks API key (only needed for --provider fireworks)",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        help="Base URL for Ollama or Fireworks",
    )
    parser.add_argument(
        "--styles",
        nargs="+",
        default=["formal", "sarcastic", "humorous_tech", "humorous_non_tech"],
        help="Caption styles to generate",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to write generated captions JSON (default: print to stdout)",
    )
    parser.add_argument(
        "--max-image-size",
        type=int,
        default=int(os.getenv("VLM_MAX_IMAGE_SIZE", "512")),
        help="Resize longest image edge to this many pixels before sending",
    )
    parser.add_argument(
        "--skip-summaries",
        action="store_true",
        help="Skip per-scene VLM summaries and reuse existing 'summary' fields",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use a mock VLM client that returns placeholder text",
    )
    return parser.parse_args()


class MockVLMClient(BaseVLMClient):
    """Mock client for quick smoke tests without a real VLM."""

    def __init__(self, styles: list[str]):
        self._styles = styles

    def chat(
        self,
        system_prompt: str,
        user_text: str,
        images: list[str] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if "video scene understanding" in system_prompt:
            return "[Mock scene summary describing the visual content and audio context.]"
        if "creative video captioning" in system_prompt:
            return json.dumps({style: f"[Mock {style} caption.]" for style in self._styles})
        return ""


def main() -> int:
    args = parse_args()

    if not args.scenes.exists():
        print(f"ERROR: scenes file not found: {args.scenes}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("Running in dry-run mode with a mock VLM client...")
        client: BaseVLMClient = MockVLMClient(styles=args.styles)
    else:
        kwargs: dict[str, str | None] = {"base_url": args.base_url}
        if args.model:
            kwargs["model"] = args.model
        if args.api_key:
            kwargs["api_key"] = args.api_key
        client = create_vlm_client(provider=args.provider, **kwargs)
        print(f"Using {args.provider} provider with model: {client._model if hasattr(client, '_model') else args.model}")

    if args.skip_summaries:
        print("Skipping per-scene summaries; using existing 'summary' fields...")
        with open(args.scenes, "r", encoding="utf-8") as f:
            scenes = json.load(f)
        summaries = [scene.get("summary", "") for scene in scenes]
        if not any(summaries):
            print(
                "ERROR: no 'summary' fields found in scenes_data.json. "
                "Run without --skip-summaries first.",
                file=sys.stderr,
            )
            return 1
        from vlm_integration import (
            CAPTION_SYSTEM_PROMPT,
            build_caption_prompt,
            parse_caption_response,
        )

        user_text = build_caption_prompt(summaries, args.styles)
        response_text = client.chat(CAPTION_SYSTEM_PROMPT, user_text, max_tokens=1500)
        captions = parse_caption_response(response_text, args.styles)
    else:
        captions = process_video_captions(
            args.scenes,
            styles=args.styles,
            client=client,
            max_image_size=args.max_image_size,
        )

    print("\nGenerated captions:")
    print(json.dumps(captions, indent=2, ensure_ascii=False))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(captions, f, indent=2, ensure_ascii=False)
        print(f"\nCaptions written to: {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
