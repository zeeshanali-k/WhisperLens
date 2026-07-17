"""Fast one-shot video captioning implementation.

This package provides an alternative captioning path that sends a small number
of representative keyframes plus the full audio transcript to the VLM in a
single call per video. It lives alongside the original scene-by-scene
``vlm_integration`` module and is selected via the ``CAPTION_STRATEGY``
environment variable.
"""

from __future__ import annotations

from .generate import generate_results_one_shot

__all__ = ["generate_results_one_shot"]
