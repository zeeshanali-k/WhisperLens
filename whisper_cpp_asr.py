"""ASR module backed by whisper.cpp.

This module is the primary ASR backend for the pipeline. It replaces the
previous openai-whisper integration and supports both Python bindings and a
compiled whisper.cpp CLI binary.

Two execution paths are supported:

1. Python binding: ``pip install pywhispercpp`` (recommended, works on macOS)
2. CLI fallback: a compiled ``whisper-cli`` (or legacy ``main``) binary from
   whisper.cpp. Set ``WHISPER_CPP_BIN`` to point at the binary.

Environment variables
---------------------
WHISPER_CPP_MODEL
    Path to a whisper.cpp GGML/GGUF model file, or a built-in model name
    such as ``tiny``, ``base``, ``small``, ``medium``, ``large-v3`` used
    for automatic downloads. Defaults to ``ggml-base.bin`` in the project
    root.
WHISPER_CPP_BIN
    Optional path to the whisper.cpp CLI binary. If unset, the module looks
    for ``whisper-cli`` or ``main`` on PATH.
WHISPER_CPP_LANGUAGE
    Default language passed to whisper.cpp (e.g. ``en``, ``auto``).
WHISPER_CPP_BINDING
    Preferred Python binding backend: ``auto`` (default), ``pywhispercpp``,
    ``whisper-cpp-python``, or ``cli``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Any


WHISPER_CPP_MODEL = os.getenv("WHISPER_CPP_MODEL", "ggml-base.bin")
WHISPER_CPP_BIN = os.getenv("WHISPER_CPP_BIN", "")
WHISPER_CPP_LANGUAGE = os.getenv("WHISPER_CPP_LANGUAGE", "auto")
# Preferred Python binding backend. Options:
#   "auto"              - try pywhispercpp first, then whisper-cpp-python
#   "pywhispercpp"      - use pywhispercpp only
#   "whisper-cpp-python"- use whisper-cpp-python only
#   "cli"               - skip Python bindings and use the CLI binary
WHISPER_CPP_BINDING = os.getenv("WHISPER_CPP_BINDING", "auto").lower()

# Built-in whisper.cpp model names mapped to their default GGML filenames.
# The user is expected to download the actual weights separately; helper
# functions below can do that via huggingface.co/ggerganov/whisper.cpp
_BUILTIN_MODELS = {
    "tiny": "ggml-tiny.bin",
    "tiny.en": "ggml-tiny.en.bin",
    "base": "ggml-base.bin",
    "base.en": "ggml-base.en.bin",
    "small": "ggml-small.bin",
    "small.en": "ggml-small.en.bin",
    "medium": "ggml-medium.bin",
    "medium.en": "ggml-medium.en.bin",
    "large-v1": "ggml-large-v1.bin",
    "large-v2": "ggml-large-v2.bin",
    "large-v3": "ggml-large-v3.bin",
    "large-v3-turbo": "ggml-large-v3-turbo.bin",
}


class WhisperCppModel:
    """Lightweight wrapper around a whisper.cpp model.

    The wrapper lazily loads either the ``whisper-cpp-python`` binding or a
    whisper.cpp CLI binary. If a Python binding is available it is preferred
    because it avoids spawning a subprocess per transcription.
    """

    def __init__(
        self,
        model_path: str | Path,
        bin_path: str | Path | None = None,
        binding: str | None = None,
    ):
        self.model_path = Path(model_path).expanduser().resolve()
        self.bin_path = bin_path
        self.binding = (binding or WHISPER_CPP_BINDING).lower()
        self._py_model: Any = None
        self._py_backend: str | None = None
        self._bin_checked = False

    def __repr__(self) -> str:  # pragma: no cover
        return f"{self.__class__.__name__}(model={self.model_path}, bin={self.bin_path}, binding={self.binding})"

    def _load_python_binding(self) -> Any:
        """Try importing and loading a whisper.cpp Python binding.

        Order is controlled by ``WHISPER_CPP_BINDING``:
        * "auto"              -> pywhispercpp first, then whisper-cpp-python
        * "pywhispercpp"      -> pywhispercpp only
        * "whisper-cpp-python"-> whisper-cpp-python only
        * "cli"               -> skip bindings entirely
        """
        if self._py_model is not None:
            return self._py_model

        if self.binding == "cli":
            return None

        if not self.model_path.exists():
            raise FileNotFoundError(f"whisper.cpp model not found: {self.model_path}")

        attempts: list[tuple[str, callable]] = []
        if self.binding in ("auto", "pywhispercpp"):
            attempts.append(("pywhispercpp", self._load_pywhispercpp))
        if self.binding in ("auto", "whisper-cpp-python"):
            attempts.append(("whisper-cpp-python", self._load_whisper_cpp_python))

        last_error: Exception | None = None
        for backend_name, loader in attempts:
            try:
                self._py_model = loader()
                self._py_backend = backend_name
                return self._py_model
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                warnings.warn(f"{backend_name} load failed: {exc}")

        if self.binding == "auto":
            return None
        msg = f"Could not load requested binding '{self.binding}'"
        if last_error:
            msg += f": {last_error}"
        raise RuntimeError(msg)

    def _load_pywhispercpp(self) -> Any:
        """Load the pywhispercpp binding."""
        from pywhispercpp.model import Model

        print(f"Loading whisper.cpp model (pywhispercpp): {self.model_path}")
        return Model(str(self.model_path))

    def _load_whisper_cpp_python(self) -> Any:
        """Load the whisper-cpp-python binding."""
        from whisper_cpp_python import Whisper

        print(f"Loading whisper.cpp model (whisper-cpp-python): {self.model_path}")
        return Whisper(str(self.model_path))
        """Locate the whisper.cpp CLI binary."""
        if self.bin_path:
            return str(Path(self.bin_path).expanduser().resolve())
        if self._bin_checked:
            return None
        self._bin_checked = True
        for name in ("whisper-cli", "main"):
            path = shutil.which(name)
            if path:
                self.bin_path = path
                return path
        return None

    def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None,
        output_json: bool = True,
        print_progress: bool = False,
        **params: Any,
    ) -> dict[str, Any]:
        """Transcribe an audio file and return a dict compatible with openai-whisper.

        The returned dict has keys ``text``, ``segments``, and ``language`` so
        that callers written against ``audio_extraction.clip_asr`` can switch
        over with minimal changes.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        py_model = self._load_python_binding()
        if py_model is not None:
            backend = self._py_backend or "python-binding"
            return _transcribe_with_python_binding(
                py_model, audio_path, backend=backend, language=language, **params
            )

        bin_path = self._find_binary()
        if bin_path:
            return _transcribe_with_cli(
                bin_path,
                self.model_path,
                audio_path,
                language=language,
                output_json=output_json,
                print_progress=print_progress,
                **params,
            )

        raise RuntimeError(
            "No whisper.cpp backend available. Either:\n"
            "  1) pip install pywhispercpp, or\n"
            "  2) pip install whisper-cpp-python, or\n"
            "  3) set WHISPER_CPP_BIN to a compiled whisper-cli/main binary."
        )


def _transcribe_with_python_binding(
    model: Any,
    audio_path: Path,
    backend: str = "python-binding",
    language: str | None = None,
    **params: Any,
) -> dict[str, Any]:
    """Transcribe using whichever whisper.cpp Python binding was loaded."""
    lang = language or WHISPER_CPP_LANGUAGE

    if backend == "pywhispercpp":
        return _transcribe_with_pywhispercpp(model, audio_path, language=lang, **params)

    return _transcribe_with_whisper_cpp_python(model, audio_path, language=lang, **params)


def _transcribe_with_pywhispercpp(
    model: Any,
    audio_path: Path,
    language: str | None = None,
    **params: Any,
) -> dict[str, Any]:
    """Transcribe using the pywhispercpp binding.

    pywhispercpp.model.Model.transcribe() returns a list of Segment objects
    with ``text``, ``start``, ``end`` attributes.
    """
    lang = language or WHISPER_CPP_LANGUAGE
    kwargs = {"language": lang}
    if "n_threads" in params:
        kwargs["n_threads"] = params["n_threads"]

    segments = model.transcribe(str(audio_path), **kwargs)

    segments_out: list[dict[str, Any]] = []
    full_text_parts: list[str] = []

    for seg in segments:
        text = getattr(seg, "text", str(seg)).strip()
        if not text:
            continue
        start = getattr(seg, "start", 0.0)
        end = getattr(seg, "end", 0.0)
        segments_out.append({"text": text, "start": start, "end": end})
        full_text_parts.append(text)

    return {
        "text": " ".join(full_text_parts).strip(),
        "segments": segments_out,
        "language": lang,
    }


def _transcribe_with_whisper_cpp_python(
    model: Any,
    audio_path: Path,
    language: str | None = None,
    **params: Any,
) -> dict[str, Any]:
    """Transcribe using the whisper-cpp-python binding.

    Note: this binding is old and often fails to build on modern macOS / CMake.
    It is kept as an alternative; pywhispercpp is preferred on macOS.
    """
    lang = language or WHISPER_CPP_LANGUAGE
    kwargs = {"language": lang, **params}
    # The binding's transcribe() returns either a string or a structured object
    # depending on the version. Try both shapes.
    result = model.transcribe(str(audio_path), **kwargs)

    text = ""
    segments: list[dict[str, Any]] = []

    if isinstance(result, str):
        text = result.strip()
    elif isinstance(result, dict):
        text = (result.get("text") or "").strip()
        segments = result.get("segments", [])
    elif hasattr(result, "text"):
        text = result.text.strip()
        segments = getattr(result, "segments", [])
    else:
        text = str(result).strip()

    if not segments and text:
        segments = [{"text": text, "start": 0.0, "end": 0.0}]

    return {
        "text": text,
        "segments": segments,
        "language": lang,
    }


def _transcribe_with_cli(
    bin_path: str,
    model_path: Path,
    audio_path: Path,
    language: str | None = None,
    output_json: bool = True,
    print_progress: bool = False,
    **params: Any,
) -> dict[str, Any]:
    """Transcribe using a whisper.cpp CLI binary."""
    if not Path(bin_path).exists():
        raise FileNotFoundError(f"whisper.cpp binary not found: {bin_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"whisper.cpp model not found: {model_path}")

    lang = language or WHISPER_CPP_LANGUAGE
    output_dir = Path(audio_path).parent
    base_name = Path(audio_path).stem
    json_path = output_dir / f"{base_name}.whisper_cpp.json"

    cmd = [
        bin_path,
        "--model", str(model_path),
        "--file", str(audio_path),
        "--output-json",
        "--output-file", str(output_dir / base_name),
        "--language", lang,
    ]
    if print_progress:
        cmd.append("--print-progress")

    # whisper.cpp supports many params; expose common ones.
    for key, value in params.items():
        flag = _python_param_to_cli_flag(key)
        if flag and value is not None:
            cmd.extend([flag, str(value)])

    print(f"Running whisper.cpp CLI: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"whisper.cpp CLI failed (exit {result.returncode}):\n{result.stderr}"
        )

    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # whisper.cpp JSON layout: {"transcription": [{"timestamps": {"from": "...", "to": "..."}, "offsets": {...}, "text": "..."}]}
        return _normalize_whisper_cpp_json(raw, lang)

    # Some whisper.cpp builds may not write JSON if the audio format is
    # unsupported. Fall back to plain text output if it exists.
    txt_path = output_dir / f"{base_name}.txt"
    if txt_path.exists():
        text = txt_path.read_text(encoding="utf-8").strip()
        return {
            "text": text,
            "segments": [{"text": text, "start": 0.0, "end": 0.0}],
            "language": lang,
        }

    raise RuntimeError(
        "whisper.cpp CLI completed but produced no output files. "
        f"stderr:\n{result.stderr}"
    )


def _python_param_to_cli_flag(name: str) -> str | None:
    """Map a few common Python-style kwargs to whisper.cpp CLI flags."""
    mapping = {
        "beam_size": "--beam-size",
        "best_of": "--best-of",
        "temperature": "--temperature",
        "translate": "--translate",
        "max_len": "--max-len",
        "split_on_word": "--split-on-word",
    }
    return mapping.get(name)


def _normalize_whisper_cpp_json(raw: dict[str, Any], language: str) -> dict[str, Any]:
    """Convert whisper.cpp JSON output to an openai-whisper-shaped dict."""
    segments_out: list[dict[str, Any]] = []
    full_text_parts: list[str] = []

    for entry in raw.get("transcription", []):
        text = entry.get("text", "").strip()
        if not text:
            continue
        timestamps = entry.get("timestamps", {})
        start = _timecode_to_seconds(timestamps.get("from", "0:00:00.000"))
        end = _timecode_to_seconds(timestamps.get("to", "0:00:00.000"))
        segments_out.append({
            "text": text,
            "start": start,
            "end": end,
        })
        full_text_parts.append(text)

    return {
        "text": " ".join(full_text_parts).strip(),
        "segments": segments_out,
        "language": language,
    }


def _timecode_to_seconds(tc: str) -> float:
    """Parse whisper.cpp timecodes like '0:00:00.300' to seconds."""
    parts = tc.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(parts[0])


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def resolve_model_path(model: str | Path | None = None) -> Path:
    """Resolve a whisper.cpp model reference to an absolute file path.

    * If ``model`` is an existing file path, return it.
    * If ``model`` is a built-in name (e.g. ``base``), map it to the default
      GGML filename in the project root.
    * Otherwise fall back to ``WHISPER_CPP_MODEL``.
    """
    name = model or WHISPER_CPP_MODEL
    path = Path(name).expanduser()
    if path.exists():
        return path.resolve()

    if name in _BUILTIN_MODELS:
        return (Path.cwd() / _BUILTIN_MODELS[name]).resolve()

    return (Path.cwd() / name).resolve()


def load_whisper_cpp_model(
    model_path_or_name: str | Path | None = None,
    bin_path: str | Path | None = None,
) -> WhisperCppModel:
    """Load a whisper.cpp model, returning a reusable wrapper.

    Parameters
    ----------
    model_path_or_name
        Path to a GGML/GGUF model file, or a built-in name such as ``tiny``,
        ``base``, ``small``, ``medium``, ``large-v3``. Defaults to the value
        of the ``WHISPER_CPP_MODEL`` environment variable.
    bin_path
        Optional path to the whisper.cpp CLI binary. Defaults to the value of
        the ``WHISPER_CPP_BIN`` environment variable.
    """
    resolved = resolve_model_path(model_path_or_name)
    if not resolved.exists():
        warnings.warn(
            f"whisper.cpp model not found at {resolved}. "
            f"Run download_builtin_model('{model_path_or_name or 'base'}') to fetch it."
        )
    return WhisperCppModel(resolved, bin_path=bin_path)


def transcribe_audio(
    audio_path: str | Path,
    model: WhisperCppModel | None = None,
    language: str | None = None,
    **params: Any,
) -> dict[str, Any]:
    """Transcribe an audio file with whisper.cpp.

    Returns a dict with ``text``, ``segments``, and ``language`` keys.
    """
    whisper_model = model or load_whisper_cpp_model()
    return whisper_model.transcribe(audio_path, language=language, **params)


def clip_asr(
    audio_path: str | Path,
    output_path: str | Path | None = None,
    model: WhisperCppModel | None = None,
) -> str:
    """Run ASR on a single audio clip and return the transcript string.

    This mirrors ``audio_extraction.clip_asr`` so it can be used as a drop-in
    replacement during testing.

    Parameters
    ----------
    audio_path
        Path to the audio clip.
    output_path
        Optional path to write the transcript text.
    model
        Optional loaded ``WhisperCppModel`` instance.

    Returns
    -------
    str
        The transcript text.
    """
    result = transcribe_audio(audio_path, model=model)
    language = result.get("language", "unknown")
    print(f"Detected language: {language}")
    transcript = "\n".join(
        segment.get("text", "").strip() for segment in result.get("segments", [])
    )
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(transcript)
    return transcript


def download_builtin_model(
    name: str = "base",
    dest_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Download a built-in whisper.cpp GGML model from Hugging Face.

    Parameters
    ----------
    name
        Built-in model name, e.g. ``tiny``, ``base``, ``small``, ``medium``,
        ``large-v3``.
    dest_dir
        Directory to save the model in. Defaults to the project root.
    force
        If True, re-download even if the file already exists.

    Returns
    -------
    Path
        Path to the downloaded model file.
    """
    if name not in _BUILTIN_MODELS:
        raise ValueError(
            f"Unknown built-in model '{name}'. Choose one of: "
            f"{', '.join(_BUILTIN_MODELS)}"
        )

    filename = _BUILTIN_MODELS[name]
    dest = Path(dest_dir or Path.cwd()) / filename
    if dest.exists() and not force:
        print(f"Model already present: {dest}")
        return dest

    url = f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{filename}"
    print(f"Downloading {url} -> {dest}")
    try:
        import requests
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    except Exception as exc:
        raise RuntimeError(f"Failed to download model from {url}: {exc}") from exc

    print(f"Saved model: {dest}")
    return dest


def pick_whisper_cpp_device() -> str:
    """Return a friendly device label for logging.

    This mirrors ``audio_extraction.pick_whisper_device`` for consistency.
    Unlike the openai-whisper helper, this does not import PyTorch: it only
    reports the CPU label because whisper.cpp itself must be compiled with the
    appropriate backend (CUDA, OpenCL, Vulkan, CoreML, etc.) to use
    acceleration. The actual runtime device is determined by the whisper.cpp
    build flags and environment, not by this module.
    """
    return "cpu"


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python whisper_cpp_asr.py <audio_file> [model_name_or_path]")
        sys.exit(1)

    audio_file = sys.argv[1]
    model_arg = sys.argv[2] if len(sys.argv) > 2 else None

    m = load_whisper_cpp_model(model_arg)
    print(clip_asr(audio_file, model=m))
