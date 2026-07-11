# Video Captioning Pipeline

Track 2 submission for the AMD Developer Hackathon (ACT II): a containerized video captioning agent that produces styled captions from video clips.

## Table of Contents

- [Tech Stack](#tech-stack)
- [Pipeline Flow](#pipeline-flow)
- [Project Layout](#project-layout)
- [Local Setup](#local-setup)
- [Configuration](#configuration)
- [Running the Full Pipeline](#running-the-full-pipeline)
- [Modular Testing](#modular-testing)
  - [Test only the VLM step](#test-only-the-vlm-step)
  - [Test only scene detection / ASR](#test-only-scene-detection--asr)
  - [Test whisper.cpp ASR independently](#test-whispercpp-asr-independently)
  - [Mock / dry-run tests](#mock--dry-run-tests)
- [Docker Submission](#docker-submission)
- [Notes and Gotchas](#notes-and-gotchas)

## Tech Stack

| Component | Library / Tool | Purpose |
|-----------|----------------|---------|
| Scene detection | [PySceneDetect](https://www.scenedetect.com/) (`scenedetect`) | Detect scene boundaries in video |
| Audio extraction / clipping | [FFmpeg](https://ffmpeg.org/) | Extract and clip audio per scene |
| Speech-to-text | [whisper.cpp](https://github.com/ggerganov/whisper.cpp) via `pywhispercpp` or CLI | Transcribe audio clips |
| Vision-Language Model | Ollama local model (default `gemma4:e2b`) or Fireworks AI OpenAI-compatible API | Summarize scenes from frames + transcript, generate styled captions |
| Image preprocessing | Pillow | Resize + base64 encode frames before sending to VLM |
| HTTP client | `requests` | Ollama `/api/chat` endpoint |
| OpenAI client | `openai` | Fireworks AI chat completions |
| Environment config | `python-dotenv` | `.env` support |
| Container runtime | Docker + Ollama | Submission image with model baked in |

## Pipeline Flow

```
/input/tasks.json
       │
       ▼
┌─────────────────┐
│  Download task  │
│  video URLs to  │  (sample_videos/)
│  sample_videos  │
└─────────────────┘
       │
       ▼
┌─────────────────┐     ┌──────────────────┐
│  Scene detect   │────▶│  Save 2 frames   │
│  (PySceneDetect)│     │  per scene       │
└─────────────────┘     └──────────────────┘
       │
       ▼
┌─────────────────┐     ┌──────────────────┐
│  Extract audio  │────▶│  Clip audio per  │
│  (FFmpeg)       │     │  scene (FFmpeg)  │
└─────────────────┘     └──────────────────┘
       │
       ▼
┌─────────────────┐
│  Transcribe     │
│  (whisper.cpp   │
│  → scenes_data) │
└─────────────────┘
       │
       ▼
┌──────────────────────────────────────────┐
│  VLM per-scene summary                   │
│  frames + transcript → summary           │
│  written back to scenes_data.json        │
└──────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────┐
│  VLM styled-caption generation           │
│  all summaries + requested styles        │
│  → /output/results.json                  │
└──────────────────────────────────────────┘
```

## Project Layout

```
.
├── audio_extraction.py          # Audio extraction, clipping, and whisper.cpp ASR
├── whisper_cpp_asr.py           # whisper.cpp ASR backend wrapper
├── test_whisper_cpp_asr.py      # Standalone whisper.cpp ASR test script
├── main.py                      # Full orchestration entry point
├── pipeline_log.py              # JSON timing/logger utility
├── requirements.txt             # Local Python dependencies (includes whisper.cpp)
├── requirements-docker.txt      # Docker Python dependencies (includes whisper.cpp, no PyTorch)
├── sample_videos/               # Local test videos (gitignored)
├── video.py                     # Scene cleanup helpers (black frames, short scenes)
├── video_captioning_pipeline.py # Scene detection pipeline
├── vlm_integration.py           # VLM clients (Ollama + Fireworks) and caption orchestration
├── test_vlm.py                  # Standalone VLM test script
├── Dockerfile                   # Submission Docker image
├── docker-compose.yml           # Local Docker test harness
├── docker/
│   ├── entrypoint.sh            # Container startup (Ollama + optional pipeline)
│   ├── pull_ollama_model.sh     # Pull Ollama model during Docker build
│   └── run_pipeline.sh          # Run pipeline on demand inside a container
├── .env.example                 # Example environment variables
└── .dockerignore
```

## Local Setup

1. Install Python 3.11+ and create a virtual environment.
2. Install FFmpeg and make sure `ffmpeg` is on `PATH`.
3. Install dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and fill in your settings.

## Configuration

All configuration is via environment variables (or `.env`):

| Variable | Default | Meaning |
|----------|---------|---------|
| `VLM_PROVIDER` | `ollama` | `ollama` or `fireworks` |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL |
| `OLLAMA_MODEL` | `llava` | Ollama model tag (e.g. `gemma4:e2b`) |
| `FIREWORKS_API_KEY` | — | API key for Fireworks |
| `FIREWORKS_BASE_URL` | `https://api.fireworks.ai/inference/v1` | Fireworks endpoint |
| `FIREWORKS_MODEL` | `accounts/fireworks/models/gemma3-4b-it` | Fireworks model path |
| `VLM_MAX_IMAGE_SIZE` | `512` | Longest edge for frames sent to VLM |
| `OLLAMA_REQUEST_TIMEOUT` | `600` | Timeout in seconds for Ollama `/api/chat` requests |
| `WHISPER_CPP_MODEL` | `base` | whisper.cpp GGML model file or built-in name |
| `WHISPER_CPP_BINDING` | `auto` | `auto`, `pywhispercpp`, `whisper-cpp-python`, or `cli` |
| `WHISPER_CPP_BIN` | — | Path to `whisper-cli`/`main` binary (required for `cli` binding) |
| `WHISPER_CPP_LANGUAGE` | `auto` | Language hint for whisper.cpp |
| `TASKS_PATH` | `input/tasks.json` | Hackathon tasks file |
| `RESULTS_PATH` | `output/results.json` | Output captions file |
| `AUTO_RUN_PIPELINE` | `0` | Set to `1` to run the pipeline automatically on container start |

The pipeline expects `TASKS_PATH` to point to a `tasks.json` file like this:

```json
[
  {
    "task_id": "v1",
    "video_url": "https://storage.example.com/clips/clip1.mp4",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
```

- `video_url` can be an `https://` URL (the pipeline downloads it) or a local path.
- `styles` is the list of caption styles to generate.

## Running the Full Pipeline

With a `input/tasks.json` file present:

```bash
python main.py
```

If `input/tasks.json` is missing, `main.py` creates a dev fallback from any `sample_videos/*.mp4` files.

Example `input/tasks.json`:

```json
[
  {
    "task_id": "v1",
    "video_url": "https://storage.example.com/clips/clip1.mp4",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
```

The output is written to `output/results.json`:

```json
[
  {
    "task_id": "v1",
    "captions": {
      "formal": "...",
      "sarcastic": "...",
      "humorous_tech": "...",
      "humorous_non_tech": "..."
    }
  }
]
```

## Modular Testing

You do **not** need to run the full pipeline to validate individual parts.

### Test only the VLM step

Use the standalone `test_vlm.py` script with an existing `scenes_data.json`:

```bash
# Dry-run test with a mock VLM (no model required)
./test_vlm.py \
  --scenes sample_videos/dune3_scenes/scenes_data.json \
  --dry-run

# Test with local Ollama
./test_vlm.py \
  --scenes sample_videos/dune3_scenes/scenes_data.json \
  --provider ollama \
  --model gemma4:e2b

# Test with Fireworks
./test_vlm.py \
  --scenes sample_videos/dune3_scenes/scenes_data.json \
  --provider fireworks \
  --model accounts/fireworks/models/gemma3-4b-it \
  --api-key $FIREWORKS_API_KEY

# Skip re-summarizing scenes and only test final styled-caption generation
./test_vlm.py \
  --scenes sample_videos/dune3_scenes/scenes_data.json \
  --provider ollama \
  --model gemma4:e2b \
  --skip-summaries

# Custom styles and output file
./test_vlm.py \
  --scenes sample_videos/dune3_scenes/scenes_data.json \
  --provider ollama \
  --model gemma4:e2b \
  --styles formal sarcastic \
  --output /tmp/captions.json
```

After a successful run, the `scenes_data.json` is updated in-place with a `summary` field for each scene.

### Test only scene detection / ASR

Generate a fresh `scenes_data.json` for a single video:

```bash
python -c "
import video_captioning_pipeline as vcp
from audio_extraction import extract_audio, clip_audio_for_scenes, build_scenes_data
from video import Video, read_scene_list

video = Video('sample_videos/dune3.mp4', 'Dune test')
vcp.process_video(video.path, 'sample_videos/dune3_scenes')
audio = extract_audio(video.path, 'sample_videos/dune3.ogg')
scenes = read_scene_list('sample_videos/dune3_scenes/scenes_list.csv')
if audio:
    clip_audio_for_scenes(audio, 'sample_videos/dune3_scenes', scenes)
else:
    build_scenes_data('sample_videos/dune3_scenes', scenes)
"
```

If a video has no audio track, the pipeline still creates `scenes_data.json` with `audio_clip: null`, an empty `transcription` string, and an empty `transcription_segments` list. The VLM step then summarises scenes from frames only.

Each scene entry contains:

- `scene_number`, `start_timecode`, `end_timecode`
- `images`: relative paths to the saved preview frames
- `audio_clip`: relative path to the clipped audio, or `null`
- `transcription`: plain-text transcript of the clipped audio
- `transcription_segments`: list of `{text, start, end}` objects for timestamped utterances
- `language`: detected language code (e.g. `en`)
- `summary`: VLM-generated scene summary (added by the VLM step)

### Test whisper.cpp ASR

The pipeline now uses `whisper.cpp` (via `pywhispercpp` or a CLI binary) as its only ASR backend. The module `whisper_cpp_asr.py` wraps the backend and is also useful for standalone ASR testing.

Install the dependencies:

```bash
pip install -r requirements.txt
```

Two backends are supported, and you can switch between them with the
``WHISPER_CPP_BINDING`` environment variable:

| Backend | How to enable | Notes |
|---------|---------------|-------|
| ``pywhispercpp`` (recommended) | Default on macOS / auto. Set ``WHISPER_CPP_BINDING=pywhispercpp``. | Usually builds cleanly on macOS (Apple Silicon + Intel) and Linux. |
| ``whisper-cpp-python`` | Set ``WHISPER_CPP_BINDING=whisper-cpp-python``. | Older PyPI release; often fails to build on modern macOS / CMake. Not recommended for M2. |
| CLI | Set ``WHISPER_CPP_BINDING=cli`` and ``WHISPER_CPP_BIN=/path/to/whisper-cli``. | Works everywhere whisper.cpp compiles, including the amd64 Docker image. |

On macOS (including M2), ``pywhispercpp`` is the easiest path. Download a built-in GGML model and transcribe an existing audio file:

```bash
./test_whisper_cpp_asr.py sample_videos/test_sound.ogg \
  --model base \
  --download-model
```

If you want to force the CLI backend instead:

```bash
WHISPER_CPP_BINDING=cli WHISPER_CPP_BIN=/path/to/whisper-cli \
./test_whisper_cpp_asr.py sample_videos/test_sound.ogg
```

Extract audio from a video first, then transcribe the full track:

```bash
./test_whisper_cpp_asr.py sample_videos/clip1.mp4 \
  --extract-audio \
  --model small \
  --download-model
```

Transcribe per-scene clips using an existing `scenes_list.csv`:

```bash
./test_whisper_cpp_asr.py sample_videos/dune3.mp4 \
  --extract-audio \
  --scenes sample_videos/dune3_scenes/scenes_list.csv \
  --model base \
  --download-model \
  --output /tmp/whisper_cpp_test.json
```

Use a custom model file or compiled binary:

```bash
WHISPER_CPP_MODEL=/path/to/ggml-large-v3.bin \
WHISPER_CPP_BIN=/path/to/whisper-cli \
WHISPER_CPP_BINDING=cli \
./test_whisper_cpp_asr.py sample_videos/test_sound.ogg
```

The module returns a dict shaped like openai-whisper (`text`, `segments`, `language`). `audio_extraction.py` now uses this module internally, so `scenes_data.json` also stores a structured `transcription_segments` list for each scene.

### Mock / dry-run tests

The repository smoke tests use a mock VLM client. To run a quick sanity check without any model:

```bash
./test_vlm.py --scenes sample_videos/dune3_scenes/scenes_data.json --dry-run --output /tmp/mock_captions.json
```

This verifies:
- JSON loading / writing
- Image encoding
- Prompt construction
- Response parsing
- `summary` field injection
- Output schema

## Docker Submission

### Build

The default image uses **whisper.cpp** via `pywhispercpp` for ASR. No GPU-specific PyTorch wheel is required for speech recognition. If you still need PyTorch for other reasons, install it separately.

```bash
docker buildx build \
  --platform linux/amd64 \
  --tag your-registry/video-captioning:latest \
  --build-context ollama=/Volumes/Lexar/AI/Ollama \
  --build-context ollamabin=/path/to/ollama-linux-amd64.tar.zst \
  --build-context whispercpp=/path/to/ggml/models \
  --build-arg OLLAMA_MODEL=qwen3-vl:8b \
  --build-arg WHISPER_CPP_MODEL=ggml-base.bin \
  --push .
```

The `ollamabin` build context should point to the directory containing `ollama-linux-amd64.tar.zst`. The `whispercpp` build context should contain the GGML model file specified by `WHISPER_CPP_MODEL`. Large vendored files are mounted from separate build contexts so they do not bloat the final image layer.

### GPU passthrough

AMD ROCm:

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
  -v $(pwd)/input:/input \
  -v $(pwd)/output:/output \
  your-registry/video-captioning:latest
```

NVIDIA CUDA:

```bash
docker run --rm --gpus all \
  -v $(pwd)/input:/input \
  -v $(pwd)/output:/output \
  your-registry/video-captioning:latest
```

### Runtime fallback

Because ASR now uses whisper.cpp instead of PyTorch, there is no GPU-vendor runtime fallback for speech recognition. If you install PyTorch separately, manage its wheel index at build time.

### Local setup-only mode

```bash
# Start container and keep it alive
docker run -d --name captioning \
  -v $(pwd)/input:/input \
  -v $(pwd)/output:/output \
  your-registry/video-captioning:latest

# Mount or push hidden videos, then trigger the pipeline manually
docker exec captioning /app/docker/run_pipeline.sh
```

### Submission mode (auto-run)

The hackathon harness expects the container to write `/output/results.json` before exiting. The harness will:

1. Mount a directory containing `tasks.json` at `/input`
2. Mount an empty output directory at `/output`
3. Run the container and wait for `/output/results.json` to appear

**You do not need to put hidden evaluation videos inside your image.** The `tasks.json` provided by the judges contains `video_url` fields with public URLs. The container downloads those videos on startup, processes them, writes the results, and exits.

Enable auto-run at runtime:

```bash
docker run --rm \
  --platform linux/amd64 \
  -e AUTO_RUN_PIPELINE=1 \
  -e VLM_PROVIDER=ollama \
  -e OLLAMA_MODEL=qwen3-vl:8b \
  -e WHISPER_CPP_MODEL=ggml-base.bin \
  -v $(pwd)/input:/input \
  -v $(pwd)/output:/output \
  your-registry/video-captioning:latest
```

Or bake `AUTO_RUN_PIPELINE=1` into the image at build time (recommended for submission):

```bash
docker buildx build \
  --platform linux/amd64 \
  --tag your-registry/video-captioning:latest \
  --build-context ollama=/Volumes/Lexar/AI/Ollama \
  --build-context whispercpp=/path/to/ggml/models \
  --build-arg AUTO_RUN_PIPELINE=1 \
  --build-arg OLLAMA_MODEL=qwen3-vl:8b \
  --build-arg WHISPER_CPP_MODEL=ggml-base.bin \
  --push .
```

When `AUTO_RUN_PIPELINE=1` is baked in, the submission run is simply:

```bash
docker run --rm \
  --platform linux/amd64 \
  -v /path/to/input:/input \
  -v /path/to/output:/output \
  your-registry/video-captioning:latest
```

### Providing external videos

For the hackathon, the harness provides `tasks.json` at `/input/tasks.json`. If you want to test locally with your own videos:

1. Create `input/tasks.json` in the current directory:

   ```json
   [
     {
       "task_id": "v1",
       "video_url": "https://example.com/video.mp4",
       "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
     }
   ]
   ```

2. Mount that directory to `/input` and an output directory to `/output`:

   ```bash
   mkdir -p input output
   docker run --rm \
     --platform linux/amd64 \
     -e AUTO_RUN_PIPELINE=1 \
     -e OLLAMA_MODEL=qwen3-vl:8b \
     -e WHISPER_CPP_MODEL=ggml-base.bin \
     -v $(pwd)/input:/input \
     -v $(pwd)/output:/output \
     your-registry/video-captioning:latest
   ```

3. Results will be written to `output/results.json`.

### Run locally with videos already inside the image

If your videos are in `sample_videos/` and you want to process them without downloading, create `input/tasks.json` with local paths relative to the project root:

```json
[
  {
    "task_id": "v1",
    "video_url": "sample_videos/clip1.mp4",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
```

Then mount the entire project into the container:

```bash
docker run --rm \
  --platform linux/amd64 \
  -e AUTO_RUN_PIPELINE=1 \
  -e OLLAMA_MODEL=qwen3-vl:8b \
  -e WHISPER_CPP_MODEL=ggml-base.bin \
  -v $(pwd):/app \
  -v $(pwd)/output:/output \
  your-registry/video-captioning:latest
```

### Docker Compose

```bash
# Setup-only container for manual testing
docker compose up --build -d

# Trigger pipeline inside the running container
docker compose exec video-captioning /app/docker/run_pipeline.sh
```

## Notes and Gotchas

- **Image size limit**: the submission image must not exceed 10 GB. The Dockerfile removes build tools after package installation, drops CUDA-only Ollama runners (keeps CPU and ROCm), and deletes the vendored Ollama archive after extraction. If the image is still too large, use a smaller Ollama quantization or a smaller whisper.cpp model.
- **Model download**: the Dockerfile bakes both the whisper.cpp GGML model and the Ollama VLM model into the image so the container does not need network access at runtime.
- **Apple Silicon builds**: always use `--platform linux/amd64`; the judging VM runs on AMD64.
- **Auto-run warning**: the default entrypoint keeps the container alive (`AUTO_RUN_PIPELINE=0`). The final submitted image must set `AUTO_RUN_PIPELINE=1` or the harness will time out without producing `results.json`.
- **FFmpeg**: `audio_extraction.py` uses the `ffmpeg` binary found on `PATH`. In the Docker image this is the system `ffmpeg`.
- **No-audio videos**: the pipeline handles videos without audio by creating `scenes_data.json` with `audio_clip: null` and empty transcriptions. The VLM summaries are generated from frames only.
