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
  - [Mock / dry-run tests](#mock--dry-run-tests)
- [Docker Submission](#docker-submission)
- [Notes and Gotchas](#notes-and-gotchas)

## Tech Stack

| Component | Library / Tool | Purpose |
|-----------|----------------|---------|
| Scene detection | [PySceneDetect](https://www.scenedetect.com/) (`scenedetect`) | Detect scene boundaries in video |
| Audio extraction / clipping | [FFmpeg](https://ffmpeg.org/) | Extract and clip audio per scene |
| Speech-to-text | [openai-whisper](https://github.com/openai/whisper) | Transcribe audio clips |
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
│  (openai-whisper│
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
├── audio_extraction.py          # Audio extraction, clipping, and OpenAI Whisper ASR
├── main.py                      # Full orchestration entry point
├── pipeline_log.py              # JSON timing/logger utility
├── requirements.txt             # Local Python dependencies
├── requirements-docker.txt      # PyTorch-agnostic Docker dependencies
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
| `WHISPER_MODEL_SIZE` | `large-v3` | Whisper ASR model |
| `TASKS_PATH` | `input/tasks.json` | Hackathon tasks file |
| `RESULTS_PATH` | `output/results.json` | Output captions file |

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

If a video has no audio track, the pipeline still creates `scenes_data.json` with `audio_clip: null` and an empty `transcription` string. The VLM step then summarises scenes from frames only.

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

The default image uses **ROCm 6.2** PyTorch for AMD GPUs.

```bash
docker buildx build \
  --platform linux/amd64 \
  --tag your-registry/video-captioning:latest \
  --build-arg OLLAMA_MODEL=gemma4:e2b \
  --build-arg WHISPER_MODEL_SIZE=large-v3 \
  --push .
```

Build for other backends by overriding `TORCH_INDEX_URL`:

```bash
# NVIDIA (CUDA 12.4)
docker buildx build \
  --platform linux/amd64 \
  --tag your-registry/video-captioning:cuda \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 \
  --build-arg OLLAMA_MODEL=gemma4:e2b \
  --push .

# CPU-only
docker buildx build \
  --platform linux/amd64 \
  --tag your-registry/video-captioning:cpu \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
  --build-arg OLLAMA_MODEL=gemma4:e2b \
  --push .
```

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

If the image was built for one GPU vendor but runs on another, set `TORCH_RUNTIME_FALLBACK=1` to reinstall the matching PyTorch wheel at runtime (requires network):

```bash
docker run --rm -e TORCH_RUNTIME_FALLBACK=1 --gpus all \
  -v $(pwd)/input:/input \
  -v $(pwd)/output:/output \
  your-registry/video-captioning:latest
```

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

The hackathon harness expects the container to write `/output/results.json` before exiting. Enable auto-run:

```bash
docker run --rm \
  -e AUTO_RUN_PIPELINE=1 \
  -v $(pwd)/input:/input \
  -v $(pwd)/output:/output \
  your-registry/video-captioning:latest
```

Or build with `AUTO_RUN_PIPELINE=1` baked in:

```bash
docker buildx build \
  --platform linux/amd64 \
  --tag your-registry/video-captioning:latest \
  --build-arg AUTO_RUN_PIPELINE=1 \
  --build-arg OLLAMA_MODEL=gemma4:e2b \
  --push .
```

### Docker Compose

```bash
# Setup-only container for manual testing
docker compose up --build -d

# Trigger pipeline inside the running container
docker compose exec video-captioning /app/docker/run_pipeline.sh
```

## Notes and Gotchas

- **Image size limit**: the submission image must not exceed 10 GB. If it is too large, try a smaller Whisper model (`medium` or `small`) or a smaller Ollama quantization.
- **Model download**: the Dockerfile bakes both the OpenAI Whisper ASR model and the Ollama VLM model into the image so the container does not need network access at runtime.
- **Apple Silicon builds**: always use `--platform linux/amd64`; the judging VM runs on AMD64.
- **Auto-run warning**: the default entrypoint keeps the container alive (`AUTO_RUN_PIPELINE=0`). The final submitted image must set `AUTO_RUN_PIPELINE=1` or the harness will time out without producing `results.json`.
- **FFmpeg**: `audio_extraction.py` uses the `ffmpeg` binary found on `PATH`. In the Docker image this is the system `ffmpeg`.
- **No-audio videos**: the pipeline handles videos without audio by creating `scenes_data.json` with `audio_clip: null` and empty transcriptions. The VLM summaries are generated from frames only.
