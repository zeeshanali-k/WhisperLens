# AI Slide Generation Prompt — Video Captioning Pipeline

Create a 6-slide hackathon pitch deck for "Video Captioning Pipeline" (AMD Developer Hackathon ACT II, Track 2). Dark theme with AMD red/orange accents.

Slides:
1. **Title** — "Video Captioning Pipeline" — containerized AI agent that watches, listens, and captions scenes in multiple styles.
2. **Problem** — Manual captioning doesn't scale; videos have many scenes with different tone and context; style-specific captions are expensive.
3. **Solution** — Download video → detect scenes (PySceneDetect) → extract audio clips (FFmpeg) → transcribe (whisper.cpp) → summarize scenes with VLM (frames + transcript) → generate styled captions (formal, sarcastic, humorous_tech, humorous_non_tech).
4. **Tech Stack** — PySceneDetect, FFmpeg, whisper.cpp, Ollama/Fireworks VLM, Python, Docker.
5. **Why It Works** — Scene-aware, multimodal, offline-ready Docker image under 10 GB, runs end-to-end with one `docker run` producing `/output/results.json`.
6. **Closing** — "Watch. Listen. Caption." with the command `docker run -v ./input:/input -v ./output:/output <image>`.

Style: technical, confident, clean. Include icons/flowcharts, code blocks, and a split film/code visual.
