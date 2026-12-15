# Workflow Architecture & Engineering Deep Dive

This pipeline turns static storyboard slides and a script into a polished, lip-synced, artifact-repaired Full HD video using local consumer GPUs (e.g., 8 GB VRAM RTX 4060 / 5060).

## 5-Stage Pipeline

```mermaid
flowchart LR
    S1["1. Storyboard & Geometry\n(project.yaml, geometry.py)"] --> S2["2. TTS & Audio QA\n(voice_fix.py, narr_audit.py)"]
    S2 --> S3["3. Local GPU Generation\n(ComfyUI Wan 2.2 I2V / S2V)"]
    S3 --> S4["4. Artifact Repair\n(text_freeze, track_freeze, morph, clean_plate)"]
    S4 --> S5["5. Zero-Drift Assembly & HD\n(assembler, concat_parts, mix_bgm, Real-ESRGAN)"]
```

## Stage-by-Stage Summary

### Stage 1 — Storyboard & Unified Canvas Geometry (`geometry.py`)
- Every image is mapped onto a single canonical canvas coordinate system (`placement`, `frame_rect`, `to_canvas`).
- Mixed aspect ratios (e.g., 16:9 main scenes + 3:2 finale scenes) are fitted whole without cropping subjects' feet or heads; side bands are synthesized via Gaussian-blurred core extensions matching the rest of the deck.

### Stage 2 — Voice Preparation & Acoustic Audit (`audio/`)
- **`voice_fix.py`**: Resamples all takes with FFmpeg `soxr` (eliminating 24 kHz → 48 kHz Nyquist aliasing), trims stray leading/trailing clicks while preserving sync timestamps, fades abrupt neural-TTS cutoffs over 30 ms, applies a gentle high-shelf hiss filter to narrators, and levels active speech RMS to `-19 dBFS`.
- **`narr_audit.py`**: Measures pitch swing (semitones/sec), final-phrase pitch peak/span, and declarative drop using autocorrelation F0 tracking so you can generate 4–8 takes per line and pick the cleanest automatically.

### Stage 3 — Local GPU Video Generation (`generate/`)
- **Talking lines (Wan 2.2 S2V)**:
  - Prepend `1.0 s` of silence (`pad_speech_wav`) so frames `0–15` absorb Wan's first-latent decode blur; the assembler skips frames `0–15` cleanly.
  - For wide multi-person scenes, crop around the active speaker (`crop_speaker_region` -> 720×480) to give the face ~4× more VAE latent cells, then paste back smoothly (`closeup_paste.py`).
  - Trim trailing silent mouth-flapping frames automatically (`talk_tail.py`).
- **Narration scenes (Wan 2.2 I2V 14B GGUF Q4 + LightX2V 4-step)**:
  - **FLF (First-Last-Frame)** pins start/end frames to prevent face/style drift.
  - **Keyframe chaining** pins intermediate pieces to mid-pose frames (e.g., frame 40 of previous take) to eliminate 5-second pose looping back to the initial picture.
  - **Chain mode** leaves the end frame unpinned for walking/camera-pan shots.

### Stage 4 — AI Artifact Repair (`repair/`)
- **Static Text Freeze (`text_freeze.py`)**: Overlays crisp original text regions while matching each frame's slow illumination and backing off dynamically via a safety guard if a hand/person crosses the text.
- **Moving-Camera Track Freeze (`track_freeze.py`)**: Tracks panels against the original storyboard image via SIFT + RANSAC homography (never frame-to-frame, preventing drift when people pass) and warps unoccluded text lines cleanly.
- **Optical-Flow Smoothing & Brightness Leveling (`morph.py`)**: Uses bidirectional OpenCV DIS optical flow (Super SloMo formulation) across piece joins & same-picture cuts, removes mid-piece brightness swells (`level_piece`), and levels dark join dips (`level_join`).
- **Clean Plate (`clean_plate.py`)**: Builds a per-pixel median plate from moving footage to erase hallucinated passers-by or stray background artifacts.

### Stage 5 — Zero-Drift Assembly, BGM Ducking & HD Export (`assemble/`)
- **`assembler.py`**: Renders each segment with exact `n_frames * sample_rate // fps` audio samples, shifts S2V speech by `TALK_DELAY` (default 2 frames) to compensate for Wan S2V mouth lag, skips dead-still footage runs (`still_skip`), and supports smoothstep fade-through-black transition pauses (`pauses_before`).
- **`concat_parts.py`**: Joins multi-part edits without accumulating AAC priming drift (+24–36 ms per boundary in naive `-c copy` concat).
- **`mix_bgm.py`**: Loops BGM with equal-power crossfades and ducks smoothly under speech (`hold=0.4s`, `release=1.5s`) so music rises naturally during chapter pauses without pumping between words.
- **`export.py`**: Upscales clean no-label masters to Full HD 1080p via GPU `Real-ESRGAN x4plus` (with automatic 512 px tiled OOM fallback for 8 GB GPUs) or fast CPU FFmpeg Lanczos, plus 2-pass mobile export under 30 MiB.
