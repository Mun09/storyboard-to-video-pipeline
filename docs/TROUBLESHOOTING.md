# Real-World Troubleshooting Guide

Every fix built into this repository came from solving real production defects on long-form (10–15 min) AI storyboard videos. Here is what breaks in naive pipelines and how this repo fixes it.

| Symptom | Root Cause | Built-in Fix |
|---|---|---|
| **First 2 frames of talking clips are blurry / ghosted** | Wan S2V duplicates/decodes the first latent block with artifacts in frames 0–1. | Prepend `1.0 s` silence (`pad_speech_wav`) before S2V generation and set `s2v_skip_frames: 16` in `project.yaml`. |
| **Mouth moves ~0.12 s after voice** | Wan S2V mouth animation lags ~1.5–2.0 frames behind input audio. | Set `talk_delay_frames: 2.0` in `project.yaml` (shifts audio +125 ms at 16 fps under the S2V frames). |
| **Mouth keeps opening/closing in silence at end of line** | Wan S2V continues generating 7–11 extra frames after input audio ends. | Enable `enable_talk_tail_trim: true` (`talk_tail.py` cuts right after input audio + delayed speech end). |
| **Audio drifts behind video when joining multi-part exports** | `ffmpeg -f concat -c copy` keeps AAC encoder priming (~24–36 ms) at every part boundary. | Use `s2v concat` (`concat_parts.py`), which decodes each part's audio individually, pads/trims to exact `frames * SR // fps`, and stores lossless PCM. |
| **Faces / eyes distort in wide multi-person shots** | Wan VAE downsamples 8× (`720×480` → `90×60` latent), leaving only 3–6 latent cells per face. | Crop around the active speaker (`crop_speaker_region` + `closeup_crop` in `storyboard.json`) and composite back via `closeup_paste.py`. |
| **Text on boards/signs turns into garbled gibberish** | Video diffusion models redraw small text every frame. | Use `text_freeze.py` (static cameras) or `track_freeze.py` (SIFT homography for moving cameras / handheld boards). |
| **Scene freezes still for 1–4 seconds** | I2V models occasionally stall motion mid-clip or run slightly shorter than narration. | Enable `enable_still_skip: true` and `max_slow_ratio: 1.25` in `project.yaml`. |
| **Sudden brightness flash every 5 seconds at piece joins** | Keyframe-pinned I2V pieces swell brighter in the middle and dip at joins. | Enable `enable_morph: true` (`level_piece` + `level_join` + DIS optical-flow bridging). |
| **BGM pumps awkwardly between words** | Fast ducking release raises music during brief mid-sentence pauses. | Default `bgm_hold_sec: 0.4` and `bgm_release_sec: 1.5` in `mix_bgm.py`. |
| **Metallic high-frequency hiss on TTS narration** | Default FFmpeg resampling mirrors 24 kHz TTS content above 12 kHz + raw TTS hiss. | `voice_fix.py` uses `soxr` precision 28 + `-9 dB` high-shelf from 6.5 kHz + 11 kHz low-pass. |
| **Abrupt hard cut before ending/closing greeting** | No breathing space between final instructional scene and closing scene. | Add `pauses_before: { <closing_id>: [10, 12, 10] }` in `project.yaml` for a 2.0 s fade-through-black pause where BGM gently swells. |
