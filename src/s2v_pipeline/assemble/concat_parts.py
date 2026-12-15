"""Join multi-part MP4 videos with zero cumulative A/V drift.

Why this exists:
Joining AAC-encoded MP4 parts directly with `ffmpeg -f concat -c copy` retains each subsequent
part's AAC encoder priming samples (~24-36 ms per boundary), causing audio to fall progressively
behind video (+123 ms after 4 joins). This module stream-copies video untouched while decoding
each part's audio individually (dropping priming), fitting it sample-accurately to
`frames * sample_rate // fps`, and storing lossless PCM in MKV for single-pass final encoding.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import av
import numpy as np


def concat_parts_zero_drift(
    part_paths: list[str | Path],
    out_mkv: str | Path,
    *,
    fps: int = 16,
    sample_rate: int = 48000,
    channels: int = 2,
) -> dict[str, int | float]:
    """Concatenate MP4 parts with exact sample-per-frame alignment into a lossless-audio MKV."""
    parts = [Path(p).resolve() for p in part_paths]
    if not parts:
        raise ValueError("No parts provided to concat_parts_zero_drift.")

    out = Path(out_mkv).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    pcm_chunks: list[np.ndarray] = []
    total_frames = 0

    for p in parts:
        with av.open(str(p)) as c:
            vs = c.streams.video[0]
            n = vs.frames or sum(1 for _ in c.decode(video=0))
            if int(round(float(vs.average_rate))) != fps:
                raise ValueError(f"{p.name}: expected {fps} fps, got {vs.average_rate}")
        raw = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-i", str(p),
                "-map", "0:a:0", "-ac", str(channels), "-ar", str(sample_rate),
                "-f", "f32le", "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
        a = np.frombuffer(raw, np.float32).reshape(-1, channels)
        want = n * sample_rate // fps
        if len(a) >= want:
            a = a[:want]
        else:
            a = np.vstack([a, np.zeros((want - len(a), channels), np.float32)])
        pcm_chunks.append(a)
        total_frames += n

    sound = np.vstack(pcm_chunks)
    with tempfile.TemporaryDirectory(prefix="s2v_concat_") as td:
        tmp = Path(td)
        sound_path = tmp / "sound.f32"
        sound_path.write_bytes(sound.astype("<f4").tobytes())
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        vid_only = tmp / "video.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-an", "-c", "copy", str(vid_only)],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(vid_only),
                "-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels), "-i", str(sound_path),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "pcm_f32le",
                str(out),
            ],
            check=True,
        )

    return {
        "total_frames": total_frames,
        "duration_sec": total_frames / fps,
        "audio_samples": int(len(sound)),
    }
