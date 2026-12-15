"""Lay seamless looping background music under a finished video with smooth speech-triggered ducking."""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np


def _decode(path: str | Path, channels: int, sample_rate: int = 48000) -> np.ndarray:
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
            "-ac", str(channels),
            "-af", f"aresample={sample_rate}:resampler=soxr:precision=28",
            "-ar", str(sample_rate), "-f", "f32le", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def mix_bgm(
    video_in: str | Path,
    music_path: str | Path,
    video_out: str | Path,
    *,
    sample_rate: int = 48000,
    speech_db: float = -19.0,
    bed_db: float = 12.0,
    duck_db: float = 5.0,
    loop_in_sec: float = 6.0,
    xfade_sec: float = 6.0,
    fade_out_sec: float = 4.0,
    attack_sec: float = 0.08,
    release_sec: float = 1.5,
    hold_sec: float = 0.4,
    audio_bitrate: str = "192k",
) -> dict[str, float]:
    """Mix looping, speech-ducking stereo BGM under video_in's speech track without re-encoding video."""
    out = Path(video_out)
    out.parent.mkdir(parents=True, exist_ok=True)

    speech = _decode(video_in, 1, sample_rate)[:, 0]
    n = len(speech)
    m = _decode(music_path, 2, sample_rate)

    # Measure music body RMS away from intro/outro fades
    win = sample_rate
    start_s = min(int(loop_in_sec * sample_rate), max(0, len(m) - win))
    end_s = max(start_s + win, len(m) - 10 * sample_rate)
    if end_s <= len(m) and end_s > start_s:
        rms_vals = [float(np.mean(m[i : i + win] ** 2)) for i in range(start_s, end_s - win + 1, win)]
        m_db = 20.0 * np.log10(np.sqrt(np.mean(rms_vals)) + 1e-12) if rms_vals else -20.0
    else:
        m_db = 20.0 * np.log10(float(np.sqrt(np.mean(m ** 2))) + 1e-12)
    m = m * (10.0 ** ((speech_db - bed_db - m_db) / 20.0))

    # Seamless equal-power crossfaded loop
    bed = np.zeros((n + sample_rate, 2), np.float32)
    pos, first = 0, True
    xf = min(int(xfade_sec * sample_rate), max(1, len(m) // 3))
    loop_off = min(int(loop_in_sec * sample_rate), max(0, len(m) - xf - 1))
    t_xf = np.linspace(0.0, np.pi / 2.0, xf, dtype=np.float32)[:, None]

    while pos < n:
        seg = m if first else m[loop_off:]
        seg = seg[: len(bed) - pos].copy()
        if len(seg) == 0:
            break
        if not first:
            k_xf = min(xf, len(seg), len(bed) - pos)
            seg[:k_xf] *= np.sin(t_xf[:k_xf])
            bed[pos : pos + k_xf] *= np.cos(t_xf[:k_xf])
        bed[pos : pos + len(seg)] += seg
        step = len(m) - (0 if first else loop_off)
        pos += max(1, step - xf)
        first = False

    bed = bed[:n]
    fo = min(n, int(fade_out_sec * sample_rate))
    if fo > 0:
        bed[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    # Speech-activity envelope with hold & smooth release so music never pumps between words
    hop = sample_rate // 100  # 10 ms
    k = n // hop
    if k > 0:
        fr = np.sqrt((speech[: k * hop].reshape(k, hop) ** 2).mean(axis=1))
        on = (fr > 10.0 ** (-45.0 / 20.0)).astype(np.float32)
        hold_frames = int(round(hold_sec / 0.01))
        if hold_frames > 0:
            on = np.convolve(on, np.ones(hold_frames + 1, np.float32), "full")[:k].clip(0.0, 1.0)
        env = np.zeros(k, np.float32)
        a_up = 1.0 - np.exp(-0.01 / max(attack_sec, 1e-3))
        a_dn = 1.0 - np.exp(-0.01 / max(release_sec, 1e-3))
        v = 0.0
        for i in range(k):
            v += (a_up if on[i] > v else a_dn) * (on[i] - v)
            env[i] = v
        gain = 10.0 ** (-duck_db * np.repeat(env, hop) / 20.0)
        gain = np.concatenate([gain, np.full(n - len(gain), gain[-1], np.float32)])
    else:
        gain = np.ones(n, np.float32)

    mix = bed * gain[:, None] + speech[:, None]
    peak = float(np.abs(mix).max())
    if peak > 0.98:
        mix *= 0.98 / peak

    wav_tmp = out.with_name(out.stem + "_bgm_tmp.wav")
    try:
        with wave.open(str(wav_tmp), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes((np.clip(mix, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(video_in), "-i", str(wav_tmp),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", audio_bitrate,
                "-movflags", "+faststart",
                str(out),
            ],
            check=True,
        )
    finally:
        if wav_tmp.exists():
            wav_tmp.unlink()

    return {
        "duration_sec": n / sample_rate,
        "music_source_db": float(m_db),
        "peak": peak,
    }
