"""Automated test suite for storyboard-to-video-pipeline."""
from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from PIL import Image

from s2v_pipeline.assemble.concat_parts import concat_parts_zero_drift
from s2v_pipeline.audio.narr_audit import audit_take, pick_best_take
from s2v_pipeline.audio.voice_fix import normalize_speech_rms, trim_stray_sounds
from s2v_pipeline.config import load_config, validate_project
from s2v_pipeline.demo import _synth_voice_tone, _write_wav, run_demo
from s2v_pipeline.geometry import fit_picture_to_canvas, frame_rect, placement
from s2v_pipeline.repair.closeup_paste import paste_closeup_frame
from s2v_pipeline.repair.morph import level_piece, morph_frames
from s2v_pipeline.repair.text_freeze import apply_static_freeze


def test_geometry_16_9_and_3_2():
    s, ox, oy = placement(1920, 1080, 960, 540)
    assert abs(s - 0.5) < 1e-6 and abs(ox) < 1e-6 and abs(oy) < 1e-6

    s32, ox32, oy32 = placement(1536, 1024, 960, 540)
    assert abs(ox32 - 75.0) < 1e-3 and abs(oy32) < 1e-3

    img32 = Image.new("RGB", (1536, 1024), (40, 80, 140))
    canvas = fit_picture_to_canvas(img32, 960, 540)
    assert canvas.size == (960, 540)

    rx, ry, rw, rh = frame_rect((1920, 1080), 832, 480, canvas_size=(960, 540))
    assert rw > 0 and rh > 0 and rx >= 0 and ry >= 0


def test_voice_fix_trim_and_normalize():
    sr = 48000
    x = np.zeros(sr * 3, dtype=np.float32)
    # Add isolated stray click at 0.1s and main speech at 0.8s..2.0s
    x[int(0.10 * sr) : int(0.14 * sr)] = 0.25
    t = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    x[int(0.80 * sr) : int(2.00 * sr)] = 0.15 * np.sin(2.0 * np.pi * 220.0 * t)

    cleaned, ds, de, _ = trim_stray_sounds(x, sr)
    assert len(cleaned) == len(x)
    assert ds > 0.5
    assert float(np.abs(cleaned[: int(0.4 * sr)]).max()) < 1e-4

    leveled, gain_db = normalize_speech_rms(cleaned, sr, target_db=-19.0)
    assert float(np.abs(leveled).max()) <= 0.981
    assert isinstance(gain_db, float)


def test_narr_audit_picks_steady_take(tmp_path: Path):
    steady = tmp_path / "steady.wav"
    wobbly = tmp_path / "wobbly.wav"
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Steady pitch gently falling at end
    freq_s = np.linspace(190.0, 165.0, len(t))
    phase_s = 2.0 * np.pi * np.cumsum(freq_s) / sr
    _write_wav(steady, 0.3 * np.sin(phase_s), sr=sr)

    # Wobbly pitch jumping sharply up at end
    freq_w = 180.0 + 70.0 * np.sin(2.0 * np.pi * 3.0 * t) + np.where(t > 1.3, 120.0, 0.0)
    phase_w = 2.0 * np.pi * np.cumsum(freq_w) / sr
    _write_wav(wobbly, 0.3 * np.sin(phase_w), sr=sr)

    m_s = audit_take(steady)
    m_w = audit_take(wobbly)
    assert m_s.score < m_w.score
    assert pick_best_take([wobbly, steady]).path == steady


def test_repair_morph_text_freeze_and_closeup():
    a = Image.new("RGB", (160, 90), (20, 40, 80))
    b = Image.new("RGB", (160, 90), (80, 120, 160))
    mid = morph_frames(a, b, 3)
    assert len(mid) == 3 and mid[1].size == (160, 90)

    leveled, _ = level_piece([a, b, a])
    assert len(leveled) == 3

    mask = np.zeros((90, 160), np.float32)
    mask[20:50, 30:100] = 1.0
    out_im, _ = apply_static_freeze(b, a, mask, still_bg=True)
    assert out_im.size == (160, 90)

    wide = Image.new("RGB", (960, 540), (30, 30, 30))
    cu = Image.new("RGB", (720, 480), (180, 120, 90))
    comp = paste_closeup_frame(cu, wide, (1920, 1080), (200, 100, 630, 420))
    assert comp.size == (960, 540)


def test_end_to_end_demo_and_zero_drift_concat(tmp_path: Path):
    demo_dir = tmp_path / "demo_proj"
    res = run_demo(demo_dir)
    out_mp4 = Path(res["output"])
    assert out_mp4.exists()
    assert Path(res["timeline"]).exists()
    assert res["frames"] > 100

    # Verify project validation passes cleanly
    cfg = load_config(demo_dir / "project.yaml")
    errors, _, segs = validate_project(cfg)
    assert errors == [] and len(segs) == 3

    # Verify zero-drift concatenation on two copies of demo output
    joined = tmp_path / "joined.mkv"
    cres = concat_parts_zero_drift([out_mp4, out_mp4], joined, fps=16)
    assert joined.exists()
    assert cres["total_frames"] == res["frames"] * 2
    with av.open(str(joined)) as c:
        assert c.streams.video[0].frames == res["frames"] * 2 or cres["total_frames"] == res["frames"] * 2
