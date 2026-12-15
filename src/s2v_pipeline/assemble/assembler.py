"""Main zero-drift storyboard video assembler.

Combines storyboard images, optional generated I2V/S2V clips, cleaned & loudness-leveled speech,
fade-through-black transition pauses, static text freeze masks, optical-flow cut/join smoothing,
and speech-ducking BGM into a single sample-accurate MP4 + human-readable timeline file.
"""
from __future__ import annotations

import subprocess
import wave
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..audio.mix_bgm import mix_bgm
from ..audio.voice_fix import load_mono, normalize_speech_rms, tame_narration_hiss, trim_stray_sounds
from ..config import ProjectConfig
from ..generate.talk_tail import compute_shown_frames
from ..geometry import fit_picture_to_canvas, frame_rect
from ..repair.closeup_paste import paste_closeup_frame
from ..repair.morph import detect_jump, level_join, level_piece, mean_luma, morph_frames
from ..repair.text_freeze import apply_static_freeze


def _read_video_frames(path: Path) -> list[Image.Image]:
    with av.open(str(path)) as f:
        return [z.to_image().convert("RGB") for z in f.decode(video=0)]


def _load_font(size: int = 15) -> ImageFont.ImageFont:
    for cand in (
        "C:/Windows/Fonts/malgun.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _still_skip_indices(
    frames: list[Image.Image],
    needed: int,
    still_min: int = 12,
    still_diff: float = 0.13,
    still_keep: int = 2,
) -> list[int]:
    """Select `needed` footage indices while skipping long dead-still runs if spare frames exist."""
    L = len(frames)
    spare = L - needed
    if spare <= 0 or L <= 1:
        return [min(t, L - 1) for t in range(needed)]

    g = [cv2.GaussianBlur(np.asarray(im.convert("L"), np.float32)[::2, ::2], (0, 0), 2) for im in frames]
    motion = np.array([float(np.abs(g[i] - g[max(i - 4, 0)]).mean()) / max(min(i, 4), 1) for i in range(L)])
    still = motion < still_diff
    run_len = np.zeros(L, int)
    pos_in = np.zeros(L, int)
    i = 0
    while i < L:
        if still[i]:
            j = i
            while j < L and still[j]:
                j += 1
            run_len[i:j] = j - i
            pos_in[i:j] = np.arange(j - i)
            i = j
        else:
            i += 1

    idx: list[int] = []
    i = 0
    while len(idx) < needed and i < L:
        if still[i] and run_len[i] >= still_min and pos_in[i] >= still_keep and spare > 0:
            spare -= 1
        else:
            idx.append(i)
        i += 1
    while len(idx) < needed:
        idx.append(L - 1)
    return idx


def assemble_project(
    cfg: ProjectConfig,
    output_mp4: str | Path | None = None,
    *,
    show_labels: bool | None = None,
    with_bgm: bool = True,
) -> dict[str, Any]:
    """Assemble all storyboard segments into a single zero-drift MP4 video."""
    segments = cfg.load_storyboard()
    ow, oh, fps = cfg.video.width, cfg.video.height, cfg.video.fps
    sr = cfg.audio.sample_rate
    draw_labels = cfg.video.show_labels if show_labels is None else show_labels
    font = _load_font(15) if draw_labels else None

    out_dir = cfg.resolve(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = Path(output_mp4).resolve() if output_mp4 else (out_dir / f"{cfg.name}.mp4")
    final_mp4.parent.mkdir(parents=True, exist_ok=True)

    images_dir = cfg.resolve(cfg.images_dir)
    audio_dir = cfg.resolve(cfg.audio_dir)
    clips_dir = cfg.resolve(cfg.clips_dir)
    masks_dir = cfg.resolve(cfg.masks_dir)

    speech_mp4 = final_mp4.with_name(final_mp4.stem + "_speech.mp4")
    vtmp = final_mp4.with_name(final_mp4.stem + "_v.mp4")
    atmp = final_mp4.with_name(final_mp4.stem + "_a.wav")

    cont = av.open(str(vtmp), "w")
    vs = cont.add_stream("libx264", rate=fps)
    vs.width, vs.height, vs.pix_fmt = ow, oh, "yuv420p"
    vs.options = {"crf": str(cfg.video.crf), "preset": cfg.video.preset}
    vs.codec_context.time_base = Fraction(1, fps)

    bg_cache: dict[Path, tuple[Image.Image, tuple[int, int]]] = {}
    mask_cache: dict[str, np.ndarray | None] = {}
    audio_chunks: list[np.ndarray] = []
    timeline: list[str] = []
    notes: list[str] = []

    state: dict[str, Any] = {
        "n": 0,
        "last_img": None,
        "last_raw": None,
        "last_pic": None,
    }

    def get_bg(img_path: Path) -> tuple[Image.Image, tuple[int, int]]:
        if img_path not in bg_cache:
            src = Image.open(img_path).convert("RGB")
            bg_cache[img_path] = (fit_picture_to_canvas(src, ow, oh), src.size)
        return bg_cache[img_path]

    def get_freeze_mask(seg_id: str) -> np.ndarray | None:
        if not cfg.repair.enable_text_freeze:
            return None
        if seg_id not in mask_cache:
            mp = masks_dir / f"{seg_id}.png"
            mask_cache[seg_id] = (np.asarray(Image.open(mp).convert("L"), np.float32) / 255.0) if mp.exists() else None
        return mask_cache[seg_id]

    def emit_raw(img: Image.Image) -> None:
        fr = av.VideoFrame.from_image(img.convert("RGB"))
        fr.pts, fr.time_base = state["n"], Fraction(1, fps)
        for pkt in vs.encode(fr):
            cont.mux(pkt)
        state["n"] += 1

    def compose_frame(
        gen_frame: Image.Image | None,
        bg: Image.Image,
        src_size: tuple[int, int],
        seg: dict[str, Any],
    ) -> Image.Image:
        sid = seg["id"]
        crop_box = seg.get("closeup_crop")
        if gen_frame is None:
            canvas = bg.copy()
        elif crop_box:
            canvas = paste_closeup_frame(
                gen_frame,
                bg,
                src_size,
                tuple(crop_box),
                exclude_boxes=[tuple(b) for b in seg.get("exclude_boxes", [])],
            )
        else:
            canvas = bg.copy()
            x, y, w, h = frame_rect(src_size, gen_frame.width, gen_frame.height, canvas_size=(ow, oh))
            canvas.paste(gen_frame.resize((w, h), Image.LANCZOS), (x, y))

        mask = get_freeze_mask(sid)
        if mask is not None and gen_frame is not None:
            canvas, _ = apply_static_freeze(canvas, bg, mask, still_bg=bool(crop_box))

        if draw_labels and font is not None:
            label = f"{sid}  {seg.get('kind', 'narr')}"
            d = ImageDraw.Draw(canvas)
            tw = d.textlength(label, font=font)
            d.rectangle((6, oh - 30, 18 + tw, oh - 7), fill=(0, 0, 0))
            d.text((12, oh - 29), label, font=font, fill=(255, 255, 255))
        return canvas

    def emit_pause(n_out: int, n_blk: int, n_in: int, next_first: Image.Image) -> int:
        prev_img = state["last_img"]
        black = Image.new("RGB", (ow, oh), (0, 0, 0))
        for k in range(n_out):
            u = (k + 1) / (n_out + 1)
            emit_raw(Image.blend(prev_img, black, u * u * (3.0 - 2.0 * u)))
        for _ in range(n_blk):
            emit_raw(black)
        for k in range(n_in):
            u = (k + 1) / (n_in + 1)
            emit_raw(Image.blend(black, next_first, u * u * (3.0 - 2.0 * u)))
        return n_out + n_blk + n_in

    for seg in segments:
        sid = seg["id"]
        kind = seg.get("kind", "narr")
        img_ref = seg["image"]
        img_path = Path(img_ref) if Path(img_ref).is_absolute() else (images_dir / img_ref)
        bg, src_size = get_bg(img_path)

        # Load & clean audio
        aud_ref = seg.get("audio")
        if kind == "silent" or not aud_ref:
            dur_s = float(seg.get("duration_sec", 3.0))
            pcm = np.zeros(int(round(dur_s * sr)), np.float32)
        else:
            aud_path = Path(aud_ref) if Path(aud_ref).is_absolute() else (audio_dir / aud_ref)
            raw_pcm = load_mono(aud_path, sr)
            clean_pcm, _, _, _ = trim_stray_sounds(raw_pcm, sr)
            if kind == "narr":
                clean_pcm = tame_narration_hiss(
                    clean_pcm,
                    sr,
                    cfg.audio.narration_shelf_hz,
                    cfg.audio.narration_shelf_db,
                    cfg.audio.narration_lp_hz,
                )
            leveled, _ = normalize_speech_rms(clean_pcm, sr, cfg.audio.speech_target_db)
            if kind == "narr":
                lead = np.zeros(int(round(cfg.video.narr_lead_sec * sr)), np.float32)
                tail = np.zeros(int(round(cfg.video.narr_tail_sec * sr)), np.float32)
                pcm = np.concatenate([lead, leveled, tail])
            else:
                pcm = leveled

        # Load generated clip(s) if present
        clip_frames: list[Image.Image] = []
        clip_refs = seg.get("clips") or ([seg["clip"]] if seg.get("clip") else [])
        clip_paths = [Path(c) if Path(c).is_absolute() else (clips_dir / c) for c in clip_refs]
        existing_clips = [p for p in clip_paths if p.exists()]

        if kind in ("line", "chorus") and existing_clips:
            cpath = existing_clips[0]
            raw_frs = _read_video_frames(cpath)
            skip = cfg.video.s2v_skip_frames if seg.get("s2v_padded", True) and len(raw_frs) > cfg.video.s2v_skip_frames else 0
            clip_frames = raw_frs[skip:]
            if cfg.repair.enable_talk_tail_trim and kind == "line":
                aud_p = (Path(aud_ref) if Path(aud_ref).is_absolute() else (audio_dir / aud_ref)) if aud_ref else None
                shown, _, _ = compute_shown_frames(
                    cpath,
                    aud_p,
                    len(clip_frames),
                    skip_frames=skip,
                    fps=fps,
                    delay_frames=cfg.video.talk_delay_frames,
                )
                if shown < len(clip_frames):
                    notes.append(f"{sid}: trimmed {len(clip_frames) - shown} trailing silent mouth frames")
                    clip_frames = clip_frames[:shown]
            if kind == "line" and cfg.video.talk_delay_frames > 0:
                delay_samp = int(round((cfg.video.talk_delay_frames / fps) * sr))
                pcm = np.concatenate([np.zeros(delay_samp, np.float32), pcm])
            n_frames = len(clip_frames)
        elif existing_clips:
            # Join one or more I2V pieces with brightness leveling & optical-flow join smoothing
            for p_idx, cpath in enumerate(existing_clips):
                piece = _read_video_frames(cpath)
                if cfg.repair.enable_morph and seg.get("level_piece", False):
                    piece, _ = level_piece(piece)
                if not clip_frames:
                    clip_frames.extend(piece)
                else:
                    j_idx = len(clip_frames)
                    drop = mean_luma(clip_frames[-4:]) - mean_luma(piece[1:5]) if len(clip_frames) >= 4 and len(piece) >= 5 else 0.0
                    h_m = cfg.repair.join_morph_half_frames
                    seq = clip_frames[-h_m - 4 :] + piece[1 : h_m + 5]
                    ratio, dj = detect_jump(seq, h_m + 4) if len(seq) > h_m + 5 else (0.0, 0.0)
                    if cfg.repair.enable_morph and ratio >= 3.0 and dj >= 2.0 and len(clip_frames) > h_m and len(piece) > h_m + 1:
                        clip_frames = (
                            clip_frames[:-h_m]
                            + morph_frames(clip_frames[-1 - h_m], piece[1 + h_m], 2 * h_m)
                            + piece[1 + h_m :]
                        )
                        notes.append(f"{sid}: smoothed piece {p_idx} join with {2 * h_m} morph frames")
                    else:
                        clip_frames.extend(piece[1:])
                    if cfg.repair.enable_morph and abs(drop) >= cfg.repair.luma_join_threshold:
                        clip_frames = level_join(clip_frames, j_idx)
            n_frames = max(1, int(np.ceil(len(pcm) / sr * fps)))
        else:
            n_frames = max(1, int(np.ceil(len(pcm) / sr * fps)))

        # Map footage indices to exact n_frames
        composed: list[Image.Image] = []
        if not clip_frames:
            base_im = compose_frame(None, bg, src_size, seg)
            composed = [base_im] * n_frames
        elif kind in ("line", "chorus"):
            composed = [compose_frame(fr, bg, src_size, seg) for fr in clip_frames]
        else:
            L = len(clip_frames)
            if 1 < L < n_frames and (n_frames / L) <= cfg.video.max_slow_ratio:
                idx_f = [t * (L - 1) / max(n_frames - 1, 1) for t in range(n_frames)]
                for pos in idx_f:
                    p0 = int(np.floor(pos))
                    fa = pos - p0
                    fr = clip_frames[p0] if fa < 1e-6 else Image.blend(clip_frames[p0], clip_frames[min(p0 + 1, L - 1)], fa)
                    composed.append(compose_frame(fr, bg, src_size, seg))
            elif cfg.repair.enable_still_skip:
                for idx in _still_skip_indices(clip_frames, n_frames):
                    composed.append(compose_frame(clip_frames[idx], bg, src_size, seg))
            else:
                for t in range(n_frames):
                    composed.append(compose_frame(clip_frames[min(t, L - 1)], bg, src_size, seg))

        # Optional fade-through-black pause before this segment
        pb = cfg.pauses_before.get(sid)
        if pb and state["last_img"] is not None and state["last_pic"] != img_path:
            n_pause = emit_pause(pb[0], pb[1], pb[2], composed[0])
            audio_chunks.append(np.zeros(n_pause * sr // fps, np.float32))
            notes.append(f"pause before {sid}: {n_pause / fps:.2f} s ({pb[0]}/{pb[1]}/{pb[2]} frames)")
            state["last_pic"] = None  # prevent same-picture cut morph

        t0 = state["n"] / fps

        # Optical-flow smoothing on same-picture cut
        cut_m = cfg.repair.cut_morph_frames
        if (
            cfg.repair.enable_morph
            and state["last_pic"] == img_path
            and state["last_raw"] is not None
            and len(composed) > cut_m + 1
        ):
            bridged = morph_frames(state["last_raw"], composed[cut_m], cut_m) + composed[cut_m:]
            for im in bridged:
                emit_raw(im)
        else:
            for im in composed:
                emit_raw(im)

        state["last_pic"] = img_path
        state["last_raw"] = composed[-1]
        state["last_img"] = composed[-1]

        # Sample-accurate audio padding/trimming to exact n_frames / fps
        need = n_frames * sr // fps
        seg_audio = np.zeros(need, np.float32)
        seg_audio[: min(need, len(pcm))] = pcm[:need]
        if len(pcm) > need:
            fade = min(need, sr // 200)
            seg_audio[need - fade :] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        audio_chunks.append(seg_audio)

        m, s = divmod(t0, 60.0)
        timeline.append(f"{int(m)}:{s:05.2f}  {n_frames / fps:5.2f}s  {sid:<18} {seg.get('text', '')}")

    for pkt in vs.encode():
        cont.mux(pkt)
    cont.close()

    all_pcm = np.clip(np.concatenate(audio_chunks), -1.0, 1.0)
    with wave.open(str(atmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((all_pcm * 32767).astype("<i2").tobytes())

    target_no_bgm = speech_mp4 if (with_bgm and cfg.audio.bgm_path and cfg.resolve(cfg.audio.bgm_path).exists()) else final_mp4
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(vtmp), "-i", str(atmp),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(sr), "-ac", "2",
            "-movflags", "+faststart",
            str(target_no_bgm),
        ],
        check=True,
    )
    vtmp.unlink(missing_ok=True)
    atmp.unlink(missing_ok=True)

    if target_no_bgm != final_mp4 and cfg.audio.bgm_path:
        bgm_path = cfg.resolve(cfg.audio.bgm_path)
        mix_bgm(
            speech_mp4,
            bgm_path,
            final_mp4,
            sample_rate=sr,
            speech_db=cfg.audio.speech_target_db,
            bed_db=cfg.audio.bgm_bed_db,
            duck_db=cfg.audio.bgm_duck_db,
            loop_in_sec=cfg.audio.bgm_loop_in_sec,
            xfade_sec=cfg.audio.bgm_xfade_sec,
            fade_out_sec=cfg.audio.bgm_fade_out_sec,
            attack_sec=cfg.audio.bgm_attack_sec,
            release_sec=cfg.audio.bgm_release_sec,
            hold_sec=cfg.audio.bgm_hold_sec,
        )
        speech_mp4.unlink(missing_ok=True)

    tot_sec = state["n"] / fps
    header = (
        f"{final_mp4.name}: {len(segments)} segments, {state['n']} frames = {tot_sec:.2f}s "
        f"({int(tot_sec // 60)}:{tot_sec % 60:05.2f}), audio {len(all_pcm) / sr:.2f}s"
    )
    tl_path = final_mp4.with_suffix(".txt")
    tl_path.write_text("\n".join([header] + timeline + ["-- notes"] + notes) + "\n", encoding="utf-8")

    return {
        "output": str(final_mp4),
        "timeline": str(tl_path),
        "frames": state["n"],
        "duration_sec": tot_sec,
        "notes": notes,
    }
