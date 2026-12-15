"""HD Real-ESRGAN AI upscaling (with automatic 8 GB VRAM tiled fallback) & mobile 2-pass export."""
from __future__ import annotations

import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import av


def upscale_ffmpeg(
    video_in: str | Path,
    video_out: str | Path,
    *,
    width: int = 1920,
    height: int = 1080,
    crf: int = 16,
    audio_bitrate: str = "192k",
) -> Path:
    """Fast high-quality CPU 1080p export via Lanczos scaling + subtle unsharp mask."""
    out = Path(video_out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(video_in),
            "-vf", f"scale={width}:{height}:flags=lanczos,unsharp=3:3:0.35:3:3:0.0",
            "-c:v", "libx264", "-crf", str(crf), "-preset", "medium", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            str(out),
        ],
        check=True,
    )
    return out


def upscale_realesrgan(
    video_in: str | Path,
    video_out: str | Path,
    model_path: str | Path,
    *,
    target_width: int = 1920,
    target_height: int = 1080,
    crf: int = 16,
    tile: int = 512,
    overlap: int = 32,
) -> Path:
    """GPU 2x/Full-HD AI upscale using Real-ESRGAN (via spandrel + PyTorch fp16), copying original audio."""
    import torch
    import torch.nn.functional as Fn
    from spandrel import ModelLoader

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Real-ESRGAN upscaling. Use --backend ffmpeg for CPU export.")

    src = Path(video_in).resolve()
    out = Path(video_out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    model = ModelLoader().load_from_file(str(model_path)).model.cuda().eval().half()

    def _run_tiled(x):
        _, _, H, W = x.shape
        scale = 4
        canvas = torch.zeros((1, 3, H * scale, W * scale), dtype=torch.float16, device=x.device)
        for y0 in range(0, H, tile):
            for x0 in range(0, W, tile):
                iy0, ix0 = max(y0 - overlap, 0), max(x0 - overlap, 0)
                iy1, ix1 = min(y0 + tile + overlap, H), min(x0 + tile + overlap, W)
                oy0, ox0 = y0, x0
                oy1, ox1 = min(y0 + tile, H), min(x0 + tile, W)
                patch = model(x[:, :, iy0:iy1, ix0:ix1])
                py0, px0 = (oy0 - iy0) * scale, (ox0 - ix0) * scale
                py1, px1 = py0 + (oy1 - oy0) * scale, px0 + (ox1 - ox0) * scale
                canvas[:, :, oy0 * scale : oy1 * scale, ox0 * scale : ox1 * scale] = patch[:, :, py0:py1, px0:px1]
        return canvas

    with tempfile.TemporaryDirectory(prefix="s2v_esrgan_") as td:
        vid_only = Path(td) / "upscaled_video.mp4"
        inp = av.open(str(src))
        vs_in = inp.streams.video[0]
        rate = vs_in.average_rate or Fraction(16, 1)
        out_c = av.open(str(vid_only), "w")
        vs_out = out_c.add_stream("libx264", rate=rate)
        vs_out.width, vs_out.height, vs_out.pix_fmt = target_width, target_height, "yuv420p"
        vs_out.options = {"crf": str(crf), "preset": "medium"}
        vs_out.codec_context.time_base = Fraction(1, int(round(float(rate))))

        use_tiled = False
        idx = 0
        for frame in inp.decode(video=0):
            arr = frame.to_ndarray(format="rgb24")
            x = torch.from_numpy(arr).cuda().permute(2, 0, 1)[None].half() / 255.0
            with torch.no_grad():
                if not use_tiled:
                    try:
                        y = model(x)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        use_tiled = True
                        y = _run_tiled(x)
                else:
                    y = _run_tiled(x)
                y = Fn.interpolate(y.float(), size=(target_height, target_width), mode="bicubic", antialias=True).clamp(0, 1)
            img = (y[0].permute(1, 2, 0) * 255.0).round().byte().cpu().numpy()
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts, vf.time_base = idx, vs_out.codec_context.time_base
            for pkt in vs_out.encode(vf):
                out_c.mux(pkt)
            idx += 1

        for pkt in vs_out.encode():
            out_c.mux(pkt)
        out_c.close()
        inp.close()

        # Mux original audio untouched (exact zero-drift copy)
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(vid_only), "-i", str(src),
                "-map", "0:v", "-map", "1:a?",
                "-c:v", "copy", "-c:a", "copy",
                "-movflags", "+faststart",
                str(out),
            ],
            check=True,
        )
    return out


def export_mobile(
    video_in: str | Path,
    video_out: str | Path,
    *,
    width: int = 854,
    height: int = 480,
    target_mib: float = 26.0,
    audio_kbps: int = 128,
) -> Path:
    """Create a mobile/messenger-friendly 2-pass MP4 under target_mib with exact A/V sync."""
    src = Path(video_in).resolve()
    out = Path(video_out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = float(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
            text=True,
        ).strip()
    )
    video_kbps = max(200, min(900, int((target_mib * 8 * 1024 / max(dur, 1.0)) - audio_kbps)))
    with tempfile.TemporaryDirectory(prefix="s2v_mobile_") as td:
        pl = str(Path(td) / "passlog")
        vf = f"scale={width}:{height}:flags=lanczos"
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", vf,
                "-c:v", "libx264", "-b:v", f"{video_kbps}k", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-pass", "1", "-passlogfile", pl, "-an", "-f", "mp4", os.devnull,
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", vf,
                "-c:v", "libx264", "-b:v", f"{video_kbps}k", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-pass", "2", "-passlogfile", pl,
                "-c:a", "aac", "-b:a", f"{audio_kbps}k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart",
                str(out),
            ],
            check=True,
        )
    return out
