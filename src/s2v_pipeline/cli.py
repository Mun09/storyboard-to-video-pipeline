"""Beginner-friendly CLI entrypoint (`s2v`) for storyboard-to-video-pipeline."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from . import __version__
from .assemble.assembler import assemble_project
from .assemble.concat_parts import concat_parts_zero_drift
from .assemble.export import export_mobile, upscale_ffmpeg, upscale_realesrgan
from .audio.narr_audit import audit_take, pick_best_take
from .config import load_config, validate_project
from .demo import create_starter_project, run_demo
from .generate.comfy_client import ComfyUIClient


def _cmd_doctor(args: argparse.Namespace) -> int:
    print(f"storyboard-to-video-pipeline v{__version__}")
    print(f"Python  : {sys.version.split()[0]}")
    ok = True
    for tool in ("ffmpeg", "ffprobe"):
        loc = shutil.which(tool)
        print(f"{tool:<8}: {'OK (' + loc + ')' if loc else 'MISSING - install FFmpeg and add to PATH'}")
        if not loc:
            ok = False
    for mod in ("av", "cv2", "numpy", "PIL", "scipy", "yaml"):
        try:
            __import__(mod)
            print(f"pkg {mod:<6}: OK")
        except ImportError:
            print(f"pkg {mod:<6}: MISSING")
            ok = False
    try:
        import torch
        cuda = torch.cuda.is_available()
        gpu = torch.cuda.get_device_name(0) if cuda else "CPU only"
        print(f"PyTorch : OK ({torch.__version__}, {gpu})")
    except ImportError:
        print("PyTorch : not installed (optional - only needed for local Real-ESRGAN GPU upscale)")

    client = ComfyUIClient(args.comfyui_url)
    alive = client.is_alive()
    print(f"ComfyUI : {'CONNECTED (' + args.comfyui_url + ')' if alive else 'not running (optional for assembly/demo)'}")
    return 0 if ok else 1


def _cmd_init(args: argparse.Namespace) -> int:
    root = create_starter_project(args.directory, with_synthetic_assets=not args.empty)
    print(f"Initialized project in: {root}")
    print(f"  1. Edit {root / 'project.yaml'} and {root / 'storyboard.json'}")
    print(f"  2. Validate: s2v validate {root / 'project.yaml'}")
    print(f"  3. Assemble: s2v assemble {root / 'project.yaml'}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    res = run_demo(args.directory)
    print(f"Demo complete! Wrote: {res['output']}")
    print(f"  Duration : {res['duration_sec']:.2f}s ({res['frames']} frames)")
    print(f"  Timeline : {res['timeline']}")
    if res["notes"]:
        print("  Notes    : " + " | ".join(res["notes"]))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    errors, warnings, segs = validate_project(cfg)
    print(f"Project '{cfg.name}': {len(segs)} segments")
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")
    if not errors:
        print("Validation PASSED.")
        return 0
    return 1


def _cmd_assemble(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    errors, warnings, _ = validate_project(cfg)
    for w in warnings:
        print(f"[WARN] {w}")
    if errors:
        for e in errors:
            print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    show_labels = True if args.labels else (False if args.no_labels else None)
    res = assemble_project(cfg, output_mp4=args.output, show_labels=show_labels, with_bgm=not args.no_bgm)
    print(f"Wrote {res['output']} ({res['frames']} frames, {res['duration_sec']:.2f}s)")
    print(f"Timeline: {res['timeline']}")
    return 0


def _cmd_concat(args: argparse.Namespace) -> int:
    res = concat_parts_zero_drift(args.parts, args.output, fps=args.fps)
    print(f"Joined {len(args.parts)} parts -> {args.output} ({res['total_frames']} frames, {res['duration_sec']:.2f}s)")
    return 0


def _cmd_audit_audio(args: argparse.Namespace) -> int:
    files = sorted(Path(p) for p in args.files)
    if len(files) == 1 and files[0].is_dir():
        files = sorted(files[0].glob("*.wav"))
    if not files:
        print("No WAV files found.", file=sys.stderr)
        return 1
    for f in files:
        m = audit_take(f)
        status = "PASS" if m.passed else "FAIL"
        print(
            f"[{status}] {m.path.name:<28} dur={m.duration_sec:4.2f}s med={m.median_hz:5.1f}Hz "
            f"swing={m.swing_st_per_sec:4.1f} end_peak={m.end_peak_st:+4.1f} final={m.final_st:+4.1f} score={m.score:5.2f}"
        )
    best = pick_best_take(files)
    print(f"\nRecommended best take: {best.path.name} (score={best.score:.2f})")
    return 0


def _cmd_upscale(args: argparse.Namespace) -> int:
    if args.backend == "realesrgan":
        if not args.model:
            print("--model path/to/RealESRGAN_x4plus.pth is required for realesrgan backend.", file=sys.stderr)
            return 1
        out = upscale_realesrgan(
            args.input,
            args.output,
            args.model,
            target_width=args.width,
            target_height=args.height,
            crf=args.crf,
        )
    elif args.backend == "mobile":
        out = export_mobile(args.input, args.output, target_mib=args.target_mib)
    else:
        out = upscale_ffmpeg(args.input, args.output, width=args.width, height=args.height, crf=args.crf)
    print(f"Exported: {out} ({out.stat().st_size / (1024 * 1024):.1f} MiB)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="s2v",
        description="Storyboard-to-Video Pipeline: beginner-friendly local AI video assembly, repair, and HD export.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("doctor", help="Check Python, FFmpeg, GPU, and ComfyUI environment.")
    sp.add_argument("--comfyui-url", default="http://127.0.0.1:8188")
    sp.set_defaults(func=_cmd_doctor)

    sp = sub.add_parser("init", help="Scaffold a new storyboard project directory.")
    sp.add_argument("directory", help="Target folder for the new project.")
    sp.add_argument("--empty", action="store_true", help="Skip generating synthetic placeholder assets.")
    sp.set_defaults(func=_cmd_init)

    sp = sub.add_parser("demo", help="Generate and render a complete 3-scene demo MP4 (no GPU required).")
    sp.add_argument("directory", nargs="?", default="demo_workspace")
    sp.set_defaults(func=_cmd_demo)

    sp = sub.add_parser("validate", help="Validate project.yaml and storyboard.json.")
    sp.add_argument("config", help="Path to project.yaml")
    sp.set_defaults(func=_cmd_validate)

    sp = sub.add_parser("assemble", help="Assemble storyboard into a zero-drift MP4 with BGM ducking.")
    sp.add_argument("config", help="Path to project.yaml")
    sp.add_argument("-o", "--output", help="Override output MP4 path.")
    sp.add_argument("--labels", action="store_true", help="Force debug clip labels on.")
    sp.add_argument("--no-labels", action="store_true", help="Force debug clip labels off.")
    sp.add_argument("--no-bgm", action="store_true", help="Skip background music mixing.")
    sp.set_defaults(func=_cmd_assemble)

    sp = sub.add_parser("concat", help="Join multiple MP4 parts with zero AAC priming drift.")
    sp.add_argument("output", help="Output lossless-audio MKV path.")
    sp.add_argument("parts", nargs="+", help="Ordered list of MP4 parts.")
    sp.add_argument("--fps", type=int, default=16)
    sp.set_defaults(func=_cmd_concat)

    sp = sub.add_parser("audit-audio", help="Score TTS candidate takes and recommend the cleanest one.")
    sp.add_argument("files", nargs="+", help="WAV files or folder containing WAV takes.")
    sp.set_defaults(func=_cmd_audit_audio)

    sp = sub.add_parser("upscale", help="Export Full HD (FFmpeg or Real-ESRGAN GPU) or mobile MP4.")
    sp.add_argument("input", help="Input MP4 video.")
    sp.add_argument("output", help="Output MP4 video.")
    sp.add_argument("--backend", choices=("ffmpeg", "realesrgan", "mobile"), default="ffmpeg")
    sp.add_argument("--model", help="Path to RealESRGAN_x4plus.pth (for --backend realesrgan).")
    sp.add_argument("--width", type=int, default=1920)
    sp.add_argument("--height", type=int, default=1080)
    sp.add_argument("--crf", type=int, default=16)
    sp.add_argument("--target-mib", type=float, default=26.0, help="Target size in MiB for mobile export.")
    sp.set_defaults(func=_cmd_upscale)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
