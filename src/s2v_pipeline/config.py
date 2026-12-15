"""Project configuration and storyboard schema loader/validator."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class VideoSettings:
    width: int = 960
    height: int = 540
    fps: int = 16
    crf: int = 18
    preset: str = "veryfast"
    show_labels: bool = False
    talk_delay_frames: float = 2.0
    s2v_skip_frames: int = 16
    narr_lead_sec: float = 0.3
    narr_gap_sec: float = 0.6
    narr_tail_sec: float = 0.5
    max_slow_ratio: float = 1.25


@dataclass
class AudioSettings:
    sample_rate: int = 48000
    speech_target_db: float = -19.0
    bgm_path: str | None = None
    bgm_bed_db: float = 12.0
    bgm_duck_db: float = 5.0
    bgm_loop_in_sec: float = 6.0
    bgm_xfade_sec: float = 6.0
    bgm_fade_out_sec: float = 4.0
    bgm_attack_sec: float = 0.08
    bgm_release_sec: float = 1.5
    bgm_hold_sec: float = 0.4
    narration_shelf_hz: float = 6500.0
    narration_shelf_db: float = -9.0
    narration_lp_hz: float = 11000.0


@dataclass
class RepairSettings:
    enable_text_freeze: bool = True
    enable_track_freeze: bool = True
    enable_morph: bool = True
    enable_still_skip: bool = True
    enable_talk_tail_trim: bool = True
    join_morph_half_frames: int = 4
    cut_morph_frames: int = 6
    luma_join_threshold: float = 1.5


@dataclass
class ComfyUISettings:
    url: str = "http://127.0.0.1:8188"
    i2v_high_model: str = "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"
    i2v_low_model: str = "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf"
    i2v_high_lora: str = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
    i2v_low_lora: str = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
    text_encoder: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
    vae: str = "wan_2.1_vae.safetensors"
    upscale_model: str = "RealESRGAN_x4plus.pth"
    i2v_width: int = 832
    i2v_height: int = 480
    i2v_piece_frames: int = 81
    s2v_width: int = 720
    s2v_height: int = 480


@dataclass
class ProjectConfig:
    root: Path
    name: str = "my_project"
    storyboard_path: str = "storyboard.json"
    images_dir: str = "assets/images"
    audio_dir: str = "assets/audio"
    clips_dir: str = "work/clips"
    masks_dir: str = "work/masks"
    output_dir: str = "output"
    video: VideoSettings = field(default_factory=VideoSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    repair: RepairSettings = field(default_factory=RepairSettings)
    comfyui: ComfyUISettings = field(default_factory=ComfyUISettings)
    pauses_before: dict[str, list[int]] = field(default_factory=dict)

    def resolve(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root / p).resolve()

    def load_storyboard(self) -> list[dict[str, Any]]:
        sb_path = self.resolve(self.storyboard_path)
        if not sb_path.exists():
            raise FileNotFoundError(f"Storyboard not found: {sb_path}")
        if sb_path.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(sb_path.read_text(encoding="utf-8"))
        else:
            data = json.loads(sb_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "segments" in data:
            return list(data["segments"])
        if isinstance(data, list):
            return data
        raise ValueError("Storyboard must be a list of segments or an object with a 'segments' list.")


def _merge_dc(dc_cls: type, raw: dict[str, Any] | None):
    if not raw:
        return dc_cls()
    valid = {f.name for f in dc_cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in raw.items() if k in valid}
    return dc_cls(**filtered)


def load_config(path: str | Path) -> ProjectConfig:
    cfg_path = Path(path).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    paths = raw.get("paths", {})
    return ProjectConfig(
        root=cfg_path.parent,
        name=raw.get("name", cfg_path.parent.name),
        storyboard_path=paths.get("storyboard", "storyboard.json"),
        images_dir=paths.get("images", "assets/images"),
        audio_dir=paths.get("audio", "assets/audio"),
        clips_dir=paths.get("clips", "work/clips"),
        masks_dir=paths.get("masks", "work/masks"),
        output_dir=paths.get("output", "output"),
        video=_merge_dc(VideoSettings, raw.get("video")),
        audio=_merge_dc(AudioSettings, raw.get("audio")),
        repair=_merge_dc(RepairSettings, raw.get("repair")),
        comfyui=_merge_dc(ComfyUISettings, raw.get("comfyui")),
        pauses_before={
            str(k): [int(x) for x in v]
            for k, v in (raw.get("pauses_before") or {}).items()
        },
    )


def validate_project(cfg: ProjectConfig) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Validate project configuration and storyboard files. Returns (errors, warnings, segments)."""
    errors: list[str] = []
    warnings: list[str] = []
    segments: list[dict[str, Any]] = []

    try:
        segments = cfg.load_storyboard()
    except Exception as exc:
        errors.append(str(exc))
        return errors, warnings, segments

    if not segments:
        errors.append("Storyboard contains 0 segments.")
        return errors, warnings, segments

    seen_ids: set[str] = set()
    images_dir = cfg.resolve(cfg.images_dir)
    audio_dir = cfg.resolve(cfg.audio_dir)

    for idx, seg in enumerate(segments):
        sid = seg.get("id")
        if not sid:
            errors.append(f"Segment #{idx} is missing required field 'id'.")
            continue
        if sid in seen_ids:
            errors.append(f"Duplicate segment id '{sid}'.")
        seen_ids.add(sid)

        kind = seg.get("kind", "narr")
        if kind not in ("narr", "line", "chorus", "silent"):
            errors.append(f"Segment '{sid}': invalid kind '{kind}' (use narr, line, chorus, or silent).")

        img_name = seg.get("image")
        if not img_name:
            errors.append(f"Segment '{sid}': missing 'image' field.")
        else:
            img_path = Path(img_name) if Path(img_name).is_absolute() else images_dir / img_name
            if not img_path.exists():
                errors.append(f"Segment '{sid}': image not found: {img_path}")

        aud_name = seg.get("audio")
        if kind != "silent":
            if not aud_name:
                warnings.append(f"Segment '{sid}': no 'audio' file specified (will render silence).")
            else:
                aud_path = Path(aud_name) if Path(aud_name).is_absolute() else audio_dir / aud_name
                if not aud_path.exists():
                    errors.append(f"Segment '{sid}': audio not found: {aud_path}")

        clip_name = seg.get("clip")
        if clip_name:
            clip_path = cfg.resolve(cfg.clips_dir) / clip_name if not Path(clip_name).is_absolute() else Path(clip_name)
            if not clip_path.exists():
                warnings.append(f"Segment '{sid}': generated clip not found yet ({clip_path}); will hold static image.")

    if cfg.audio.bgm_path:
        bgm = cfg.resolve(cfg.audio.bgm_path)
        if not bgm.exists():
            warnings.append(f"BGM file not found: {bgm} (assembly will skip BGM).")

    for pause_key, triple in cfg.pauses_before.items():
        if len(triple) != 3 or any(x < 0 for x in triple):
            errors.append(f"pauses_before['{pause_key}'] must be [fade_out, black, fade_in] non-negative frame counts.")
        elif pause_key not in seen_ids:
            warnings.append(f"pauses_before['{pause_key}'] does not match any segment id.")

    return errors, warnings, segments
