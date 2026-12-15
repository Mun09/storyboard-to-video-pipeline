# Storyboard-to-Video Pipeline (`s2v`)

> **[English README](README.en.md)** | **[상세 아키텍처](docs/WORKFLOW.md)** | **[ComfyUI / GPU 설치 가이드](docs/COMFYUI_SETUP.md)** | **[트러블슈팅](docs/TROUBLESHOOTING.md)**

스토리보드 이미지와 대본(음성)만으로 **립싱크·글자 깨짐 복원·광학 흐름 보정·배경음 자동 덕킹·1080p AI 업스케일**까지 한 번에 처리하는 로컬 AI 교육·설명 영상 제작 워크플로우입니다.

RTX 4060 / 5060(8 GB VRAM) 같은 개인용 GPU 환경에서 10분 이상 장편 AI 영상을 만들 때 실제로 부딪히는 문제들(입모양 지연, 말끝 무음 입 벙끗, 배경 글자 뭉개짐, 다중 파트 합본 시 오디오 밀림, 5초마다 자세가 초기화되는 루프 현상 등)을 코드로 자동 해결하도록 설계했습니다.

---

## 한눈에 보는 워크플로우

```mermaid
flowchart LR
    A["1. 스토리보드 & 대본\n(project.yaml + storyboard.json)"] --> B["2. 음성 정제 & 품질 감사\n(soxr 리샘플링, 음량 평준화, 테이크 자동 선별)"]
    B --> C["3. 로컬 GPU 클립 생성 (선택)\n(ComfyUI Wan 2.2 I2V / S2V)"]
    C --> D["4. AI 결함 자동 복원\n(글자 고정, SIFT 추적, 광학 흐름 보정, 클린플레이트)"]
    D --> E["5. 제로-드리프트 조립 & 고화질 출력\n(BGM 덕킹, 전환 암전, 1080p Real-ESRGAN)"]
```

---

## 초심자 5분 퀵스타트 (GPU 없이 바로 실행 가능)

Python 3.10+와 [FFmpeg](https://ffmpeg.org/download.html)만 설치되어 있으면 GPU나 ComfyUI 없이도 전체 파이프라인을 10초 만에 체험할 수 있습니다.

### 1. 저장소 클론 및 원클릭 설치

**Windows (PowerShell):**
```powershell
git clone https://github.com/Mun09/storyboard-to-video-pipeline.git
cd storyboard-to-video-pipeline
.\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
git clone https://github.com/Mun09/storyboard-to-video-pipeline.git
cd storyboard-to-video-pipeline
bash scripts/setup.sh
source .venv/bin/activate
```

### 2. 환경 점검 (`s2v doctor`)
```bash
s2v doctor
```
Python, FFmpeg, 필수 라이브러리, (선택) PyTorch CUDA 및 ComfyUI 연결 상태를 한 번에 점검합니다.

### 3. 내장 데모 영상 바로 만들어 보기 (`s2v demo`)
```bash
s2v demo
```
가상 스토리보드 3장 + 합성 음성 + 배경음악으로 `demo_workspace/output/demo_workspace.mp4`와 타임라인 `.txt`를 자동 생성합니다.
(2→3장면 사이 **2.0초 블랙 페이드 전환 여백**과 **배경음 자동 덕킹**이 바로 적용됩니다.)

---

## 내 영상 프로젝트 만들기 (3단계)

### Step 1. 프로젝트 틀 생성
```bash
s2v init my_video
```
아래 구조가 자동으로 만들어집니다.
```text
my_video/
├── project.yaml        # 해상도, FPS, BGM 덕킹, 전환 여백, ComfyUI 주소 설정
├── storyboard.json     # 장면별 이미지·음성·생성 클립·프롬프트 목록
├── assets/
│   ├── images/         # 스토리보드 PNG/JPG (16:9, 3:2 등 혼합 비율 자동 대응)
│   ├── audio/          # 대사·내레이션 WAV 파일
│   └── bgm/            # 배경음악 MP3/WAV (선택)
├── work/
│   ├── clips/          # ComfyUI Wan 2.2로 생성한 MP4 클립 (없으면 정지 이미지로 자동 렌더링)
│   └── masks/          # 정적 글자 고정 마스크 (<장면ID>.png, 선택)
└── output/             # 최종 MP4 및 타임라인(.txt) 출력 폴더
```

### Step 2. 설정 검증 및 조립
```bash
# 누락된 파일이나 오타가 없는지 사전 확인
s2v validate my_video/project.yaml

# 전체 조립 + 음성 정제 + 음량 통일(-19 dBFS) + BGM 자동 덕킹
s2v assemble my_video/project.yaml

# 검토용 구간 번호 라벨을 켜서 보고 싶을 때
s2v assemble my_video/project.yaml --labels
```

### Step 3. 고화질(1080p) 또는 휴대폰용 내보내기
```bash
# 방법 A: 빠른 1080p 고화질 출력 (CPU, FFmpeg Lanczos + 선명화)
s2v upscale my_video/output/my_video.mp4 my_video/output/my_video_1080p.mp4 --backend ffmpeg

# 방법 B: Real-ESRGAN AI 1080p 업스케일 (NVIDIA GPU 8 GB+ VRAM, OOM 시 자동 타일링)
s2v upscale my_video/output/my_video.mp4 my_video/output/my_video_1080p_ai.mp4 \
  --backend realesrgan --model /path/to/RealESRGAN_x4plus.pth

# 방법 C: 메신저/휴대폰 공유용 30 MiB 미만 2-pass 압축본
s2v upscale my_video/output/my_video.mp4 my_video/output/my_video_mobile.mp4 --backend mobile
```

---

## 주요 CLI 명령어 요약

| 명령어 | 설명 |
|---|---|
| `s2v doctor` | Python, FFmpeg, 필수 패키지, GPU, ComfyUI 연결 진단 |
| `s2v demo [폴더]` | GPU 없이 3장면 샘플 영상을 즉시 생성해 파이프라인 동작 확인 |
| `s2v init <폴더>` | 새 영상 프로젝트 폴더 및 `project.yaml` / `storyboard.json` 생성 |
| `s2v validate <project.yaml>` | 스토리보드 스키마 및 이미지·음성 파일 존재 여부 검증 |
| `s2v assemble <project.yaml>` | 음성 정제·립싱크 보정·결함 복원·전환 암전·BGM 덕킹 일괄 조립 |
| `s2v concat <out.mkv> <p1.mp4> ...` | 다중 파트 MP4를 AAC 프라이밍 밀림 없이 `0 ms` 오차로 무손실 결합 |
| `s2v audit-audio <wav폴더>` | TTS 내레이션 후보 여러 개를 음높이·끝음 기준으로 자동 채점해 최적 테이크 추천 |
| `s2v upscale <in.mp4> <out.mp4>` | 1080p(`ffmpeg` / `realesrgan`) 또는 휴대폰용(`mobile`) 출력 |

---

## 이 파이프라인이 자동으로 해결하는 실전 문제들

AI 영상 모델(Wan 2.2 I2V / S2V, Qwen3-TTS 등)을 그대로 이어 붙이면 생기는 고질적 문제들을 내장 모듈로 해결합니다. 자세한 원리와 해결법은 [트러블슈팅 가이드](docs/TROUBLESHOOTING.md)를 참고하세요.

- **첫 프레임 번짐 제거**: S2V 입력 음성에 1.0초 무음 패딩 후 조립 시 앞 16프레임 건너뛰기 (`wan_s2v.py`)
- **입모양 싱크 보정**: S2V 모델 특유의 ~2프레임 입모양 지연을 `talk_delay_frames`로 자동 정렬 (`assembler.py`)
- **말끝 무음 입 벙끗 제거**: 대사 종료 후 남는 7~11프레임의 무음 입 움직임을 자동 절단 (`talk_tail.py`)
- **배경 글자 깨짐 복원**: 정적 게시판은 조명 보정 글자 고정(`text_freeze.py`), 움직이는 카메라·손에 든 판은 SIFT 호모그래피 가림 인식 추적(`track_freeze.py`)
- **다인원 장면 얼굴 왜곡 완화**: 화자 영역만 확대 생성한 S2V 클립을 페더링으로 원경에 재합성(`closeup_paste.py`)
- **파트 합본 오디오 밀림 방지**: 파트별 AAC 디코딩 후 `프레임 수 × SR / FPS` 샘플 단위 정합 결합 (`concat_parts.py`)
- **장면 전환 호흡 조절**: `project.yaml`의 `pauses_before`로 원하는 장면 앞에 블랙 페이드 전환 여백 삽입

---

## 테스트 실행
```bash
pytest
```

## 라이선스
[MIT License](LICENSE)
