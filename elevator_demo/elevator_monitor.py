#!/usr/bin/env python3
"""
MIC-B5760 엘리베이터 안전 모니터링 실시간 멀티모달 엣지 AI 데모
- NPU (DX-M1 YOLOv8m-Pose): 인원 감지, 17개 인체 관절(키포인트) 추정, 쓰러짐(Fall) 및 다툼(Fight) 판별
- USB Audio (ALSA / XMOS XVF3800): 실시간 음압(RMS) 급상승 및 고주파 에너지 비율 분석을 통한 비명(Scream) 감지
- 한국어 음성 전사 및 도움 요청 감지
- 이상 징후 발생 시 즉각적인 시각 경보 + 비명/위험 시점 전후 스냅샷 자동 저장
"""

import collections
import ctypes
import glob
import http.client
import json
import math
import os
from queue import Empty, Full, Queue, SimpleQueue
import struct
import subprocess
import threading
import time
import tkinter as tk
from tkinter import scrolledtext
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk
from speech_help import SpeechWindows, help_request, normalize_transcript, recognizer_for, save_help_recording

try:
    from audio_vad import AlsaVadStreamer
except Exception:
    AlsaVadStreamer = None


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.json")
SNAPSHOT_DIR = os.path.join(SCRIPT_DIR, "snapshots")
HELP_RECORDINGS_DIR = os.path.join(SCRIPT_DIR, "help_recordings")
SCREAM_PROFILE = "full_level_v2"
LLM_REPORTS_PATH = os.path.join(SCRIPT_DIR, "llm_reports.jsonl")
LLM_HOST = os.environ.get("ELEVATOR_LLM_HOST", "192.168.0.89")
LLM_PORT = int(os.environ.get("ELEVATOR_LLM_PORT", "8080"))
LLM_ENDPOINT = "/api/chat"
SPEECH_MODE = os.environ.get("ELEVATOR_STT_BACKEND", "hybrid").lower()
USB_AUDIO_DEVICE = "plughw:CARD=Processor,DEV=0"

WIDTH = 640
HEIGHT = 480
FPS = 30
FRAME_BYTES = WIDTH * HEIGHT * 3

POSE_CONF_THRESH = 0.35
KP_VIS_THRESH = 0.35

DEFAULT_THRESHOLDS = {
    "fall_aspect": 1.18,      # 바운딩 박스 가로/세로 비율
    "fall_angle": 52.0,       # 상체(어깨-골반) 기울기(도)
    "scream_mult": 3.0,       # 배경 소음 대비 음압 배수
    "scream_hf": 0.24,        # 0.85~4.5kHz 고주파 에너지 비율
    "fight_dist": 0.55,       # 인원 간 정규화 중심 거리
    "fight_score": 2.0,       # 다툼 복합 판별 점수 기준
}


class AlsaAlertBeeper:
    """libasound.so.2 직접 호출을 통한 비차단(Non-blocking) 경보음 출력기"""

    def __init__(self, playback_device: str = USB_AUDIO_DEVICE):
        self.playback_device = playback_device
        self.lib = None
        self.lock = threading.Lock()
        self.last_beep_at = 0.0
        try:
            lib = ctypes.CDLL("libasound.so.2")
            lib.snd_pcm_open.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            lib.snd_pcm_open.restype = ctypes.c_int
            lib.snd_pcm_set_params.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_uint
            ]
            lib.snd_pcm_set_params.restype = ctypes.c_int
            lib.snd_pcm_writei.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            lib.snd_pcm_writei.restype = ctypes.c_long
            lib.snd_pcm_drop.argtypes = [ctypes.c_void_p]
            lib.snd_pcm_close.argtypes = [ctypes.c_void_p]
            self.lib = lib
        except Exception:
            self.lib = None

    def _tone_pcm(self, freq_hz: float, dur_sec: float, amp: float = 18000.0, sr: int = 48000, channels: int = 2) -> bytes:
        n = int(sr * dur_sec)
        fade = max(1, int(sr * 0.015))
        samples = []
        for i in range(n):
            env = 1.0
            if i < fade:
                env = i / fade
            elif i > n - fade:
                env = (n - i) / fade
            val = int(amp * env * math.sin(2.0 * math.pi * freq_hz * i / sr)) if freq_hz > 0 else 0
            val = max(-32767, min(32767, val))
            if channels == 2:
                samples.extend((val, val))
            else:
                samples.append(val)
        return struct.pack("<" + "h" * len(samples), *samples)

    def play_alarm(self, event_type: str, enabled: bool = True, cooldown: float = 2.0):
        if not enabled or self.lib is None:
            return
        now = time.time()
        if (now - self.last_beep_at) < cooldown:
            return
        self.last_beep_at = now

        patterns = {
            "FALL": [(880.0, 0.14), (0.0, 0.06), (660.0, 0.18), (0.0, 0.06), (880.0, 0.20)],
            "SCREAM": [(1320.0, 0.10), (0.0, 0.04), (1760.0, 0.10), (0.0, 0.04), (1320.0, 0.10), (0.0, 0.04), (1760.0, 0.14)],
            "FIGHT": [(1046.5, 0.12), (0.0, 0.05), (1046.5, 0.12), (0.0, 0.05), (1396.9, 0.22)],
            "HELP": [(740.0, 0.28), (0.0, 0.08), (1110.0, 0.28), (0.0, 0.08), (740.0, 0.32)],
            "TEST": [(987.8, 0.12), (0.0, 0.05), (1318.5, 0.18)],
        }
        seq = patterns.get(event_type, patterns["TEST"])

        def _worker():
            if not self.lock.acquire(blocking=False):
                return
            try:
                sr = 48000
                channels = 2
                for dev in (self.playback_device.encode(), b"default"):
                    pcm = ctypes.c_void_p()
                    # SND_PCM_PLAYBACK=0, SND_PCM_BLOCKING=0 (완전 재생 보장)
                    if self.lib.snd_pcm_open(ctypes.byref(pcm), dev, 0, 0) != 0:
                        continue
                    try:
                        # format=2 (S16_LE), access=3 (RW_INTERLEAVED), channels=2, rate=48000
                        if self.lib.snd_pcm_set_params(pcm, 2, 3, channels, sr, 1, 300000) == 0:
                            for freq, dur in seq:
                                frames = int(sr * dur)
                                buf = self._tone_pcm(freq, dur, amp=0.0 if freq <= 0 else 18000.0, sr=sr, channels=channels)
                                self.lib.snd_pcm_writei(pcm, buf, frames)
                            self.lib.snd_pcm_drain(pcm)
                            break
                    finally:
                        self.lib.snd_pcm_close(pcm)
            finally:
                self.lock.release()

        threading.Thread(target=_worker, daemon=True).start()

# COCO 17 Keypoints 스켈레톤 연결선
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # 머리/얼굴
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # 어깨/팔
    (5, 11), (6, 12), (11, 12),              # 몸통
    (11, 13), (13, 15), (12, 14), (14, 16),  # 다리
]


def find_usb_camera() -> str:
    configured = os.environ.get("ELEVATOR_CAMERA_DEVICE")
    if configured:
        return configured
    preferred = "/dev/v4l/by-id/usb-XCG-260923-Z_2093-video-index0"
    if os.path.exists(preferred):
        return preferred
    for vdir in sorted(glob.glob("/sys/class/video4linux/video*")):
        try:
            with open(os.path.join(vdir, "index"), "r", encoding="utf-8") as f:
                if f.read().strip() != "0":
                    continue
            dev_link = os.path.realpath(os.path.join(vdir, "device"))
            with open(os.path.join(vdir, "name"), "r", encoding="utf-8") as f:
                name = f.read().strip()
            if "usb" in dev_link.lower() or "usb" in name.lower() or "camera" in name.lower():
                return f"/dev/{os.path.basename(vdir)}"
        except OSError:
            continue
    raise RuntimeError("USB 카메라를 찾을 수 없습니다.")


def bbox_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix1 = max(x1, x2)
    iy1 = max(y1, y2)
    ix2 = min(x1 + w1, x2 + w2)
    iy2 = min(y1 + h1, y2 + h2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


class FallTimer:
    """Track consecutive fall-positive detections for spatially matched people."""

    dwell = 3.0
    max_frame_gap = 0.8
    min_iou = 0.25

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = []
        self.last_frame_at = None

    def update(self, persons, now):
        if self.last_frame_at is None or now - self.last_frame_at > self.max_frame_gap:
            self.previous = []
        candidates = []
        for prev_id, (old_bbox, _) in enumerate(self.previous):
            for person_id, person in enumerate(persons):
                iou = bbox_iou(old_bbox, person["bbox"])
                if iou >= self.min_iou:
                    candidates.append((iou, prev_id, person_id))

        used_previous = set()
        paired = {}
        for _, prev_id, person_id in sorted(candidates, reverse=True):
            if prev_id not in used_previous and person_id not in paired:
                used_previous.add(prev_id)
                paired[person_id] = prev_id

        next_frame = []
        for person_id, person in enumerate(persons):
            started = None
            if person["is_fall"]:
                if person_id in paired:
                    started = self.previous[paired[person_id]][1]
                if started is None:
                    started = now
            elapsed = now - started if started is not None else 0.0
            person["fall_seconds"] = elapsed
            person["fall_confirmed"] = elapsed >= self.dwell
            next_frame.append((person["bbox"], started))

        self.previous = next_frame
        self.last_frame_at = now


class FightTimer:
    """Measure continuous fight-positive observations within a camera stream."""

    dwell = 3.0
    max_frame_gap = 0.8

    def __init__(self):
        self.reset()

    def reset(self):
        self.started_at = None
        self.last_frame_at = None

    def update(self, positive, now):
        if not positive:
            self.reset()
            return 0.0
        if self.started_at is None or now - self.last_frame_at > self.max_frame_gap:
            self.started_at = now
        self.last_frame_at = now
        return now - self.started_at

    def elapsed(self, now):
        if self.started_at is None or now - self.last_frame_at > self.max_frame_gap:
            return 0.0
        return self.last_frame_at - self.started_at


def analyze_pose_person(item: dict, fall_aspect: float = 1.18, fall_angle: float = 52.0) -> dict:
    """개별 인원의 바운딩 박스 및 17개 키포인트로 쓰러짐(Fall) 및 공격 자세 분석"""
    bb = item.get("bounding_box", {})
    org = bb.get("origin", {})
    sz = bb.get("size", {})
    x, y, w, h = float(org.get("x", 0)), float(org.get("y", 0)), float(sz.get("x", 0)), float(sz.get("y", 0))
    pts = item.get("landmarks", {}).get("points", [])

    aspect = w / max(h, 1.0)
    fall_reasons = []

    # 1) 바운딩 박스 종횡비 (가로가 세로보다 넓고 하단 위치)
    if aspect >= fall_aspect and (y + h) > HEIGHT * 0.45:
        fall_reasons.append(f"가로비율({aspect:.2f})")

    # 2) 상체 기울기 및 머리-엉덩이 높이 차 (COCO: 0=코, 5=좌어깨, 6=우어깨, 11=좌골반, 12=우골반, 15/16=발목)
    def valid_pt(idx: int):
        if idx < len(pts) and pts[idx].get("visibility", 0.0) >= KP_VIS_THRESH:
            return float(pts[idx]["x"]), float(pts[idx]["y"])
        return None

    shoulders = [p for p in (valid_pt(5), valid_pt(6)) if p is not None]
    hips = [p for p in (valid_pt(11), valid_pt(12)) if p is not None]
    ankles = [p for p in (valid_pt(15), valid_pt(16)) if p is not None]
    nose = valid_pt(0)

    torso_angle_deg = 0.0
    if shoulders and hips:
        sx = sum(p[0] for p in shoulders) / len(shoulders)
        sy = sum(p[1] for p in shoulders) / len(shoulders)
        hx = sum(p[0] for p in hips) / len(hips)
        hy = sum(p[1] for p in hips) / len(hips)
        dx = abs(sx - hx)
        dy = abs(sy - hy)
        torso_angle_deg = math.degrees(math.atan2(dx, max(dy, 1e-3)))
        if torso_angle_deg >= fall_angle:
            fall_reasons.append(f"상체기울기({torso_angle_deg:.0f}°)")

    if nose and ankles:
        ay = sum(p[1] for p in ankles) / len(ankles)
        if abs(nose[1] - ay) < HEIGHT * 0.18:
            fall_reasons.append("머리-발목수평")

    # 팔 휘두름/올림 (다툼 보조 지표: 손목(9,10)이 어깨(5,6)보다 높거나 바깥으로 크게 뻗음)
    raised_hands = False
    wrists = [p for p in (valid_pt(9), valid_pt(10)) if p is not None]
    if shoulders and wrists:
        min_sy = min(p[1] for p in shoulders)
        if any(wy < min_sy - 10.0 for _, wy in wrists):
            raised_hands = True

    is_fall = len(fall_reasons) >= 1 and (aspect >= (fall_aspect * 0.88) or torso_angle_deg >= fall_angle)
    return {
        "bbox": (x, y, w, h),
        "conf": float(item.get("confidence", 0.0)),
        "points": pts,
        "center": (x + w * 0.5, y + h * 0.5),
        "diag": math.hypot(w, h),
        "is_fall": is_fall,
        "fall_reason": ",".join(fall_reasons),
        "raised_hands": raised_hands,
    }


def analyze_fight(
    persons: list[dict],
    prev_centers: list[tuple[float, float]],
    scream_active: bool,
    fight_dist: float = 0.55,
    fight_score: float = 2.0,
) -> tuple[bool, str]:
    """2인 이상 근접 + 바운딩박스 중첩/급격한 움직임 + 공격 자세/고성(비명) 결합 판별"""
    if len(persons) < 2:
        return False, ""

    best_score = 0.0
    best_reason = ""
    for i in range(len(persons)):
        for j in range(i + 1, len(persons)):
            p1, p2 = persons[i], persons[j]
            iou = bbox_iou(p1["bbox"], p2["bbox"])
            dist = math.hypot(p1["center"][0] - p2["center"][0], p1["center"][1] - p2["center"][1])
            avg_diag = max((p1["diag"] + p2["diag"]) * 0.5, 1.0)
            norm_dist = dist / avg_diag

            # 근접도 점수 (중심이 박스 대각선의 fight_dist 배 이내로 밀착)
            close_contact = norm_dist < fight_dist or iou > 0.12
            if not close_contact:
                continue

            score = 0.0
            reasons = []
            if iou > 0.15:
                score += 1.5
                reasons.append(f"신체접촉(IoU={iou:.2f})")
            elif norm_dist < fight_dist:
                score += 1.0
                reasons.append(f"초근접({norm_dist:.2f})")

            if p1["raised_hands"] or p2["raised_hands"]:
                score += 1.0
                reasons.append("팔휘두름")

            if scream_active:
                score += 1.5
                reasons.append("고성/비명동반")

            # 이전 프레임 대비 급격한 중심 이동량
            if prev_centers:
                motion = 0.0
                for p in (p1, p2):
                    d_min = min(math.hypot(p["center"][0] - pc[0], p["center"][1] - pc[1]) for pc in prev_centers)
                    motion = max(motion, d_min / max(p["diag"], 1.0))
                if motion > 0.12:
                    score += 1.0
                    reasons.append(f"격렬움직임({motion:.2f})")

            if score > best_score:
                best_score = score
                best_reason = "+".join(reasons)

    return (best_score >= fight_score), best_reason


def analyze_scream_chunk(
    chunk: np.ndarray,
    baseline_rms: float,
    scream_mult: float = DEFAULT_THRESHOLDS["scream_mult"],
    scream_hf: float = DEFAULT_THRESHOLDS["scream_hf"],
) -> tuple[bool, float, float, float]:
    """
    16kHz PCM 오디오 청크에서 비명(Scream) 판별:
    1) 음압(AC RMS) 급상승 (배경 소음 대비 scream_mult 배 이상 & 절대 기준 초과)
    2) 고주파 에너지 비율 (850Hz ~ 4.5kHz 대역 에너지 비중 >= scream_hf, 일반 저음 쿵 소리 배제)
    """
    x = chunk.astype(np.float32)
    x = x - float(np.mean(x))
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms < 1.0:
        return False, 0.0, 0.0, 0.0

    # FFT 스펙트럼 분석 (sr=16000Hz)
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / 16000.0)
    total_energy = float(np.sum(spec)) + 1e-9
    scream_band = (freqs >= 850.0) & (freqs <= 4500.0)
    high_ratio = float(np.sum(spec[scream_band])) / total_energy

    # 피크 주파수
    peak_freq = float(freqs[int(np.argmax(spec))])

    rms_gate = max(baseline_rms * scream_mult, 750.0)
    is_scream = (rms >= rms_gate) and (high_ratio >= scream_hf) and (peak_freq >= 500.0)
    return is_scream, rms, high_ratio, peak_freq


class ElevatorSafetyMonitor:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("MIC-B5760 엘리베이터 안전 모니터링 AI")
        self.root.geometry("1120x700+30+20")
        self.root.minsize(840, 540)
        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.root.bind("<Escape>", lambda _e: self.quit_app())

        self.running = True
        self.ai_enabled = True
        self.sound_enabled = True
        self.audio_capture_device = USB_AUDIO_DEVICE
        self.audio_playback_device = USB_AUDIO_DEVICE
        self.beeper = AlsaAlertBeeper(self.audio_playback_device)
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        self._save_timer = None
        self.config_loaded = self._load_config()
        self.device = find_usb_camera()

        self.latest_frame = None
        self.ai_input_frame = None
        self.frame_ring = collections.deque(maxlen=30)  # 최근 약 1~1.5초 프레임 링버퍼 (전후 스냅샷용)
        self.latest_persons = []
        self.prev_centers = []
        self.last_npu_ms = 0.0
        self.view_w = WIDTH
        self.view_h = HEIGHT

        # 상태 플래그 및 유지 타이머
        self.fall_hold_until = 0.0
        self.fall_timer = FallTimer()
        self.fight_hold_until = 0.0
        self.fight_timer = FightTimer()
        self.scream_hold_until = 0.0
        self.fall_detail = ""
        self.fight_detail = ""
        self.scream_detail = ""
        self.help_hold_until = 0.0
        self.help_detail = ""
        self.latest_speech_text = ""
        self.speech_status = "준비 중" if SPEECH_MODE != "off" else "꺼짐"
        self.speech_ready = threading.Event()
        self.speech_audio = Queue(maxsize=4)
        self.last_snapshot_time = {}
        self.last_llm_time = {}
        self.llm_busy = False
        self.llm_lock = threading.Lock()
        self.pending_help_summary = None
        self.recent_logs = collections.deque(maxlen=25)
        self.ui_tasks = SimpleQueue()
        self.llm_summary_text = "로컬 LLM 대기 중 (경보 발생 시 자동 요약)"

        # 오디오 상태
        self.audio_status = "초기화 중..."
        self.current_rms = 0.0
        self.baseline_rms = 450.0
        self.high_freq_ratio = 0.0

        self.frame_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.font = ImageFont.load_default()
        self.photo = None

        self._build_ui()
        self._start_pipelines()

    def _load_config(self) -> bool:
        if not os.path.exists(CONFIG_PATH):
            return False
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data.get("sound_enabled"), bool):
                self.sound_enabled = data["sound_enabled"]
            if isinstance(data.get("audio_capture_device"), str) and data["audio_capture_device"]:
                self.audio_capture_device = data["audio_capture_device"]
            if isinstance(data.get("audio_playback_device"), str) and data["audio_playback_device"]:
                self.audio_playback_device = data["audio_playback_device"]
                self.beeper.playback_device = self.audio_playback_device
            saved_th = data.get("thresholds", {})
            if isinstance(saved_th, dict):
                old_scream = {"scream_mult": 4.5, "scream_hf": 0.38}
                for k in DEFAULT_THRESHOLDS:
                    value = saved_th.get(k)
                    if not isinstance(value, (int, float)):
                        continue
                    if data.get("scream_profile") != SCREAM_PROFILE and value == old_scream.get(k):
                        continue
                    self.thresholds[k] = float(value)
            return True
        except Exception:
            return False

    def _save_config(self):
        self._save_timer = None
        try:
            with self.state_lock:
                payload = {
                    "sound_enabled": bool(self.sound_enabled),
                "audio_capture_device": self.audio_capture_device,
                "audio_playback_device": self.audio_playback_device,
                    "thresholds": {k: round(float(v), 4) for k, v in self.thresholds.items()},
                    "scream_profile": SCREAM_PROFILE,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            tmp_path = CONFIG_PATH + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, CONFIG_PATH)
        except Exception as e:
            self._append_log(f"[설정] 저장 오류: {e}")

    def _schedule_save_config(self, delay_ms: int = 350):
        if self._save_timer is not None:
            try:
                self.root.after_cancel(self._save_timer)
            except Exception:
                pass
        self._save_timer = self.root.after(delay_ms, self._save_config)

    def _build_ui(self):
        # 상단 경보 배너
        self.banner_var = tk.StringVar(value="정상 모니터링 중 (NORMAL)")
        self.banner_label = tk.Label(
            self.root,
            textvariable=self.banner_var,
            bg="#1f6feb",
            fg="white",
            font=("Sans", 14, "bold"),
            pady=8,
        )
        self.banner_label.pack(fill=tk.X)

        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 좌측: 실시간 카메라 + 스켈레톤/경보 오버레이
        left_panel = tk.Frame(main_frame, bg="#111111")
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_canvas = tk.Canvas(left_panel, bg="black", highlightthickness=0)
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas_img_id = None

        ctrl_bar = tk.Frame(left_panel, bg="#1e1e1e", pady=6, padx=8)
        ctrl_bar.pack(fill=tk.X, padx=8, pady=(0, 8))

        self.ai_btn = tk.Button(
            ctrl_bar,
            text="AI 감지: ON",
            command=self.toggle_ai,
            bg="#2ea043",
            fg="white",
            font=("Sans", 10, "bold"),
            padx=12,
        )
        self.ai_btn.pack(side=tk.LEFT)

        self.snap_btn = tk.Button(
            ctrl_bar,
            text="수동 스냅샷",
            command=lambda: self._capture_event_snapshots("MANUAL", "수동 캡처"),
            bg="#444c56",
            fg="white",
            font=("Sans", 10),
            padx=10,
        )
        self.snap_btn.pack(side=tk.LEFT, padx=6)

        self.sound_btn = tk.Button(
            ctrl_bar,
            text="경고음: ON" if self.sound_enabled else "경고음: OFF",
            command=self.toggle_sound,
            bg="#1f6feb" if self.sound_enabled else "#6e7781",
            fg="white",
            font=("Sans", 10, "bold"),
            padx=10,
        )
        self.sound_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.beep_test_btn = tk.Button(
            ctrl_bar,
            text="경고음 테스트",
            command=self.test_alarm_sound,
            bg="#444c56",
            fg="white",
            font=("Sans", 10),
            padx=10,
        )
        self.beep_test_btn.pack(side=tk.LEFT)

        self.quit_btn = tk.Button(
            ctrl_bar,
            text="종료 (ESC)",
            command=self.quit_app,
            bg="#cf222e",
            fg="white",
            font=("Sans", 10, "bold"),
            padx=12,
        )
        self.quit_btn.pack(side=tk.RIGHT)

        # 우측: 3대 이상징후 상태 카드 + 민감도 조절 + 이벤트 로그
        right_panel = tk.Frame(main_frame, width=380, bg="#f6f8fa", padx=10, pady=8)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)

        tk.Label(right_panel, text="엘리베이터 이상 징후 판별", font=("Sans", 11, "bold"), bg="#f6f8fa").pack(anchor="w")

        self.card_fall = self._make_status_card(right_panel, "1. 쓰러짐 (Fall - Pose)", "정상")
        self.card_scream = self._make_status_card(right_panel, "2. 비명 (Scream - Audio)", "정상")
        self.card_fight = self._make_status_card(right_panel, "3. 다툼 (Fight - Pose+Audio)", "정상")
        self.card_help = self._make_status_card(right_panel, "4. 음성 도움 요청", "대기")
        self.card_help["detail"].configure(wraplength=325, justify=tk.LEFT)

        self.info_label = tk.Label(
            right_panel,
            text="카메라/마이크 준비 중...",
            justify=tk.LEFT,
            bg="#ffffff",
            relief=tk.GROOVE,
            padx=8,
            pady=5,
            font=("Sans", 9),
        )
        self.info_label.pack(fill=tk.X, pady=(4, 4))

        self._build_tuning_panel(right_panel)

        llm_box = tk.LabelFrame(
            right_panel,
            text="로컬 LLM 실시간 상황 브리핑 (Qwen2.5)",
            font=("Sans", 9, "bold"),
            bg="#f6f8fa",
            fg="#0969da",
            padx=6,
            pady=4,
        )
        llm_box.pack(fill=tk.X, pady=(0, 6))

        llm_hdr = tk.Frame(llm_box, bg="#f6f8fa")
        llm_hdr.pack(fill=tk.X, pady=(0, 3))

        tk.Label(
            llm_hdr,
            text="관제 상황 자동 요약",
            font=("Sans", 8, "bold"),
            bg="#f6f8fa",
            fg="#57606a",
        ).pack(side=tk.LEFT)

        self.llm_test_btn = tk.Button(
            llm_hdr,
            text="LLM 요약 테스트",
            command=self.test_llm_summary,
            bg="#0969da",
            fg="white",
            font=("Sans", 8, "bold"),
            padx=8,
            pady=1,
            relief=tk.FLAT,
            cursor="hand2",
        )
        self.llm_test_btn.pack(side=tk.RIGHT)

        self.llm_summary_lbl = tk.Label(
            llm_box,
            text=self.llm_summary_text,
            justify=tk.LEFT,
            wraplength=340,
            bg="#ffffff",
            fg="#24292f",
            relief=tk.FLAT,
            padx=6,
            pady=5,
            font=("Sans", 8),
            anchor="w",
        )
        self.llm_summary_lbl.pack(fill=tk.X)

        tk.Label(right_panel, text="이벤트 감지 로그 & 자동 캡처", font=("Sans", 10, "bold"), bg="#f6f8fa").pack(anchor="w")
        self.log_box = scrolledtext.ScrolledText(right_panel, height=6, font=("Monospace", 8))
        self.log_box.pack(fill=tk.BOTH, expand=True, pady=(3, 0))
        self._append_log(f"시스템 시작 (Camera: {self.device})")
        if self.config_loaded:
            self._append_log(f"저장된 설정 불러옴: {os.path.basename(CONFIG_PATH)}")
        self._append_log(f"스냅샷 저장 경로: {SNAPSHOT_DIR}")


    def _build_tuning_panel(self, parent: tk.Widget):
        box = tk.LabelFrame(
            parent,
            text="민감도 / 임계값 실시간 튜닝",
            font=("Sans", 9, "bold"),
            bg="#f6f8fa",
            fg="#24292f",
            padx=6,
            pady=4,
        )
        box.pack(fill=tk.X, pady=(2, 6))

        self.tune_vars = {}
        specs = [
            ("fall_angle", "쓰러짐 각도(°)", 30.0, 80.0, 1.0, "{:.0f}°"),
            ("fall_aspect", "쓰러짐 가로비", 0.85, 1.80, 0.05, "{:.2f}"),
            ("scream_mult", "비명 음압배수", 2.0, 9.0, 0.5, "{:.1f}x"),
            ("scream_hf", "비명 고주파비", 0.20, 0.70, 0.02, "{:.2f}"),
            ("fight_dist", "다툼 근접거리", 0.30, 0.90, 0.05, "{:.2f}"),
            ("fight_score", "다툼 판별점수", 1.0, 3.5, 0.5, "{:.1f}"),
        ]

        for row_idx, (key, label_txt, vmin, vmax, step, fmt) in enumerate(specs):
            tk.Label(box, text=label_txt, font=("Sans", 8), bg="#f6f8fa", anchor="w").grid(
                row=row_idx, column=0, sticky="w", padx=(0, 4)
            )
            var = tk.DoubleVar(value=self.thresholds[key])
            self.tune_vars[key] = var
            val_lbl = tk.Label(
                box,
                text=fmt.format(self.thresholds[key]),
                font=("Monospace", 8, "bold"),
                bg="#f6f8fa",
                width=5,
                anchor="e",
            )
            val_lbl.grid(row=row_idx, column=2, sticky="e")

            def _on_slide(val_str, k=key, lbl=val_lbl, f=fmt):
                v = float(val_str)
                lbl.configure(text=f.format(v))
                with self.state_lock:
                    self.thresholds[k] = v
                self._schedule_save_config()

            scl = tk.Scale(
                box,
                from_=vmin,
                to=vmax,
                resolution=step,
                orient=tk.HORIZONTAL,
                variable=var,
                showvalue=False,
                length=165,
                sliderlength=14,
                bg="#f6f8fa",
                highlightthickness=0,
                command=_on_slide,
            )
            scl.grid(row=row_idx, column=1, sticky="ew")

        box.columnconfigure(1, weight=1)
        reset_btn = tk.Button(
            box,
            text="기본값 복원",
            command=self.reset_thresholds,
            bg="#eaeef2",
            fg="#24292f",
            font=("Sans", 8),
            pady=1,
        )
        reset_btn.grid(row=len(specs), column=0, columnspan=3, sticky="e", pady=(3, 0))

    def reset_thresholds(self):
        with self.state_lock:
            self.thresholds = dict(DEFAULT_THRESHOLDS)
        for k, v in DEFAULT_THRESHOLDS.items():
            if k in self.tune_vars:
                self.tune_vars[k].set(v)
        self._save_config()
        self._append_log("민감도 임계값을 기본값으로 복원하고 저장했습니다.")

    def toggle_sound(self):
        self.sound_enabled = not self.sound_enabled
        if self.sound_enabled:
            self.sound_btn.configure(text="경고음: ON", bg="#1f6feb")
            self._append_log("스피커 경고음 출력 활성화")
        else:
            self.sound_btn.configure(text="경고음: OFF", bg="#6e7781")
            self._append_log("스피커 경고음 출력 음소거")
        self._save_config()

    def test_alarm_sound(self):
        self._append_log("스피커 경고음 테스트 출력")
        self.beeper.play_alarm("TEST", enabled=True, cooldown=0.3)

    def _make_status_card(self, parent: tk.Widget, title: str, initial_state: str) -> dict:
        frame = tk.Frame(parent, bg="#ffffff", relief=tk.RIDGE, bd=1, padx=8, pady=6)
        frame.pack(fill=tk.X, pady=4)
        top = tk.Frame(frame, bg="#ffffff")
        top.pack(fill=tk.X)
        title_lbl = tk.Label(top, text=title, font=("Sans", 9, "bold"), bg="#ffffff", fg="#24292f")
        title_lbl.pack(side=tk.LEFT)
        badge_lbl = tk.Label(top, text=initial_state, font=("Sans", 9, "bold"), bg="#dafbe1", fg="#1a7f37", padx=6, pady=1)
        badge_lbl.pack(side=tk.RIGHT)
        detail_lbl = tk.Label(frame, text="이상 징후 없음", font=("Sans", 8), bg="#ffffff", fg="#57606a", anchor="w")
        detail_lbl.pack(fill=tk.X, pady=(2, 0))
        return {"frame": frame, "badge": badge_lbl, "detail": detail_lbl}

    def _append_log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}\n"
        self.recent_logs.append(line.strip())
        def _do():
            if not self.running:
                return
            self.log_box.insert(tk.END, line)
            self.log_box.see(tk.END)
        self.ui_tasks.put(_do)

    def _set_llm_summary(self, text: str):
        self.llm_summary_text = text
        def _do():
            if not self.running:
                return
            if hasattr(self, "llm_summary_lbl"):
                self.llm_summary_lbl.configure(text=text)
            if hasattr(self, "llm_test_btn"):
                if self.llm_busy:
                    self.llm_test_btn.configure(text="분석 중...", state=tk.DISABLED, bg="#6e7781")
                else:
                    self.llm_test_btn.configure(text="LLM 요약 테스트", state=tk.NORMAL, bg="#0969da")
        self.ui_tasks.put(_do)

    def _query_local_llm(self, prompt_text: str) -> str:
        payload = json.dumps({
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "당신은 빌딩 엘리베이터 안전 관제 AI입니다. "
                        "입력된 센서 경보, 인원 수, 스냅샷 파일명, 최근 로그를 바탕으로 "
                        "관제실 근무자에게 전달할 상황 요약과 즉시 조치 권고를 한국어 2~3문장으로 간결하게 작성하세요."
                    ),
                },
                {"role": "user", "content": prompt_text},
            ]
        }, ensure_ascii=False).encode("utf-8")

        conn = http.client.HTTPConnection(LLM_HOST, LLM_PORT, timeout=45)
        try:
            conn.request("POST", LLM_ENDPOINT, body=payload, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}")
            chunks = []
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                obj = json.loads(line[6:])
                if obj.get("delta"):
                    chunks.append(obj["delta"])
                if obj.get("done"):
                    break
            return "".join(chunks).strip()
        finally:
            conn.close()

    def _trigger_llm_summary(self, event_type: str, detail: str, snapshot_files: list[str], cooldown: float = 8.0):
        now = time.time()
        with self.llm_lock:
            if not self.running or now - self.last_llm_time.get(event_type, 0.0) < cooldown:
                return
            if self.llm_busy:
                if event_type == "HELP":
                    self.pending_help_summary = (detail, snapshot_files)
                return
            self.last_llm_time[event_type] = now
            self.llm_busy = True

        with self.state_lock:
            person_cnt = len(self.latest_persons)
            rms = self.current_rms
            base_rms = self.baseline_rms
            hf_ratio = self.high_freq_ratio
            fall_on = now < self.fall_hold_until
            scream_on = now < self.scream_hold_until
            fight_on = now < self.fight_hold_until

        logs_snapshot = "\n".join(list(self.recent_logs)[-8:])
        ts_human = time.strftime("%Y-%m-%d %H:%M:%S")
        event_names = {"FALL": "쓰러짐(응급 낙상)", "SCREAM": "비명/고성", "FIGHT": "폭행/다툼"}
        event_names["HELP"] = "음성 도움 요청"
        ev_label = event_names.get(event_type, event_type)

        prompt_text = (
            f"- 발생시각: {ts_human}\n"
            f"- 주 경보유형: {ev_label} ({detail})\n"
            f"- 동시 활성경보: 쓰러짐={fall_on}, 비명={scream_on}, 다툼={fight_on}\n"
            f"- 현재 탑승인원: {person_cnt}명 | 음압 RMS={rms:.0f}(기준 {base_rms:.0f}), 고주파비={hf_ratio*100:.0f}%\n"
            f"- 저장 스냅샷: {', '.join(snapshot_files) if snapshot_files else '없음'}\n"
            f"- 최근 이벤트 로그:\n{logs_snapshot}"
        )

        if event_type == "HELP":
            prompt_text = (
                f"엘리베이터에서 음성 도움 요청이 감지됐습니다. 감지 표현: {detail}. "
                "관제요원에게 내부 상황을 즉시 확인하라는 한국어 안내를 한 문장으로 작성하세요. "
                "확인되지 않은 사고 원인이나 부상은 추정하지 마세요."
            )
        self._set_llm_summary(f"[{time.strftime('%H:%M:%S')}] {ev_label} 감지 — 로컬 LLM 상황 분석 중...")

        def _worker():
            t0 = time.time()
            try:
                summary = self._query_local_llm(prompt_text)
                if not summary:
                    summary = f"{ev_label} 경보가 감지되었습니다. 저장된 스냅샷({', '.join(snapshot_files)})을 즉시 확인하세요."
                dt = time.time() - t0
                header = f"[{time.strftime('%H:%M:%S')} | {ev_label} | {dt:.1f}s]"
                self._set_llm_summary(f"{header}\n{summary}")
                self._append_log(f"[LLM 요약] {summary.replace(chr(10), ' ')}")

                record = {
                    "timestamp": ts_human,
                    "event_type": event_type,
                    "detail": detail,
                    "person_count": person_cnt,
                    "snapshots": snapshot_files,
                    "summary": summary,
                    "elapsed_sec": round(dt, 2),
                }
                with open(LLM_REPORTS_PATH, "a", encoding="utf-8") as rf:
                    rf.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as e:
                fallback = f"[{time.strftime('%H:%M:%S')}] {ev_label} 경보 발생 ({detail}) — LLM 응답 지연({e})"
                self._set_llm_summary(fallback)
                self._append_log(f"[LLM 오류] {e}")
            finally:
                with self.llm_lock:
                    self.llm_busy = False
                    pending_help = self.pending_help_summary
                    self.pending_help_summary = None
                if pending_help:
                    self._trigger_llm_summary("HELP", *pending_help, cooldown=0.0)

        threading.Thread(target=_worker, daemon=True).start()

    def test_llm_summary(self):
        if self.llm_busy:
            self._append_log("[LLM 테스트] 이미 요약 생성이 진행 중입니다.")
            return

        ts_sample = time.strftime("%Y%m%d_%H%M%S")
        sample_snaps = [
            f"{ts_sample}_FALL_before.jpg",
            f"{ts_sample}_FALL_now.jpg",
            f"{ts_sample}_FALL_after.jpg",
        ]
        sample_detail = "종횡비=1.78, 상체기울기=74° (시연용 샘플 경보)"
        self._append_log("[LLM 테스트] 샘플 쓰러짐 경보로 로컬 LLM 요약 요청")
        self._trigger_llm_summary(
            event_type="FALL",
            detail=sample_detail,
            snapshot_files=sample_snaps,
            cooldown=0.0,
        )

    def _on_canvas_resize(self, event):
        if event.width > 10 and event.height > 10:
            self.view_w = event.width
            self.view_h = event.height

    def toggle_ai(self):
        self.ai_enabled = not self.ai_enabled
        if self.ai_enabled:
            self.ai_btn.configure(text="AI 감지: ON", bg="#2ea043")
            self._append_log("AI 감지 활성화")
        else:
            self.ai_btn.configure(text="AI 감지: OFF", bg="#6e7781")
            with self.state_lock:
                self.latest_persons = []
                self.fall_hold_until = 0.0
                self.fall_timer.reset()
                self.fight_hold_until = 0.0
                self.fight_timer.reset()
            self._append_log("AI 감지 일시정지")


    def _start_pipelines(self):
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        gst_cmd = [
            "gst-launch-1.0",
            "-q",
            "v4l2src", f"device={self.device}",
            "!", f"image/jpeg,width={WIDTH},height={HEIGHT},framerate={FPS}/1",
            "!", "jpegdec",
            "!", "videoconvert",
            "!", f"video/x-raw,format=RGB,width={WIDTH},height={HEIGHT}",
            "!", "fdsink", "fd=1",
        ]
        self.proc = subprocess.Popen(
            gst_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=FRAME_BYTES * 2,
        )
        self.pipeline_threads = [
            threading.Thread(target=worker, daemon=True)
            for worker in (self._read_frames, self._npu_worker, self._audio_worker)
        ]
        if SPEECH_MODE != "off":
            self.pipeline_threads.append(threading.Thread(target=self._speech_worker, daemon=True))
        for thread in self.pipeline_threads:
            thread.start()
        self.root.after(20, self._update_ui)

    def _read_frames(self):
        stdout = self.proc.stdout
        while self.running and stdout is not None:
            buf = bytearray()
            while len(buf) < FRAME_BYTES:
                chunk = stdout.read(FRAME_BYTES - len(buf))
                if not chunk:
                    if self.running:
                        error = self.proc.stderr.read().decode("utf-8", errors="replace").strip()
                        self._append_log(f"[영상] 카메라 스트림 종료: {error or self.device}")
                    return
                buf.extend(chunk)
            raw = bytes(buf)
            now = time.time()
            with self.frame_lock:
                self.latest_frame = raw
                self.ai_input_frame = raw
                self.frame_ring.append((now, raw))

    def _capture_event_snapshots(self, event_type: str, detail: str, cooldown: float = 4.0):
        now = time.time()
        last_t = self.last_snapshot_time.get(event_type, 0.0)
        if event_type != "MANUAL" and (now - last_t) < cooldown:
            return
        self.last_snapshot_time[event_type] = now

        with self.frame_lock:
            ring_copy = list(self.frame_ring)
            curr_raw = self.latest_frame

        if curr_raw is None and not ring_copy:
            if event_type == "HELP":
                self._trigger_llm_summary(event_type, detail, [])
            return

        ts_str = time.strftime("%Y%m%d_%H%M%S")
        saved_files = []
        # 이벤트 직전 프레임 (링버퍼 앞쪽)
        if len(ring_copy) >= 10:
            before_raw = ring_copy[0][1]
            p_before = os.path.join(SNAPSHOT_DIR, f"{ts_str}_{event_type}_before.jpg")
            Image.frombytes("RGB", (WIDTH, HEIGHT), before_raw).save(p_before, quality=90)
            saved_files.append(os.path.basename(p_before))

        # 이벤트 발생 시점 프레임
        now_raw = curr_raw if curr_raw is not None else ring_copy[-1][1]
        p_now = os.path.join(SNAPSHOT_DIR, f"{ts_str}_{event_type}_now.jpg")
        Image.frombytes("RGB", (WIDTH, HEIGHT), now_raw).save(p_now, quality=90)
        saved_files.append(os.path.basename(p_now))

        # 0.7초 후 사후 프레임 비동기 저장
        def _save_after():
            time.sleep(0.7)
            if not self.running:
                return
            with self.frame_lock:
                after_raw = self.latest_frame
            all_files = list(saved_files)
            if after_raw is not None:
                p_after = os.path.join(SNAPSHOT_DIR, f"{ts_str}_{event_type}_after.jpg")
                Image.frombytes("RGB", (WIDTH, HEIGHT), after_raw).save(p_after, quality=90)
                all_files.append(os.path.basename(p_after))
                self._append_log(f"[{event_type}] 캡처 완료: {', '.join(all_files)} ({detail})")
            if event_type != "MANUAL":
                self._trigger_llm_summary(event_type, detail, all_files)

        threading.Thread(target=_save_after, daemon=True).start()


    def _npu_worker(self):
        pose = None
        try:
            from dx_pose import DxPose
            pose = DxPose(POSE_CONF_THRESH)
            self._append_log("[영상] DX-M1 YOLOv8m-Pose 모델 준비 완료")
            while self.running:
                if not self.ai_enabled:
                    time.sleep(0.05)
                    continue
                with self.frame_lock:
                    raw = self.ai_input_frame
                    self.ai_input_frame = None
                if raw is None:
                    time.sleep(0.01)
                    continue

                t0 = time.time()
                rgb = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
                items = pose.infer(rgb)
                dt_ms = (time.time() - t0) * 1000.0

                with self.state_lock:
                    th = dict(self.thresholds)

                persons = [
                    analyze_pose_person(it, fall_aspect=th["fall_aspect"], fall_angle=th["fall_angle"])
                    for it in items
                ]
                now = time.time()
                alerts = []
                with self.state_lock:
                    if not self.ai_enabled:
                        continue
                    frame_at = time.monotonic()
                    self.fall_timer.update(persons, frame_at)
                    scream_active = now < self.scream_hold_until
                    is_fight, fight_reason = analyze_fight(
                        persons,
                        self.prev_centers,
                        scream_active,
                        fight_dist=th["fight_dist"],
                        fight_score=th["fight_score"],
                    )
                    self.prev_centers = [p["center"] for p in persons]
                    self.latest_persons = persons
                    self.last_npu_ms = dt_ms

                    fall_persons = [p for p in persons if p["fall_confirmed"]]
                    if fall_persons:
                        was_active = now < self.fall_hold_until
                        self.fall_hold_until = now + 2.5
                        self.fall_detail = fall_persons[0]["fall_reason"]
                        if not was_active:
                            alerts.append(("FALL", "쓰러짐", self.fall_detail))

                    fight_seconds = self.fight_timer.update(is_fight, frame_at)
                    if fight_seconds >= self.fight_timer.dwell:
                        was_active = now < self.fight_hold_until
                        self.fight_hold_until = now + 2.5
                        self.fight_detail = fight_reason
                        if not was_active:
                            alerts.append(("FIGHT", "다툼", self.fight_detail))

                for event, label, detail in alerts:
                    self._append_log(f"[경보] {label} 감지! ({detail})")
                    self.beeper.play_alarm(event, enabled=self.sound_enabled)
                    try:
                        self._capture_event_snapshots(event, detail)
                    except OSError as error:
                        self._append_log(f"[스냅샷] {label} 경보 영상 저장 실패: {error}")
        except Exception as error:
            self._append_log(f"[영상] DX-M1 추론 실패: {error}")
        finally:
            if pose is not None:
                pose.close()

    def _speech_worker(self):
        retry_at = 0.0
        recognizer = None
        while self.running:
            if recognizer is None:
                if time.monotonic() < retry_at:
                    time.sleep(0.2)
                    continue
                try:
                    recognizer = recognizer_for(SPEECH_MODE)
                except Exception as error:
                    self.speech_status = (
                        "DX-M1 음성 서버 또는 모델 연결 대기" if SPEECH_MODE == "dxm1" else "음성 모델 시작 대기"
                    )
                    self._append_log(f"[음성 인식] {self.speech_status}: {error}")
                    retry_at = time.monotonic() + 5.0
                    continue
                self.speech_status = recognizer.label
                self.speech_ready.set()
                self._append_log(f"[음성 인식] {recognizer.label} 준비 완료")
            try:
                captured_at, audio = self.speech_audio.get(timeout=0.25)
            except Empty:
                continue
            try:
                transcript = recognizer.transcribe(audio)
            except Exception as error:
                self.speech_ready.clear()
                self.speech_status = "음성 모델 재연결 중"
                self._append_log(f"[음성 인식] 추론 실패: {error}")
                if hasattr(recognizer, "close"):
                    recognizer.close()
                recognizer = None
                retry_at = time.monotonic() + 5.0
                continue
            if self.running:
                self._handle_help_transcript(transcript, captured_at, audio)
        self.speech_ready.clear()
        if hasattr(recognizer, "close"):
            recognizer.close()

    def _handle_help_transcript(self, transcript, captured_at, audio):
        text = normalize_transcript(transcript)
        if not text:
            return
        matched = help_request(text)
        with self.state_lock:
            self.latest_speech_text = text[:130]
            if not matched:
                return
            now = time.monotonic()
            active = now < self.help_hold_until
            self.help_hold_until = now + 12.0
            self.help_detail = self.latest_speech_text
        try:
            wav_path, text_path = save_help_recording(HELP_RECORDINGS_DIR, captured_at, audio, text)
            self._append_log(f"[저장] 도움 요청: {wav_path.name}, {text_path.name}")
        except OSError as error:
            self._append_log(f"[저장] 도움 요청 저장 실패: {error}")
        if active:
            return
        self._append_log(f"[경보] 음성 도움 요청: {self.help_detail}")
        self.beeper.play_alarm("HELP", enabled=self.sound_enabled, cooldown=0.0)
        try:
            self._capture_event_snapshots("HELP", matched, cooldown=0.0)
        except OSError as error:
            self._append_log(f"[스냅샷] 음성 경보 영상 저장 실패: {error}")
            self._trigger_llm_summary("HELP", matched, [])

    def _audio_worker(self):
        if AlsaVadStreamer is None:
            with self.state_lock:
                self.audio_status = "오디오 모듈 로드 실패"
            self._append_log("[오디오] AlsaVadStreamer 임포트 실패 (비전 전용 모드)")
            return

        streamer = None
        windows = SpeechWindows()
        scream_chunks = collections.deque(maxlen=3)
        last_overrun_at = float("-inf")
        try:
            streamer = AlsaVadStreamer(sample_rate=16000, chunk_ms=80, device=self.audio_capture_device)
            streamer.start()
            streamer.calibrate_noise_floor(duration_sec=1.0, speech_channel=True)
            base = max(streamer.noise_floor_rms, 30.0)
            with self.state_lock:
                self.baseline_rms = base
                self.audio_status = f"card {streamer.card_idx} ({streamer.card_id}) 활성"
            speech_input = "XVF3800 왼쪽 채널" if streamer.channels == 2 else "모노"
            self._append_log(f"[오디오] USB 마이크 연결 완료 (비명 기준 RMS={base:.0f}, 음성={speech_input})")

            while self.running:
                inputs = streamer.read_inputs()
                if inputs is None:
                    scream_chunks.clear()
                    windows.reset()
                    continue
                _, speech_chunk = inputs
                with self.state_lock:
                    sm = self.thresholds["scream_mult"]
                    shf = self.thresholds["scream_hf"]
                scream_candidate, rms, high_ratio, peak_freq = analyze_scream_chunk(
                    speech_chunk, self.baseline_rms, scream_mult=sm, scream_hf=shf
                )
                scream_chunks.append(scream_candidate)
                is_scream = scream_candidate and sum(scream_chunks) >= 2
                now = time.time()
                scream_event = ""
                with self.state_lock:
                    self.current_rms = rms
                    self.high_freq_ratio = high_ratio
                    if not scream_candidate and rms < self.baseline_rms * 2.2:
                        self.baseline_rms = 0.96 * self.baseline_rms + 0.04 * max(rms, 25.0)
                    if is_scream:
                        was_active = now < self.scream_hold_until
                        self.scream_hold_until = now + 2.5
                        self.scream_detail = f"RMS={rms:.0f}, 고주파={high_ratio*100:.0f}%, {peak_freq:.0f}Hz"
                        if not was_active:
                            scream_event = self.scream_detail
                if scream_event:
                    self._append_log(f"[경보] 비명/고성 감지! ({scream_event})")
                    self.beeper.play_alarm("SCREAM", enabled=self.sound_enabled)
                    try:
                        self._capture_event_snapshots("SCREAM", scream_event)
                    except OSError as error:
                        self._append_log(f"[스냅샷] 비명 경보 영상 저장 실패: {error}")
                if self.speech_ready.is_set():
                    for window in windows.add(speech_chunk, now):
                        try:
                            self.speech_audio.put_nowait(window)
                        except Full:
                            if now - last_overrun_at >= 5.0:
                                self._append_log("[음성 인식] 전사 지연으로 5초 구간을 놓쳤습니다.")
                                last_overrun_at = now
                else:
                    windows.reset()
        except Exception as e:
            with self.state_lock:
                self.audio_status = f"마이크 오류: {e}"
            self._append_log(f"[오디오] 경고: {e}")
        finally:
            if streamer is not None:
                streamer.close()


    def _draw_overlays(self, img: Image.Image, persons: list[dict], fight_active: bool) -> Image.Image:
        draw = ImageDraw.Draw(img)
        for idx, p in enumerate(persons, start=1):
            x, y, w, h = p["bbox"]
            is_fall = p.get("fall_confirmed", False)
            color = (255, 59, 48) if is_fall else ((255, 149, 0) if fight_active else (46, 204, 113))
            draw.rectangle([x, y, x + w, y + h], outline=color, width=3)

            tag = f"P{idx} FALL" if is_fall else f"P{idx} ({p['conf']:.2f})"
            draw.rectangle([x, max(0, y - 16), x + len(tag) * 7 + 8, max(16, y)], fill=color)
            draw.text((x + 4, max(2, y - 14)), tag, fill=(255, 255, 255), font=self.font)

            pts = p["points"]
            for i1, i2 in SKELETON_EDGES:
                if i1 < len(pts) and i2 < len(pts):
                    if pts[i1].get("visibility", 0) >= KP_VIS_THRESH and pts[i2].get("visibility", 0) >= KP_VIS_THRESH:
                        draw.line(
                            [(pts[i1]["x"], pts[i1]["y"]), (pts[i2]["x"], pts[i2]["y"])],
                            fill=(0, 229, 255),
                            width=2,
                        )
            for kp in pts:
                if kp.get("visibility", 0) >= KP_VIS_THRESH:
                    kx, ky = kp["x"], kp["y"]
                    draw.ellipse([kx - 3, ky - 3, kx + 3, ky + 3], fill=(255, 234, 0), outline=(0, 0, 0))
        return img

    def _set_card_state(self, card: dict, active: bool, detail_text: str):
        if active:
            card["frame"].configure(bg="#ffebe9")
            card["badge"].configure(text="경보 감지", bg="#cf222e", fg="white")
            card["detail"].configure(text=detail_text or "이상 징후 발생", bg="#ffebe9", fg="#82071e")
        else:
            card["frame"].configure(bg="#ffffff")
            card["badge"].configure(text="정상", bg="#dafbe1", fg="#1a7f37")
            card["detail"].configure(text="이상 징후 없음", bg="#ffffff", fg="#57606a")

    def _update_ui(self):
        if not self.running:
            return
        for _ in range(25):
            try:
                task = self.ui_tasks.get_nowait()
            except Empty:
                break
            task()
        now = time.time()
        with self.frame_lock:
            raw = self.latest_frame
        with self.state_lock:
            persons = list(self.latest_persons)
            npu_ms = self.last_npu_ms
            fall_on = now < self.fall_hold_until
            fight_on = now < self.fight_hold_until
            fight_pending = self.fight_timer.elapsed(time.monotonic())
            scream_on = now < self.scream_hold_until
            fall_det = self.fall_detail
            fight_det = self.fight_detail
            scream_det = self.scream_detail
            aud_stat = self.audio_status
            help_on = time.monotonic() < self.help_hold_until
            help_detail = self.help_detail
            latest_speech_text = self.latest_speech_text
            rms = self.current_rms
            base_rms = self.baseline_rms
            hf_ratio = self.high_freq_ratio

        alerts = []
        if fall_on:
            alerts.append("쓰러짐(FALL)")
        if scream_on:
            alerts.append("비명(SCREAM)")
        if fight_on:
            alerts.append("다툼(FIGHT)")
        if help_on:
            alerts.append("음성 도움 요청(HELP)")

        if alerts:
            self.banner_var.set(f"⚠ 엘리베이터 비상 경보: {' + '.join(alerts)} 감지!")
            self.banner_label.configure(bg="#cf222e")
        else:
            self.banner_var.set(f"정상 모니터링 중 (탑승 인원: {len(persons)}명)")
            self.banner_label.configure(bg="#1f6feb")

        self._set_card_state(self.card_fall, fall_on, fall_det)
        pending_fall = max((p.get("fall_seconds", 0.0) for p in persons), default=0.0)
        if not fall_on and pending_fall > 0:
            self.card_fall["detail"].configure(text=f"자세 확인 중 · {pending_fall:.1f} / {FallTimer.dwell:.1f}초")
        self._set_card_state(self.card_scream, scream_on, scream_det)
        self._set_card_state(self.card_fight, fight_on, fight_det)
        if not fight_on and fight_pending > 0:
            self.card_fight["detail"].configure(text=f"다툼 확인 중 · {fight_pending:.1f} / {FightTimer.dwell:.1f}초")
        self._set_card_state(self.card_help, help_on, help_detail)
        if not help_on:
            detail = self.speech_status
            if latest_speech_text:
                detail += f"\n최근 전사 · {latest_speech_text}"
            self.card_help["detail"].configure(text=detail)
            if self.speech_ready.is_set():
                self.card_help["badge"].configure(text="5초 단위로 듣는 중")
            else:
                self.card_help["badge"].configure(text="대기", bg="#eaeef2", fg="#57606a")

        self.info_label.configure(
            text=(
                f"인원: {len(persons)}명 | DX-M1 Pose: {npu_ms:.1f} ms\n"
                f"오디오: {aud_stat}\n"
                f"음압 RMS: {rms:.0f} (기준 {base_rms:.0f}) | 고주파비: {hf_ratio*100:.0f}%"
            )
        )

        if raw is not None:
            img = Image.frombytes("RGB", (WIDTH, HEIGHT), raw)
            if self.ai_enabled:
                img = self._draw_overlays(img, persons, fight_on)
            if alerts:
                d = ImageDraw.Draw(img)
                d.rectangle([2, 2, WIDTH - 3, HEIGHT - 3], outline=(255, 59, 48), width=6)
            disp = img.resize((max(160, self.view_w), max(120, self.view_h)), Image.Resampling.BILINEAR)
            self.photo = ImageTk.PhotoImage(image=disp)
            if self.canvas_img_id is None:
                self.canvas_img_id = self.video_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
            else:
                self.video_canvas.itemconfigure(self.canvas_img_id, image=self.photo)

        self.root.after(25, self._update_ui)

    def quit_app(self):
        if not self.running:
            return
        self.running = False
        if self._save_timer is not None:
            try:
                self.root.after_cancel(self._save_timer)
            except Exception:
                pass
        self._save_config()
        if getattr(self, "proc", None) is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
        self._finish_shutdown()

    def _finish_shutdown(self):
        if any(thread.is_alive() for thread in self.pipeline_threads):
            self.root.after(25, self._finish_shutdown)
            return
        if self.proc.poll() is None:
            self.root.after(25, self._finish_shutdown)
            return
        self.root.destroy()


def main():
    os.environ.setdefault("DISPLAY", ":0")
    os.environ.setdefault("XAUTHORITY", os.path.expanduser("~/.Xauthority"))
    root = tk.Tk()
    ElevatorSafetyMonitor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
