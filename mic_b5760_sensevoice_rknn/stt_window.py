#!/usr/bin/env python3
"""Desktop controls for the MIC-B5760 SenseVoice Small RKNN demo."""
import io
import logging
import os
import re
import subprocess
import tempfile
import time
import tkinter as tk
import wave
from concurrent.futures import ThreadPoolExecutor
from logging.handlers import RotatingFileHandler
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import dxm1_stt
from stt_demo import MAX_SECONDS, MODEL_DIR, SAMPLE_RATE, capture_pcm, make_recognizer, read_wav, transcribe

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "model.rknn"
SAMPLE_PATH = MODEL_DIR / "test_wavs" / "ko.wav"
LOG_PATH = APP_DIR / "logs" / "stt_window.log"
ALSA_DEVICE = re.compile(r"^card \d+: (\S+) \[(.*?)\], device (\d+): (.+)$", re.MULTILINE)
DEFAULT_OUTPUT = "시스템 기본 출력 (default)"
BACKENDS = {"rknn": "RK3576 내부 NPU", "dxm1": "DEEPX DX-M1"}


def audio_devices(command):
    result = subprocess.run(
        [command, "-l"], capture_output=True, text=True, errors="replace",
        env={**os.environ, "LC_ALL": "C"}, timeout=5,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"{command} 장치 조회 실패")
    devices = {}
    for card_id, card_name, number, _ in ALSA_DEVICE.findall(result.stdout):
        pcm = f"plughw:CARD={card_id},DEV={number}"
        devices[f"{card_name} ({card_id}, DEV={number})"] = pcm
    return devices


def record_wav(device, seconds, path):
    pcm = capture_pcm(device, seconds)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return path


def play_wav(device, path):
    result = subprocess.run(
        ["aplay", "-q", "-D", device, str(path)],
        capture_output=True, text=True, errors="replace", timeout=MAX_SECONDS + 10,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"재생 실패 (종료 코드 {result.returncode})")


class STTWindow:
    def __init__(self, root):
        self.root = root
        root.title("MIC-B5760 · SenseVoice Small STT")
        root.geometry("1100x715")
        root.minsize(740, 545)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.temp = tempfile.TemporaryDirectory(prefix="mic-b5760-stt-")
        self.recognizer = None
        self.dx_ready = False
        self.dx_execution = ""
        self.model_path = MODEL_PATH
        self.backend = tk.StringVar(value="rknn")
        self.model_display = tk.StringVar(value=str(MODEL_PATH))
        self.audio_path = None
        self.closing = False
        self.job = None
        self.inputs = {}
        self.outputs = {}

        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger("mic_b5760.stt_window")
        self.logger.setLevel(logging.INFO)
        self.handler = RotatingFileHandler(LOG_PATH, maxBytes=1024 * 1024, backupCount=2, encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(self.handler)

        self.input_label = tk.StringVar()
        self.output_label = tk.StringVar()
        self.seconds = tk.StringVar(value="5")
        self.source = tk.StringVar(value="선택된 오디오 없음")
        self.status = tk.StringVar(value="장치를 검색합니다.")
        self.build()
        self.log("STT 창 시작 · RK3576 / RKNN / 한국어")
        self.refresh_devices()

    def build(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        page = ttk.Frame(self.root, padding=(18, 14))
        page.grid(sticky="nsew")
        page.columnconfigure(0, weight=1)
        page.rowconfigure(4, weight=3)
        page.rowconfigure(5, weight=2)

        ttk.Label(page, text="SenseVoice Small STT", font=("Noto Sans CJK KR", 20, "bold")).grid(sticky="w")
        ttk.Label(page, text="MIC-B5760   /   한국어 오프라인 전사").grid(row=1, sticky="w", pady=(0, 10))

        settings = ttk.LabelFrame(page, text="오디오 및 모델", padding=8)
        settings.grid(row=2, sticky="ew")
        settings.columnconfigure(1, weight=1)
        ttk.Label(settings, text="녹음 장치").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.capture_box = ttk.Combobox(settings, textvariable=self.input_label, state="readonly")
        self.capture_box.grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(settings, text="재생 장치").grid(row=1, column=0, sticky="w")
        self.play_box = ttk.Combobox(settings, textvariable=self.output_label, state="readonly")
        self.play_box.grid(row=1, column=1, sticky="ew", pady=2)
        self.refresh_button = ttk.Button(settings, text="장치 새로고침", command=self.refresh_devices)
        self.refresh_button.grid(row=0, column=2, rowspan=2, padx=(8, 0))
        ttk.Label(settings, text="추론 장치").grid(row=2, column=0, sticky="w")
        choices = ttk.Frame(settings)
        choices.grid(row=2, column=1, sticky="w", pady=2)
        self.backend_buttons = []
        for key, label in BACKENDS.items():
            button = ttk.Radiobutton(
                choices, text=label, variable=self.backend, value=key, command=self.select_backend,
            )
            button.pack(side="left", padx=(0, 12))
            self.backend_buttons.append(button)
        self.dx_check_button = ttk.Button(settings, text="DX-M1 상태 확인", command=self.check_dx)
        self.dx_check_button.grid(row=2, column=2, sticky="ew", padx=(8, 0))
        ttk.Label(settings, text="AI 모델").grid(row=3, column=0, sticky="w")
        ttk.Entry(settings, textvariable=self.model_display, state="readonly").grid(row=3, column=1, sticky="ew", pady=2)
        self.model_button = ttk.Button(settings, text="모델 폴더", command=self.open_model_folder)
        self.model_button.grid(row=3, column=2, sticky="ew", padx=(8, 0))
        self.path_row(settings, 4, "로그 파일", LOG_PATH, "로그 열기", lambda: self.open_path(LOG_PATH))

        controls = ttk.Frame(page)
        controls.grid(row=3, sticky="ew", pady=10)
        ttk.Label(controls, text="녹음 시간 (초)").pack(side="left")
        self.duration_box = ttk.Spinbox(controls, from_=1, to=MAX_SECONDS, textvariable=self.seconds, width=4, state="readonly")
        self.duration_box.pack(side="left", padx=(6, 8))
        self.record_button = self.button(controls, "녹음 및 전사", self.record)
        self.file_button = self.button(controls, "WAV 열기", self.choose_audio)
        self.sample_button = self.button(controls, "한국어 샘플 전사", lambda: self.decode(SAMPLE_PATH))
        self.play_button = self.button(controls, "재생", self.play)
        self.retry_button = self.button(controls, "다시 전사", lambda: self.decode(self.audio_path))

        results = ttk.LabelFrame(page, text="전사 결과", padding=8)
        results.grid(row=4, sticky="nsew", pady=(0, 8))
        results.columnconfigure(0, weight=1)
        results.rowconfigure(1, weight=1)
        ttk.Entry(results, textvariable=self.source, state="readonly").grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.result_view = ScrolledText(results, height=4, wrap="word", font=("Noto Sans CJK KR", 15), state="disabled")
        self.result_view.grid(row=1, column=0, sticky="nsew")
        self.copy_button = ttk.Button(results, text="전사문 복사", command=self.copy_text)
        self.copy_button.grid(row=0, column=1, rowspan=2, sticky="ne", padx=(8, 0))

        logs = ttk.LabelFrame(page, text="실행 로그", padding=8)
        logs.grid(row=5, sticky="nsew")
        self.log_view = ScrolledText(logs, height=4, wrap="word", state="disabled")
        self.log_view.pack(fill="both", expand=True)
        ttk.Label(page, textvariable=self.status).grid(row=6, sticky="ew", pady=(8, 0))
        self.update_controls()

    @staticmethod
    def button(parent, label, command):
        button = ttk.Button(parent, text=label, command=command)
        button.pack(side="left", padx=(0, 6))
        return button

    @staticmethod
    def path_row(parent, row, label, path, button_label, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8))
        field = ttk.Entry(parent)
        field.insert(0, str(path))
        field.configure(state="readonly")
        field.grid(row=row, column=1, sticky="ew", pady=2)
        ttk.Button(parent, text=button_label, command=command).grid(row=row, column=2, sticky="ew", padx=(8, 0))

    def update_controls(self):
        idle = self.job is None and not self.closing
        using_dx = self.backend.get() == "dxm1"
        can_transcribe = idle and (not using_dx or self.dx_ready)
        for widget, enabled in (
            (self.refresh_button, idle),
            (self.dx_check_button, idle and using_dx),
            (self.model_button, self.model_path is not None),
            (self.record_button, can_transcribe and bool(self.inputs)),
            (self.file_button, can_transcribe),
            (self.sample_button, can_transcribe and SAMPLE_PATH.is_file()),
            (self.retry_button, can_transcribe and self.audio_path is not None),
            (self.play_button, idle and self.audio_path is not None),
            (self.copy_button, bool(self.result_view.get("1.0", "end-1c").strip())),
        ):
            widget.configure(state="normal" if enabled else "disabled")
        for button in self.backend_buttons:
            button.configure(state="normal" if idle else "disabled")
        for widget, enabled in (
            (self.capture_box, idle and bool(self.inputs)),
            (self.play_box, idle and bool(self.outputs)),
            (self.duration_box, idle),
        ):
            widget.configure(state="readonly" if enabled else "disabled")

    def log(self, text, error=False):
        self.logger.log(logging.ERROR if error else logging.INFO, text)
        self.log_view.configure(state="normal")
        self.log_view.insert("end", text + "\n")
        if int(self.log_view.index("end-1c").split(".")[0]) > 300:
            self.log_view.delete("1.0", "51.0")
        self.log_view.see("end")
        self.log_view.configure(state="disabled")
        self.status.set(text.splitlines()[0])

    def start(self, message, operation, done):
        self.log(message)
        self.job = self.executor.submit(operation)
        self.update_controls()
        self.root.after(60, self.poll, done)

    def poll(self, done):
        if not self.job.done():
            self.root.after(60, self.poll, done)
            return
        job, self.job = self.job, None
        if self.closing:
            self.close()
            return
        try:
            done(job.result())
        except Exception as exc:
            self.log(f"오류 · {exc}", error=True)
        self.update_controls()

    def refresh_devices(self):
        def scan():
            inputs = {}
            outputs = {DEFAULT_OUTPUT: "default"}
            errors = []
            for command, devices in (("arecord", inputs), ("aplay", outputs)):
                try:
                    devices.update(audio_devices(command))
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    errors.append(f"{command} · {exc}")
            return inputs, outputs, errors

        self.start("ALSA 녹음 및 재생 장치를 검색합니다.", scan, self.show_devices)

    def show_devices(self, result):
        self.inputs, self.outputs, errors = result
        preferred = next((label for label in self.inputs if "XVF3800" in label), next(iter(self.inputs), ""))
        if self.input_label.get() not in self.inputs:
            self.input_label.set(preferred)
        if self.output_label.get() not in self.outputs:
            preferred_output = next(
                (label for label, pcm in self.outputs.items() if pcm == "plughw:CARD=rockchiphdmi,DEV=0"),
                DEFAULT_OUTPUT,
            )
            self.output_label.set(preferred_output)
        self.capture_box.configure(values=tuple(self.inputs))
        self.play_box.configure(values=tuple(self.outputs))
        self.log(f"녹음 장치 {len(self.inputs)}개 · 하드웨어 재생 장치 {len(self.outputs) - 1}개")
        for error in errors:
            self.log(error, error=True)

    def select_backend(self):
        self.set_result("")
        if self.backend.get() == "dxm1":
            self.recognizer = None
            self.check_dx()
        else:
            self.model_path = MODEL_PATH
            self.model_display.set(str(MODEL_PATH))
            self.log(f"추론 장치 · {BACKENDS['rknn']}")
            self.update_controls()

    def check_dx(self):
        self.dx_ready = False
        self.model_path = None
        self.model_display.set(f"{dxm1_stt.MODEL_ID} · {dxm1_stt.ADDRESS}")
        self.start("DX-M1 장치와 SenseVoice Small STT API 확인 중", dxm1_stt.check_ready, self.show_dx_ready)

    def show_dx_ready(self, result):
        path, self.dx_execution = result
        self.dx_ready = True
        if path:
            self.model_display.set(path)
            if Path(path).is_absolute():
                self.model_path = Path(path)
        label = self.dx_execution or "SenseVoice Small STT API"
        self.log(f"DX-M1 장치 감지 · {label} 연결됨")

    def open_model_folder(self):
        if self.model_path is not None:
            self.open_path(self.model_path.parent)

    def record(self):
        device = self.inputs[self.input_label.get()]
        seconds = int(self.seconds.get())
        path = Path(self.temp.name) / "recording.wav"
        self.start(
            f"{seconds}초 녹음 중입니다. 지금 말씀하세요. [{device}]",
            lambda: record_wav(device, seconds, path),
            self.use_recording,
        )

    def use_recording(self, path):
        self.set_audio(path)
        self.decode(path)

    def choose_audio(self):
        selected = filedialog.askopenfilename(parent=self.root, filetypes=[("WAV 오디오", "*.wav")])
        if selected:
            self.decode(Path(selected))

    def decode(self, path):
        self.set_result("")
        backend = self.backend.get()
        self.start(f"{BACKENDS[backend]} 전사 중 · {path.name}", lambda: self.recognize(path, backend), self.show_transcript)

    def recognize(self, path, backend):
        pcm = read_wav(path)
        duration = len(pcm) / (2 * SAMPLE_RATE)
        if backend == "dxm1":
            # Send the PCM that passed read_wav rather than reopening the source file.
            wav = io.BytesIO()
            with wave.open(wav, "wb") as stream:
                stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                stream.writeframes(pcm)
            started = time.perf_counter()
            text = dxm1_stt.transcribe_wav(wav.getvalue())
            return path, text, duration, time.perf_counter() - started, backend

        import numpy as np

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if self.recognizer is None:
            self.recognizer = make_recognizer(debug=False)
        text, elapsed = transcribe(self.recognizer, samples)
        return path, text, duration, elapsed, backend

    def set_audio(self, path):
        self.audio_path = path
        self.source.set(f"세션 녹음 · {path}" if path.parent == Path(self.temp.name) else str(path))

    def show_transcript(self, result):
        path, text, duration, elapsed, backend = result
        self.set_audio(path)
        self.set_result(text)
        summary = "전사 완료" if text else "인식된 문장이 없습니다"
        label = (self.dx_execution if backend == "dxm1" else "") or BACKENDS[backend]
        self.log(f"{label} · {summary} · 오디오 {duration:.2f}초 · 전사 {elapsed:.3f}초 · RTF {elapsed / duration:.3f}")

    def set_result(self, text):
        self.result_view.configure(state="normal")
        self.result_view.delete("1.0", "end")
        self.result_view.insert("1.0", text)
        self.result_view.configure(state="disabled")

    def copy_text(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.result_view.get("1.0", "end-1c"))
        self.status.set("전사문을 복사했습니다.")

    def play(self):
        device = self.outputs[self.output_label.get()]
        path = self.audio_path
        self.start(f"재생 중 · {path.name} [{device}]", lambda: play_wav(device, path), lambda _: self.log("재생 완료"))

    def open_path(self, path):
        if not path.exists():
            self.log(f"경로를 찾을 수 없습니다 · {path}", error=True)
            return
        try:
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            self.log(f"경로 열기 실패 · {exc}", error=True)

    def close(self):
        if self.job is not None:
            self.closing = True
            self.root.withdraw()
            return
        self.executor.shutdown(wait=True)
        self.temp.cleanup()
        self.log("STT 창 종료")
        self.logger.removeHandler(self.handler)
        self.handler.close()
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        STTWindow(root)
    except OSError as exc:
        messagebox.showerror("STT 창 초기화 실패", str(exc), parent=root)
        root.destroy()
        return 1
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
