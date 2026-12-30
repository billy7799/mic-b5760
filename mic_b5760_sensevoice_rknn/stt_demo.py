#!/usr/bin/env python3
"""Offline Korean STT on MIC-B5760 using the RK3576 NPU."""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

SAMPLE_RATE = 16000
MAX_SECONDS = 10
MODEL_NAME = "sherpa-onnx-rk3576-10-seconds-sense-voice-zh-en-ja-ko-yue-2024-07-17"
MODEL_DIR = Path(__file__).resolve().parent / "models" / MODEL_NAME


def arecord(*args, timeout=10):
    if shutil.which("arecord") is None:
        raise RuntimeError("arecord가 없습니다. alsa-utils를 설치하세요.")
    result = subprocess.run(
        ["arecord", *args], capture_output=True, timeout=timeout,
        env={**os.environ, "LC_ALL": "C"},
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"arecord 실패 ({result.returncode}) — {detail}")
    return result.stdout


def xvf3800_devices():
    devices = arecord("-l").decode("utf-8", errors="replace")
    matches = re.findall(
        r"^card \d+: (\S+) \[[^\n]*XVF3800[^\n]*\], device (\d+):",
        devices, flags=re.MULTILINE | re.IGNORECASE,
    )
    return {f"plughw:CARD={card_id},DEV={device}" for card_id, device in matches}


def find_xvf3800():
    devices = xvf3800_devices()
    if len(devices) != 1:
        raise RuntimeError("XVF3800 캡처 장치를 하나로 특정할 수 없습니다. --list-devices 또는 --device를 사용하세요.")
    return next(iter(devices))


def capture_pcm(device, seconds):
    # The XVF3800's left channel carries the signal on this board.
    # ALSA's stereo-to-mono conversion would average it with the silent right channel.
    channels = 2 if device in xvf3800_devices() else 1
    route = " · XVF3800 왼쪽 채널" if channels == 2 else ""
    print(f"{device}에서 {seconds}초 녹음합니다{route}. 지금 말씀하세요.", file=sys.stderr, flush=True)
    pcm = arecord(
        "-q", "-D", device, "-t", "raw", "-f", "S16_LE",
        "-r", str(SAMPLE_RATE), "-c", str(channels), "-d", str(seconds),
        timeout=seconds + 10,
    )
    if len(pcm) != seconds * SAMPLE_RATE * channels * 2:
        raise RuntimeError(f"녹음 길이가 예상과 다릅니다 ({len(pcm)}바이트).")
    if channels == 2:
        import numpy as np

        return np.frombuffer(pcm, dtype="<i2").reshape(-1, 2)[:, 0].tobytes()
    return pcm


def signal_levels(samples):
    import numpy as np

    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples ** 2)))
    return f"피크 {peak:.4f} · RMS {rms:.4f} (0~1)"


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("WAV는 16 kHz, mono, signed 16-bit PCM 형식이어야 합니다.")
        frame_count = wav.getnframes()
        if not 0 < frame_count <= MAX_SECONDS * SAMPLE_RATE:
            raise ValueError(f"WAV 길이는 0초 초과, {MAX_SECONDS}초 이하여야 합니다.")
        pcm = wav.readframes(frame_count)
        if len(pcm) != frame_count * 2:
            raise ValueError("WAV 헤더에 표시된 길이만큼 오디오를 읽을 수 없습니다.")
    return pcm


def make_recognizer(debug):
    model = MODEL_DIR / "model.rknn"
    tokens = MODEL_DIR / "tokens.txt"
    if not model.is_file() or not tokens.is_file():
        raise RuntimeError("RK3576 모델 파일이 없습니다. bash setup.sh를 먼저 실행하세요.")
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model), tokens=str(tokens), sample_rate=SAMPLE_RATE,
        language="ko", use_itn=False, num_threads=1, provider="rknn", debug=debug,
    )


def transcribe(recognizer, samples):
    started = time.perf_counter()
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip(), time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--wav", type=Path, help="16 kHz mono PCM16 WAV 파일")
    modes.add_argument("--list-devices", action="store_true", help="ALSA 캡처 장치 목록")
    modes.add_argument("--probe-mic", action="store_true", help="녹음 길이와 신호 피크만 확인")
    parser.add_argument("--device", help="ALSA 캡처 장치 재지정")
    parser.add_argument("--seconds", type=int, choices=range(1, MAX_SECONDS + 1), default=5)
    parser.add_argument("--save-wav", type=Path, help="녹음한 PCM을 새 WAV로 저장")
    parser.add_argument("--debug", action="store_true", help="RKNN 모델 초기화 로그")
    args = parser.parse_args()

    if args.save_wav and (args.wav or args.list_devices):
        parser.error("--save-wav는 마이크 녹음에만 적용됩니다.")
    if args.save_wav and args.save_wav.exists():
        parser.error(f"이미 존재하는 파일입니다: {args.save_wav}")

    if args.list_devices:
        print(arecord("-l").decode("utf-8", errors="replace"), end="")
        return 0

    import numpy as np

    if args.wav:
        pcm = read_wav(args.wav)
        recognizer = make_recognizer(args.debug)
    else:
        device = args.device or find_xvf3800()
        if not args.probe_mic:
            recognizer = make_recognizer(args.debug)
        pcm = capture_pcm(device, args.seconds)
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    duration = samples.size / SAMPLE_RATE
    if args.save_wav:
        with args.save_wav.open("xb") as destination, wave.open(destination, "wb") as wav:
            wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        print(f"녹음 파일 · {args.save_wav}", file=sys.stderr)
    if args.probe_mic:
        print(f"{duration:.2f}초 | {SAMPLE_RATE} Hz mono | {signal_levels(samples)}")
        return 0
    if not args.wav:
        print(f"녹음 신호 · {signal_levels(samples)}", file=sys.stderr)

    text, elapsed = transcribe(recognizer, samples)
    print(f"RK3576 RKNN | 오디오 {duration:.2f}초 | 전사 {elapsed:.3f}초 | RTF {elapsed / duration:.3f}",
          file=sys.stderr)
    if text:
        print(text)
        return 0
    print("인식된 문장이 없습니다.", file=sys.stderr)
    return 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ImportError, ValueError, RuntimeError, wave.Error, EOFError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"오류 — {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
