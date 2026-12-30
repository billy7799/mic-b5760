#!/usr/bin/env python3
"""Run Korean SenseVoice Small STT without a GUI or an LLM."""

import argparse
import http.client
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent
RATE = 16000
DEFAULT_DEVICE = "plughw:CARD=Processor,DEV=0"
MODELS = ROOT / "models/sensevoice-small"


def seconds(value):
    count = int(value)
    if not 1 <= count <= 30:
        raise argparse.ArgumentTypeError("녹음 시간은 1~30초로 지정하세요.")
    return count


def arguments():
    parser = argparse.ArgumentParser(description="MIC-B5760 SenseVoice Small STT")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--wav", type=Path, help="16 kHz 모노 PCM16 WAV 파일")
    sources.add_argument("--mic", type=seconds, metavar="SECONDS", help="XVF3800에서 지정한 초만큼 녹음")
    parser.add_argument("--backend", choices=("cpu", "dxm1"), default="cpu")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="ALSA 캡처 장치")
    parser.add_argument("--save-wav", type=Path, help="마이크 녹음을 새 WAV에 저장")
    parser.add_argument("--dx-port", type=int, default=18081, help="로컬 DX-M1 STT 서버 포트")
    parser.add_argument("--dx-model", default="sensevoice-small", help="서버에 등록된 모델 ID")
    options = parser.parse_args()
    if options.save_wav and not options.mic:
        parser.error("--save-wav는 --mic과 함께 사용합니다.")
    if not 1 <= options.dx_port <= 65535:
        parser.error("--dx-port는 1~65535 범위여야 합니다.")
    return options


def capture(options, workdir):
    if options.wav:
        return options.wav
    temporary = Path(workdir) / "mic.wav"
    print(f"녹음 시작 ({options.mic}초) | ALSA={options.device}", flush=True)
    subprocess.run(
        ["arecord", "-q", "-D", options.device, "-c", "1", "-r", str(RATE),
         "-f", "S16_LE", "-t", "wav", "-d", str(options.mic), str(temporary)],
        check=True, timeout=options.mic + 10,
    )
    if options.save_wav:
        with temporary.open("rb") as source, options.save_wav.open("xb") as dest:
            shutil.copyfileobj(source, dest)
        print(f"녹음 저장 | {options.save_wav.resolve()}", flush=True)
    return temporary


def load_pcm(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getcomptype()) != (RATE, 1, 2, "NONE"):
            raise ValueError("16 kHz 모노 PCM16 WAV가 필요합니다.")
        if not 0 < stream.getnframes() <= 30 * RATE:
            raise ValueError("입력 WAV 길이는 0초 초과, 30초 이하여야 합니다.")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        if pcm.size != stream.getnframes():
            raise ValueError("WAV 파일의 PCM 데이터가 헤더보다 짧습니다.")
        return pcm


class Cpu:
    label = "RK3576 CPU / sherpa-onnx"

    def __init__(self):
        from sherpa_onnx import OfflineRecognizer
        self.model = OfflineRecognizer.from_sense_voice(
            model=str(MODELS / "model.int8.onnx"), tokens=str(MODELS / "tokens.txt"),
            language="ko", use_itn=True, num_threads=2, provider="cpu",
        )

    def transcribe(self, pcm):
        stream = self.model.create_stream()
        stream.accept_waveform(RATE, pcm.astype(np.float32) / 32768)
        self.model.decode_stream(stream)
        return stream.result.text


class DxEndpoint:
    label = "DX-M1 STT API (loopback)"

    def __init__(self, options):
        self.port = options.dx_port
        self.model = options.dx_model
        try:
            models = self.request("GET", "/v1/models")["data"]
        except (OSError, http.client.HTTPException, ValueError, KeyError) as error:
            raise RuntimeError(f"DX-M1 STT 서버 확인 실패 (127.0.0.1:{self.port}): {error}") from error
        if not any(model.get("id") == self.model for model in models):
            raise RuntimeError(f"DX-M1 STT 서버에 등록되지 않은 모델: {self.model}")

    def request(self, method, path, payload=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=45)
        try:
            conn.request(method, path, payload, headers or {})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"DX-M1 STT 서버 {path}: HTTP {response.status}")
                return json.loads(response.read(65536))
        finally:
            conn.close()

    def transcribe(self, pcm):
        wav = io.BytesIO()
        with wave.open(wav, "wb") as output:
            output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            output.writeframes(pcm.tobytes())
        boundary = uuid4().hex
        fields = {"model": self.model, "language": "ko", "response_format": "json"}
        prefix = "".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'
            for name, val in fields.items()
        )
        prefix += f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input.wav"\r\n'
        prefix += "Content-Type: audio/wav\r\n\r\n"
        body = prefix.encode() + wav.getvalue() + f"\r\n--{boundary}--\r\n".encode()
        return self.request("POST", "/v1/audio/transcriptions", body, {
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        })["text"]


def main():
    options = arguments()
    try:
        if options.save_wav and options.save_wav.exists():
            raise FileExistsError(f"이미 있는 파일입니다: {options.save_wav}")
        engine = Cpu() if options.backend == "cpu" else DxEndpoint(options)
        print(f"백엔드 | {engine.label}", flush=True)
        with TemporaryDirectory(prefix="dxm1-stt-") as temporary:
            path = capture(options, temporary)
            pcm = load_pcm(path)
            start = perf_counter()
            result = engine.transcribe(pcm)
            elapsed = perf_counter() - start
        transcript = " ".join(re.sub(r"<\|[^<>]*\|>", "", result).split())
        rms = float(np.std(pcm.astype(np.float32)))
        print(f"오디오 | {pcm.size / RATE:.2f}초, 16 kHz, 모노, RMS {rms:.0f}")
        print(f"인식 시간 | {elapsed:.3f}초")
        print(f"인식 결과 | {transcript or '(인식된 발화 없음)'}")
        return 0
    except (OSError, ImportError, RuntimeError, ValueError, EOFError, KeyError,
            http.client.HTTPException, subprocess.SubprocessError, wave.Error) as error:
        print(f"STT 오류 | {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
