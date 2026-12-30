#!/usr/bin/env python3
"""Expose the tested CPU encoder + DX-M1 CTC stack on the local STT port."""
import argparse
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

HOST = "127.0.0.1"
PORT = 18081
MODEL_ID = "sensevoice-small"
COMPUTE = "CPU 인코더 + DX-M1 CTC"
MAX_BODY = 512 * 1024
RATE = 16000
MAX_FRAMES = RATE * 10


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/v1/models":
            self.reply(404, {"error": "Unknown endpoint"})
            return
        self.reply(200, {"data": [{
            "id": MODEL_ID, "model_path": str(self.server.model_path), "execution": COMPUTE,
        }]})

    def do_POST(self):
        if self.path != "/v1/audio/transcriptions":
            self.reply(404, {"error": "Unknown endpoint"})
            return
        try:
            audio = self.read_audio()
        except (ValueError, KeyError, EOFError, OSError, wave.Error) as exc:
            self.reply(400, {"error": str(exc)})
            return
        try:
            result = self.run_hybrid(audio)
            self.reply(200, {"text": result["text"], "execution": COMPUTE, "timing": result})
        except (KeyError, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            self.log_error("Hybrid recognition failed: %s", exc)
            self.reply(500, {"error": "DX-M1 혼합 전사 실패. dxm1_hybrid_server.log를 확인하세요."})

    def run_hybrid(self, pcm):
        root = self.server.probe_dir
        # Keep the encoder out of RAM between requests so the RKNN model can load.
        with tempfile.TemporaryDirectory(prefix="sensevoice-hybrid-") as directory:
            sample = Path(directory) / "input.wav"
            with wave.open(str(sample), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            result = subprocess.run(
                [sys.executable, str(root / "sensevoice_hybrid.py"), str(sample)],
                env={**os.environ, "PYTHONPATH": str(root / "ort_deps")},
                capture_output=True, text=True, timeout=40,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or f"sensevoice_hybrid.py exited {result.returncode}")
            for line in reversed(result.stdout.splitlines()):
                if line.startswith("{"):
                    return json.loads(line)
            raise RuntimeError("Missing hybrid transcription response")

    def read_audio(self):
        size = int(self.headers.get("Content-Length", "0"))
        kind = self.headers.get("Content-Type", "")
        if not 0 < size <= MAX_BODY or not kind.startswith("multipart/form-data;"):
            raise ValueError("Expected a multipart WAV request")
        self.connection.settimeout(10)
        body = self.rfile.read(size)
        if len(body) != size:
            raise ValueError("Incomplete request")
        message = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + kind.encode("ascii") + b"\r\n\r\n" + body,
        )
        parts = {
            item.get_param("name", header="Content-Disposition"): item.get_payload(decode=True)
            for item in message.iter_parts()
        }
        if parts.get("model") != MODEL_ID.encode() or parts.get("language", b"ko") != b"ko":
            raise ValueError("Expected SenseVoice Small and language ko")
        with wave.open(io.BytesIO(parts["file"]), "rb") as wav:
            frames = wav.getnframes()
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                raise ValueError("Expected 16 kHz mono PCM16 WAV")
            if not 0 < frames <= MAX_FRAMES:
                raise ValueError("Expected WAV duration between 0 and 10 seconds")
            pcm = wav.readframes(frames)
            if len(pcm) != 2 * frames:
                raise ValueError("Incomplete WAV audio")
        return pcm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe_dir", type=Path, help="Directory containing validated hybrid models and code")
    args = parser.parse_args()
    root = args.probe_dir.resolve()
    if not (root / "sensevoice_hybrid.py").is_file():
        parser.error("sensevoice_hybrid.py 파일이 있는 경로를 지정하세요.")
    model = root / "ctc_tiles/sensevoice_ko_384_ctc_tiles.dxnn"
    required = [model, root / "sensevoice_encoder_cpu_int8.onnx", root / "sensevoice_front.onnx"]
    if missing := next((path for path in required if not path.is_file()), None):
        parser.error(f"모델 파일이 없습니다: {missing}")

    with HTTPServer((HOST, PORT), Handler) as server:
        server.probe_dir = root
        server.model_path = model
        print(f"http://{HOST}:{PORT} · {COMPUTE}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
