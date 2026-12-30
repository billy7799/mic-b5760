"""Transcribe fixed audio windows and retain spoken requests for help."""
from datetime import datetime
import base64
import http.client
import io
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile
import uuid
import wave

import numpy as np

SAMPLE_RATE = 16000
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models/sensevoice-small"

HELP_REQUEST = re.compile(
    r"도와(?:주세요|주십시오|줘요|줘|주실수있나요)|"
    r"살려(?:주세요|주십시오|줘요|줘)|사람살려|"
    r"구해(?:주세요|주십시오|줘요|줘)|"
    r"(?:구조|도움)(?:를|을)?(?:요청합니다|부탁합니다)|"
    r"도움이필요(?:합니다|해요|해)|"
    r"(?:일일구|119)(?:를)?(?:불러주세요|불러줘|신고해주세요)"
)


def normalize_transcript(text):
    text = re.sub(r"<\|[^<>]*\|>", "", text)
    return " ".join(text.split())


def help_request(text):
    """Match explicit Korean help requests in individual clauses."""
    for clause in re.split(r"[.!?。！？,;]", normalize_transcript(text)):
        if any(word in clause for word in ("연습", "테스트", "따라 해", "따라해", "예를 들어", "라고 했", "라고 말")):
            continue
        compact = re.sub(r"[^가-힣0-9]", "", clause)
        match = HELP_REQUEST.search(compact)
        if match and not compact[match.end():].startswith(("라고", "는말", "하지마", "할필요없", "하지않")):
            return match.group()
    return ""


class SpeechWindows:
    """Accumulate consecutive five-second windows without dropping leftover samples."""

    def __init__(self):
        self.samples = np.empty(5 * SAMPLE_RATE, dtype="<i2")
        self.reset()

    def reset(self):
        self.filled = 0
        self.started_at = None

    def add(self, chunk, captured_at):
        offset = 0
        while offset < len(chunk):
            if not self.filled:
                self.started_at = captured_at - (len(chunk) - offset) / SAMPLE_RATE
            count = min(len(self.samples) - self.filled, len(chunk) - offset)
            self.samples[self.filled:self.filled + count] = chunk[offset:offset + count]
            self.filled += count
            offset += count
            if self.filled == len(self.samples):
                yield self.started_at, self.samples.copy()
                self.reset()


def save_help_recording(directory, captured_at, pcm, text):
    """Publish a WAV and a UTF-8 transcript with the same capture-time basename."""
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = datetime.fromtimestamp(captured_at).strftime("%Y%m%d_%H%M%S_%f")
    wav_path = directory / f"{stamp}.wav"
    text_path = directory / f"{stamp}.txt"
    with tempfile.TemporaryDirectory(prefix=".help-", dir=directory) as part:
        wav_part = Path(part) / "audio.wav"
        text_part = Path(part) / "transcript.txt"
        with wave.open(str(wav_part), "wb") as wav:
            wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            wav.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
        text_part.write_text(text + "\n", encoding="utf-8")
        wav_part.chmod(0o600)
        text_part.chmod(0o600)
        os.link(wav_part, wav_path)
        try:
            os.link(text_part, text_path)
        except OSError:
            wav_path.unlink()
            raise
    return wav_path, text_path


class _SherpaSenseVoice:
    def __init__(self):
        sys.path.append(str(APP_DIR / ".asr-runtime"))
        from sherpa_onnx import OfflineRecognizer

        self.recognizer = OfflineRecognizer.from_sense_voice(
            model=str(MODEL_DIR / "model.int8.onnx"),
            tokens=str(MODEL_DIR / "tokens.txt"),
            language="ko",
            use_itn=True,
            num_threads=2,
            provider="cpu",
        )

    def transcribe(self, pcm):
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, pcm.astype(np.float32) / 32768.0)
        self.recognizer.decode_stream(stream)
        return normalize_transcript(stream.result.text)


class ProcessSenseVoice:
    """Keep the speech model loaded in a separate process."""

    def __init__(self, command, env):
        self.process = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            if self._receive(18) != {"ready": True}:
                raise RuntimeError("SenseVoice startup failed")
        except Exception:
            self.close()
            raise

    def _receive(self, timeout):
        ready, _, _ = select.select([self.process.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError("SenseVoice response timed out")
        result = self.process.stdout.readline()
        if not result:
            raise RuntimeError("SenseVoice process exited")
        response = json.loads(result)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def transcribe(self, pcm):
        frame = np.asarray(pcm, dtype="<i2").tobytes()
        self.process.stdin.write(base64.b64encode(frame) + b"\n")
        self.process.stdin.flush()
        return self._receive(12)["text"]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


class CpuSenseVoice(ProcessSenseVoice):
    label = "SenseVoice Small · CPU"

    def __init__(self):
        env = {**os.environ, "LD_LIBRARY_PATH": str(APP_DIR / ".asr-runtime/sherpa_onnx/lib")}
        super().__init__([sys.executable, "-u", __file__], env)


class HybridSenseVoice(ProcessSenseVoice):
    label = "SenseVoice Small · CPU 인코더 + DX-M1 CTC"

    def __init__(self):
        nfs = APP_DIR.parent
        probe = nfs / "sensevoice_dxm1_probe_20261209"
        python = nfs / "dx-all-suite/dx-runtime/venv-dx-runtime/bin/python"
        env = {**os.environ, "PYTHONPATH": f"{probe}:{probe / 'ort_deps'}"}
        super().__init__([str(python), "-u", __file__, "hybrid", str(probe)], env)


class DxSenseVoiceEndpoint:
    """Client for a locally deployed SenseVoice OpenAI-compatible server."""

    label = "SenseVoice Small · DX-M1 API"

    def __init__(self):
        self.port = int(os.environ.get("ELEVATOR_DX_ASR_PORT", "18081"))
        self.model = os.environ.get("ELEVATOR_DX_ASR_MODEL", "sensevoice-small")

    def _request(self, method, path, data=None, headers=None):
        timeout = 30 if method == "POST" else 3
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            connection.request(method, path, body=data, headers=headers or {})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"DX-M1 음성 서버 HTTP {response.status}")
            return json.loads(response.read(65536))
        finally:
            connection.close()

    def check(self):
        models = self._request("GET", "/v1/models").get("data", [])
        match = next((entry for entry in models if entry.get("id") == self.model), None)
        if match is None:
            raise RuntimeError(f"DX-M1 음성 모델 미등록: {self.model}")
        execution = match.get("execution")
        if isinstance(execution, str) and execution:
            self.label = f"SenseVoice Small · {execution}"

    def transcribe(self, pcm):
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(np.asarray(pcm, dtype="<i2").tobytes())

        boundary = uuid.uuid4().hex
        def field(name, value):
            return (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\""
                    f"\r\n\r\n{value}\r\n").encode()
        file_header = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            'filename="speech.wav"\r\nContent-Type: audio/wav\r\n\r\n'
        ).encode()
        payload = (field("model", self.model) + field("language", "ko")
                   + field("response_format", "json") + file_header + audio.getvalue()
                   + f"\r\n--{boundary}--\r\n".encode())
        result = self._request("POST", "/v1/audio/transcriptions", payload,
                               {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        return normalize_transcript(result["text"])


def recognizer_for(mode):
    if mode == "hybrid":
        return HybridSenseVoice()
    if mode == "cpu":
        return CpuSenseVoice()
    if mode == "dxm1":
        recognizer = DxSenseVoiceEndpoint()
        recognizer.check()
        return recognizer
    raise ValueError(f"Unknown speech recognition mode: {mode}")


def _serve_worker(recognizer):
    print(json.dumps({"ready": True}), flush=True)
    try:
        for line in sys.stdin.buffer:
            try:
                pcm = np.frombuffer(base64.b64decode(line.rstrip(b"\r\n"), validate=True), dtype="<i2")
                result = {"text": recognizer.transcribe(pcm)}
            except Exception as error:
                result = {"error": str(error)}
            print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        if hasattr(recognizer, "close"):
            recognizer.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["hybrid"]:
        from sensevoice_hybrid import HybridRecognizer

        _serve_worker(HybridRecognizer(Path(sys.argv[2])))
    else:
        _serve_worker(_SherpaSenseVoice())
