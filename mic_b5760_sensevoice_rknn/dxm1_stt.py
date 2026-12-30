"""Client for the existing MIC-B5760 loopback DX-M1 STT interface."""
import http.client
import json
import re
import subprocess
from pathlib import Path
from uuid import uuid4

HOST = "127.0.0.1"
PORT = 18081
MODEL_ID = "sensevoice-small"
ADDRESS = f"http://{HOST}:{PORT}"


def request(method, route, body=None, headers=None, timeout=4):
    connection = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        connection.request(method, route, body, headers or {})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"DX-M1 STT 서버 {route} · HTTP {response.status}")
            result = json.loads(response.read(65536))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise RuntimeError(f"DX-M1 STT API {ADDRESS} · {exc}") from exc
    finally:
        connection.close()
    if not isinstance(result, dict):
        raise RuntimeError("DX-M1 STT 서버의 JSON 응답 형식이 올바르지 않습니다.")
    return result


def check_ready():
    try:
        status = subprocess.run(["dxcli", "-s"], capture_output=True, text=True, timeout=6)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"DX-M1 장치 상태 확인 실패 · {exc}") from exc
    if status.returncode or not re.search(r"Device \d+:\s*M1(?:M)?\b", status.stdout):
        raise RuntimeError("DX-M1 장치를 인식할 수 없습니다. 진단 명령: dxcli -s")

    try:
        result = request("GET", "/v1/models")
    except RuntimeError as exc:
        raise RuntimeError(f"DX-M1 장치 감지 · SenseVoice Small STT 서버 연결 실패 ({ADDRESS})\n{exc}") from exc
    models = result.get("data")
    if not isinstance(models, list):
        raise RuntimeError("DX-M1 STT 서버의 모델 목록 형식이 올바르지 않습니다.")
    for model in models:
        if isinstance(model, dict) and model.get("id") == MODEL_ID:
            path = model.get("model_path")
            execution = model.get("execution")
            return (
                path if isinstance(path, str) and Path(path).suffix == ".dxnn" else "",
                execution if isinstance(execution, str) else "",
            )
    raise RuntimeError(f"DX-M1 장치 감지 · STT 서버에 {MODEL_ID} 모델이 없습니다.")


def transcribe_wav(wav):
    boundary = uuid4().hex
    fields = {"model": MODEL_ID, "language": "ko", "response_format": "json"}
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in fields.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    )
    body = "".join(parts).encode("utf-8") + wav + f"\r\n--{boundary}--\r\n".encode("ascii")
    result = request(
        "POST", "/v1/audio/transcriptions", body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=45,
    )
    text = result.get("text")
    if not isinstance(text, str):
        raise RuntimeError("DX-M1 STT 응답에 전사문이 없습니다.")
    return " ".join(re.sub(r"<\|[^<>]*\|>", "", text).split())
