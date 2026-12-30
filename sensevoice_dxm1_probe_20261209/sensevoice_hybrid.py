"""SenseVoice Small on MIC-B5760: INT8 CPU encoder and DX-M1 CTC projection."""
from argparse import ArgumentParser
from itertools import groupby
import json
from pathlib import Path
import re
from time import perf_counter
import wave

from dx_engine import InferenceEngine
import numpy as np
import onnxruntime as ort

from dx_fbank import RATE, SAMPLES, ReferenceFbank


class HybridRecognizer:
    def __init__(self, root):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.fbank = ReferenceFbank(root / "wespeaker_coefficients.npz")
        self.front = ort.InferenceSession(str(root / "sensevoice_front.onnx"), opts, providers=["CPUExecutionProvider"])
        self.encoder = ort.InferenceSession(
            str(root / "sensevoice_encoder_cpu_int8.onnx"), opts, providers=["CPUExecutionProvider"],
        )
        self.enc_input = self.encoder.get_inputs()[0].name
        self.vocab = {}
        for line in (root / "source/vocab.txt").read_text().splitlines():
            text, idx = line.rsplit(" ", 1)
            self.vocab[int(idx)] = text
        self.model_path = root / "ctc_tiles/sensevoice_ko_384_ctc_tiles.dxnn"
        self.ctc = InferenceEngine(str(self.model_path))
        self.outputs = [
            (int(meta["name"].rsplit("_", 1)[-1]), meta["shape"][1])
            for meta in self.ctc.get_output_tensors_info()
        ]
        self.timing = {}

    def transcribe(self, audio):
        if audio.ndim != 1 or not audio.size:
            raise ValueError("Expected mono PCM16 audio.")
        cpu_seconds = dx_seconds = npu_us = 0
        pieces = []
        for i in range(0, len(audio), SAMPLES):
            start = perf_counter()
            part = audio[i:i + SAMPLES].astype(np.float32) / 32768.0
            feat = self.fbank.features(np.pad(part, (0, SAMPLES - len(part))))
            encoded_in, = self.front.run(None, {"features": feat})
            encoded, = self.encoder.run(None, {self.enc_input: encoded_in})
            data = np.ascontiguousarray(encoded.transpose(0, 2, 1)[:, :, None, :])
            cpu_seconds += perf_counter() - start
            start = perf_counter()
            outputs = self.ctc.run([data])
            dx_seconds += perf_counter() - start
            npu_us += self.ctc.get_npu_inference_time()
            tiles = {offset: np.asarray(tile).reshape(width, 68) for (offset, width), tile in zip(self.outputs, outputs)}
            logits = np.concatenate([tiles[offset] for offset in sorted(tiles)], axis=0).T
            if logits.shape != (68, 25055) or not np.isfinite(logits).all():
                raise RuntimeError(f"Unexpected DX-M1 CTC output {logits.shape}")
            ids = logits.argmax(axis=-1)[4:]
            text = "".join(self.vocab[idx] for idx, _ in groupby(ids) if idx)
            text = re.sub(r"<\|[^<>]*\|>", "", text).replace("▁", " ").strip()
            if text:
                pieces.append(text)
        self.timing = {"cpu_ms": round(1000 * cpu_seconds, 2), "dx_call_ms": round(1000 * dx_seconds, 2), "npu_us": npu_us}
        return " ".join(pieces)

    def close(self):
        self.ctc.dispose()


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError(f"{path}: expected 16 kHz mono signed PCM16 WAV.")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        if pcm.size != wav.getnframes():
            raise ValueError(f"{path}: truncated PCM audio.")
        return pcm


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("wavs", type=Path, nargs="+")
    args = parser.parse_args()
    recognizer = HybridRecognizer(Path(__file__).resolve().parent)
    try:
        for path in args.wavs:
            started = perf_counter()
            audio = read_pcm(path)
            text = recognizer.transcribe(audio)
            print(json.dumps({
                "wav": path.name, "input_s": round(audio.size / RATE, 3),
                "text": text, "wall_s": round(perf_counter() - started, 3), **recognizer.timing,
            }, ensure_ascii=False), flush=True)
    finally:
        recognizer.close()


if __name__ == "__main__":
    main()
