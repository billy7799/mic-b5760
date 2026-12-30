from itertools import groupby
from pathlib import Path
from time import perf_counter
import json
import re

from dx_engine import InferenceEngine
import numpy as np

root = Path(__file__).resolve().parent
dxnn = root / "ctc_tiles/sensevoice_ko_384_ctc_tiles.dxnn"
tokens = {}
for line in (root / "source/vocab.txt").read_text().splitlines():
    tok, index = line.rsplit(" ", 1)
    tokens[int(index)] = tok

def decode(scores):
    ids = scores.argmax(axis=-1)[4:]
    raw = "".join(tokens[i] for i, _ in groupby(ids) if i)
    return re.sub(r"<\|[^<>]*\|>", "", raw).replace("▁", " ").strip()

engine = InferenceEngine(str(dxnn))
try:
    print("Input tensor:", engine.get_input_tensors_info())
    metas = engine.get_output_tensors_info()
    print("Output tensors:", metas)
    references = np.load(root / "ctc_logits_ref.npy", mmap_mode="r")
    inputs = np.load(root / "ctc_nchw_input.npy", mmap_mode="r")
    assert len(inputs) == len(references)
    agreements = []
    for index in range(len(inputs)):
        start = perf_counter()
        values = engine.run([np.ascontiguousarray(inputs[index:index+1])])
        wall_ms = (perf_counter() - start) * 1000
        pieces = {}
        assert len(values) == len(metas)
        for info, array in zip(metas, values):
            name = info["name"]
            vocab_start = int(name.rsplit("_", 1)[-1])
            width = min(3584, 25055-vocab_start)
            pieces[vocab_start] = np.asarray(array).reshape(width,68).T
        assert len(pieces) == 7
        logits = np.concatenate([pieces[k] for k in sorted(pieces)],axis=1)
        ref = references[index]
        assert logits.shape == ref.shape and np.isfinite(logits).all()
        cosine = float(np.vdot(logits, ref) / (np.linalg.norm(logits) * np.linalg.norm(ref)))
        dx_text, cpu_text = decode(logits), decode(ref)
        agreements.append(dx_text == cpu_text)
        print(json.dumps({"sample": index, "cosine": round(cosine, 5), "frame_argmax_match": round(float((logits.argmax(-1) == ref.argmax(-1)).mean()), 4), "cpu":cpu_text,"dx_m1":dx_text,"text_equal": agreements[-1],"wall_ms":round(wall_ms,3),"npu_time":engine.get_npu_inference_time()},ensure_ascii=False),flush=True)
    print(f"Exact transcript agreement: {sum(agreements)}/{len(agreements)}", flush=True)
finally:
    engine.dispose()
