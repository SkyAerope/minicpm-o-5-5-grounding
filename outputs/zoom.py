import json
import time
from math import ceil

import modal
from ablate import EXPLICIT, ORIGINAL, image, score_point

app = modal.App("o55-zoom-55")
vol = modal.Volume.from_name("minicpm-o55-grounding-v1")


def window(size, point):
    # 只使用全屏预测点，边缘处平移窗口以保持尺度。
    w, h = size
    cw, ch = ceil(w / 3), ceil(h / 3)
    x, y = point
    l, t = max(0, min(w - cw, x - cw // 2)), max(0, min(h - ch, y - ch // 2))
    return l, t, l + cw, t + ch


@app.function(
    image=image.add_local_python_source("ablate"),
    gpu="H200",
    cpu=(3, 5),
    memory=(16384, 114688),
    volumes={"/cache": vol},
    timeout=1530,
    max_containers=1,
    scaledown_window=2,
)
def run():
    start = time.monotonic()
    import io
    import wave
    import zipfile

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel

    data = zipfile.ZipFile("/cache/pairs.zip")
    rows = json.loads(data.read("rows.json"))[12:]
    model = AutoModel.from_pretrained(
        "/cache/o55",
        trust_remote_code=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        init_audio=True,
        init_tts=False,
        init_vision=True,
        device_map={"": "cuda:0"},
    ).eval()
    model.prepare_processor()
    print("loaded", torch.cuda.get_device_name(), flush=True)

    def infer(im, q, rect, combo=False):
        begin = time.monotonic()
        raw = model.chat(
            msgs=[
                {"role": "user", "content": [im, EXPLICIT if combo else ORIGINAL, q]}
            ],
            do_sample=False,
            num_beams=1,
            max_new_tokens=32,
            use_tts_template=not combo,
            generate_audio=False,
            enable_thinking=False,
            max_slice_nums=25 if combo else None,
        )
        # 先独立完成坐标映射，两次推理后才读取目标框。
        xy, _ = score_point(raw, rect, rect)
        return {"raw": raw, "xy": xy, "rect": rect, "sec": time.monotonic() - begin}

    for i, r in enumerate(rows):
        if time.monotonic() - start > 1470:
            return
        name = r["id"]
        im = Image.open(io.BytesIO(data.read(name + ".png"))).convert("RGB")
        full = (0, 0, *im.size)
        with wave.open(io.BytesIO(data.read(name + ".wav"))) as f:
            audio = (
                np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(
                    "float32"
                )
                / 32768
            )
        res = {}
        for key, q in [("text", r["query"]), ("voice", audio)][:: (-1 if i % 2 else 1)]:
            first = infer(im, q, full)
            res[key] = first
            if first["xy"] is None:
                res[key + "_zoom"] = {"raw": None, "xy": None, "sec": 0, "rect": None}
                continue
            rect = window(im.size, first["xy"])
            local = im.crop(rect)
            local = local.resize(
                tuple(n * 3 for n in local.size), Image.Resampling.BICUBIC
            )
            res[key + "_zoom"] = infer(local, q, rect)
        res["combo"] = infer(im, r["query"], full, True)
        l, t, u, v = r["bbox"]
        for p in res.values():
            p["hit"] = bool(p["xy"] and l <= p["xy"][0] <= u and t <= p["xy"][1] <= v)
            p["covered"] = bool(
                p["rect"]
                and p["rect"][0] <= l
                and p["rect"][1] <= t
                and p["rect"][2] >= u
                and p["rect"][3] >= v
            )
        yield {
            "id": name,
            "res": res,
            "elapsed": time.monotonic() - start,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }


@app.local_entrypoint()
def main():
    with open("outputs/zoom.jsonl", "x", encoding="utf8") as out:
        for i, r in enumerate(run.remote_gen()):
            print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
            print(
                i + 1,
                r["id"],
                round(r["elapsed"], 1),
                [k for k, p in r["res"].items() if p["hit"]],
                flush=True,
            )
