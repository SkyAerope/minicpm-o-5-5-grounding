import json
import random
import time
from math import ceil
from pathlib import Path

import modal

app = modal.App("o55-ablate-55")
vol = modal.Volume.from_name("minicpm-o55-grounding-v1", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "libgomp1")
    .uv_pip_install(
        "torch==2.10.0",
        "torchvision==0.25.0",
        "torchaudio==2.10.0",
        "transformers==5.27.1",
        "accelerate",
        "minicpmo-utils>=2.0.5",
        "librosa",
        "pillow",
        "soundfile",
        "einops",
        "sentencepiece",
    )
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "OMP_NUM_THREADS": "3"})
)
rev = "22e33b1e4e59ae15bf1ea925605e6c79917dfd32"


@app.function(
    image=image,
    cpu=(2, 4),
    memory=(4096, 24576),
    volumes={"/cache": vol},
    timeout=1050,
    retries=0,
    scaledown_window=2,
)
def prepare():

    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    for pattern in [["*.py", "*.json", "*.jinja"], ["*.safetensors"]]:
        loc = snapshot_download(
            "openbmb/MiniCPM-o-5_5",
            revision=rev,
            local_dir="/cache/o55",
            allow_patterns=pattern,
            ignore_patterns=["assets/*"],
            max_workers=5,
        )
        vol.commit()
        print(pattern, flush=True)
        if "*.py" in pattern:
            AutoProcessor.from_pretrained(loc, trust_remote_code=True)
            config = AutoConfig.from_pretrained(loc, trust_remote_code=True)
            print(get_class_from_dynamic_module(config.auto_map["AutoModel"], loc))
    return sum(p.stat().st_size for p in Path(loc).glob("*.safetensors"))


ORIGINAL = "Locate the UI element requested in the following instruction. Output only its center point [x,y], normalized to 0-1000 as a JSON array of integers. Origin is top left. No explanation. Instruction:"
EXPLICIT = """You are a GUI grounding agent. Identify the exact clickable UI element described by the user in this screenshot.
The top-left corner is (0, 0) and the bottom-right corner is (1000, 1000).
X increases to the right and Y increases downward. Use the entire screenshot as the coordinate system.
Return one point strictly inside the requested element, preferably its center.
Output exactly two integers as [x, y]. Do not output a bounding box or explanations.
Instruction:"""
ARMS = ("base", "no_tts", "explicit", "s16", "s25", "crop")


def region(row):
    rng = random.Random("crop55:" + row["id"])

    def axis(lo, hi, n):
        size = min(n, max(ceil(n / 3), hi - lo + 48))
        origin = rng.randint(max(0, hi - size), min(lo, n - size))
        return origin, origin + size

    x, y, u, v = row["bbox"]
    a, b = axis(x, u, row["img_size"][0])
    c, d = axis(y, v, row["img_size"][1])
    return (a, c, b, d)


def score_point(raw, rect, box):
    try:
        p = json.loads(raw)
    except (TypeError, ValueError):
        return None, False
    if (
        not isinstance(p, list)
        or len(p) != 2
        or not all(type(v) is int and 0 <= v <= 1000 for v in p)
    ):
        return None, False
    x, y = [a + round(c * (b - a - 1) / 1000) for a, b, c in zip(rect[:2], rect[2:], p)]
    l, t, r, b = box
    return [x, y], l <= x <= r and t <= y <= b


@app.function(
    image=image,
    gpu="H200",
    cpu=(3, 5),
    memory=(16384, 114688),
    volumes={"/cache": vol},
    timeout=1170,
    max_containers=1,
    scaledown_window=2,
)
def ablate(completed=()):
    start = time.monotonic()
    import io
    import zipfile

    import torch
    from PIL import Image
    from transformers import AutoModel

    data = zipfile.ZipFile("/cache/pairs.zip")
    rows = json.loads(data.read("rows.json"))[12:]
    assert len(rows) == 158
    random.Random(5501).shuffle(rows)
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
    processor = model.processor.image_processor
    print(
        "loaded",
        torch.cuda.get_device_name(),
        processor.max_slice_nums,
        processor.scale_resolution,
        flush=True,
    )
    # 记录实际预处理网格与视觉 token，避免把上限当成实际切片数。
    original = processor.get_sliced_images
    info = {}

    def observe(*args, **kwargs):
        images, grid, base, patch = original(*args, **kwargs)
        info.update(
            grid=grid,
            overview=images[0].size,
            tile=images[-1].size,
            count=len(images) - 1,
            tokens=int(base + (len(images) - 1) * patch),
        )
        return images, grid, base, patch

    processor.get_sliced_images = observe

    def predict(r, im, arm):
        rect = (0, 0, *im.size)
        if arm == "crop":
            rect = region(r)
            im = im.crop(rect)
            # 放大后再沿用模型的默认切片处理。
            im = im.resize(tuple(n * 3 for n in im.size), Image.Resampling.BICUBIC)
        limit = {"s16": 16, "s25": 25}.get(arm)
        prompt = EXPLICIT if arm == "explicit" else ORIGINAL
        info.clear()
        before = time.monotonic()
        raw, rendered = model.chat(
            msgs=[{"role": "user", "content": [im, prompt, r["query"]]}],
            do_sample=False,
            num_beams=1,
            max_new_tokens=32,
            use_tts_template=arm != "no_tts",
            generate_audio=False,
            enable_thinking=False,
            max_slice_nums=limit,
            return_prompt=True,
        )
        elapsed = time.monotonic() - before
        xy, hit = score_point(raw, rect, r["bbox"])
        return dict(
            raw=raw,
            xy=xy,
            hit=hit,
            sec=elapsed,
            rect=rect,
            tts="<|tts_bos|>" in rendered,
            **info,
        )

    for i, r in enumerate(rows):
        if r["id"] in completed:
            continue
        if time.monotonic() - start > 1110:
            return
        im = Image.open(io.BytesIO(data.read(r["id"] + ".png"))).convert("RGB")
        assert list(im.size) == r["img_size"]
        arms = list(ARMS)
        random.Random(i + 55).shuffle(arms)
        res = {arm: predict(r, im, arm) for arm in arms}
        yield {
            "id": r["id"],
            "query": r["query"],
            "lang": r["lang"],
            "ui_type": r["ui_type"],
            "img_size": r["img_size"],
            "bbox": r["bbox"],
            "res": res,
            "elapsed": time.monotonic() - start,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        }


@app.local_entrypoint()
def main():
    if sum(
        f.path.endswith(".safetensors") for f in vol.listdir("/o55")
    ) != 16 or not any(f.path.endswith("pairs.zip") for f in vol.listdir("/")):
        raise RuntimeError("权重或输入不完整")
    path = Path("outputs/ablation.jsonl")
    prior = (
        [json.loads(s) for s in path.read_bytes().splitlines()] if path.exists() else []
    )
    completed = {r["id"] for r in prior}
    if len(completed) != len(prior) or any(set(r["res"]) != set(ARMS) for r in prior):
        raise ValueError("已有结果重复或条件不完整")
    if len(completed) == 158:
        return
    with path.open("a", encoding="utf8") as out:
        for i, row in enumerate(ablate.remote_gen(completed), start=len(prior)):
            row["resume_offset"] = len(prior)
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(
                i + 1,
                row["id"],
                round(row["elapsed"], 1),
                [k for k, p in row["res"].items() if p["hit"]],
                flush=True,
            )
