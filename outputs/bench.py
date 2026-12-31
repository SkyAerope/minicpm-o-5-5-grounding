import json
import time
from pathlib import Path

import modal

app = modal.App("o55-paired-55")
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


def score(raw, mode, r):
    w, h = r["img_size"]
    try:
        a = json.loads(raw)
        if (
            type(a) != list
            or len(a) != (4 if mode == "box" else 2)
            or any(type(x) != int for x in a)
        ):
            return None, False
        if mode == "pixel":
            x, y = a
            if not (0 <= x < w and 0 <= y < h):
                return None, False
        else:
            if not all(0 <= v <= 1000 for v in a):
                return None, False
            if mode == "box":
                if a[2] <= a[0] or a[3] <= a[1]:
                    return None, False
                a = [(a[0] + a[2]) / 2, (a[1] + a[3]) / 2]
            x, y = [round(v * (d - 1) / 1000) for v, d in zip(a, (w, h))]
        l, t, b, c = r["bbox"]
        return [x, y], l <= x <= b and t <= y <= c
    except (ValueError, TypeError):
        return None, False


@app.function(
    image=image,
    gpu="H200",
    cpu=(3, 5),
    memory=(16384, 114688),
    volumes={"/cache": vol},
    timeout=1920,
    max_containers=1,
    scaledown_window=2,
)
def evaluate(asr, seconds):
    yield from run_pairs(asr, seconds, False)


@app.function(
    image=image,
    gpu="H200",
    cpu=(3, 5),
    memory=(16384, 114688),
    volumes={"/cache": vol},
    timeout=1000,
    max_containers=1,
    scaledown_window=2,
)
def direct_points():
    yield from run_pairs({}, 945, True)


def run_pairs(asr, seconds, direct):
    import io
    import wave
    import zipfile

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel

    start = time.monotonic()
    deadline = start + min(seconds, 1850)
    data = zipfile.ZipFile("/cache/pairs.zip")
    rows = json.loads(data.read("rows.json"))
    if direct:
        regular = zipfile.ZipFile("/cache/direct.zip")
        rows = json.loads(regular.read("rows.json")) + rows[12:]
    print("loading", len(rows), torch.cuda.get_device_name(), flush=True)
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

    def infer(im, q, mode, r):
        w, h = im.size
        spec = {
            "norm": "center point [x,y], normalized to 0-1000",
            "box": "bounding box [left,top,right,bottom], normalized to 0-1000",
            "pixel": f"center point [x,y] in pixels on this {w}x{h} screenshot",
        }[mode]
        prompt = f"Locate the UI element requested in the following instruction. Output only its {spec} as a JSON array of integers. Origin is top left. No explanation. Instruction:"
        before = time.monotonic()
        raw = model.chat(
            msgs=[{"role": "user", "content": [im, prompt, q]}],
            do_sample=False,
            num_beams=1,
            max_new_tokens=32,
            use_tts_template=True,
            generate_audio=False,
            enable_thinking=False,
        )
        xy, hit = score(raw, mode, r)
        return {"raw": raw, "xy": xy, "hit": hit, "sec": time.monotonic() - before}

    def read(r):
        key = r["id"]
        source = regular if direct and key.startswith("v2_") else data
        im = Image.open(io.BytesIO(source.read(key + ".png"))).convert("RGB")
        with wave.open(io.BytesIO(source.read(key + ".wav"))) as f:
            audio = (
                np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(
                    "float32"
                )
                / 32768
            )
        return im, audio

    def event(r, stage, res):
        return dict(
            **r,
            stage=stage,
            res=res,
            elapsed=time.monotonic() - start,
            vram=torch.cuda.max_memory_allocated() / 2**30,
        )

    modes = ["norm", "pixel", "box"]
    votes = {m: [0, 0] for m in modes}
    pilot_count = 0 if direct else 12
    for r in rows[:pilot_count]:
        im, audio = read(r)
        results = {}
        for m in modes:
            pred = infer(im, r["query"], m, r)
            votes[m][0] += int(pred["hit"])
            votes[m][1] += int(pred["xy"] is not None)
            results[m] = pred
        yield event(r, "pilot", results)
    mode = "norm" if direct else max(modes, key=votes.get)
    done = []
    for i, r in enumerate(rows[pilot_count:]):
        if time.monotonic() > deadline - 25:
            return
        im, audio = read(r)
        inputs = [("text", r["query"]), ("voice", audio)]
        res = {k: infer(im, q, mode, r) for k, q in inputs[:: (-1 if i % 2 else 1)]}
        done.append((r, res))
        yield dict(event(r, "pair", res), mode=mode)
    if direct:
        return
    for i, (r, res) in enumerate(done):
        if time.monotonic() > deadline - 25:
            return
        im, audio = read(r)
        alt = asr.get(r["id"])
        extra = {}
        if alt is not None:
            extra["asr"] = (
                res["text"]
                if alt == r["query"]
                else (
                    infer(im, alt, mode, r)
                    if alt
                    else {"raw": "", "xy": None, "hit": False, "sec": 0}
                )
            )
        if i < 20:
            import subprocess

            import imageio_ffmpeg

            pcm = subprocess.check_output(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-loglevel",
                    "error",
                    "-f",
                    "f32le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-i",
                    "-",
                    "-af",
                    "atempo=1.3",
                    "-f",
                    "f32le",
                    "-",
                ],
                input=audio.tobytes(),
                timeout=5,
            )
            extra["fast"] = infer(im, np.frombuffer(pcm, dtype="<f4").copy(), mode, r)
            noise = np.random.default_rng(i).normal(size=len(audio)).astype("float32")
            extra["noise"] = infer(
                im, np.clip(audio + noise * np.std(audio) * 0.316228, -1, 1), mode, r
            )
        if res["text"]["hit"] and not res["voice"]["hit"]:
            extra["transcript"] = model.chat(
                msgs=[
                    {
                        "role": "user",
                        "content": [
                            "Transcribe this audio verbatim in its original language. Output only the transcript.",
                            audio,
                        ],
                    }
                ],
                do_sample=False,
                num_beams=1,
                max_new_tokens=80,
                generate_audio=False,
            )
        yield dict(event(r, "extra", extra), asr_text=alt, mode=mode)


@app.local_entrypoint()
def supplement():
    previous = [
        json.loads(line)
        for line in Path("outputs/predictions.jsonl").read_bytes().splitlines()
    ]
    if sum(r["stage"] == "pair" for r in previous) != 158:
        raise RuntimeError("请先核对前一阶段用量及完成情况")
    if not any(f.path.endswith("direct.zip") for f in vol.listdir("/")):
        raise RuntimeError("缺少坐标补测数据")
    with open("outputs/direct.jsonl", "x", encoding="utf8") as out:
        for row in direct_points.remote_gen():
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(row["id"], round(row["elapsed"], 1), flush=True)


@app.local_entrypoint()
def main(seconds: int = 1850):
    if not 120 <= seconds <= 1850:
        raise ValueError("运行时长应在 120 到 1850 秒之间")
    files = list(vol.listdir("/o55"))
    if sum(f.path.endswith(".safetensors") for f in files) != 16:
        raise RuntimeError("模型权重不完整")
    if not any(f.path.endswith("pairs.zip") for f in vol.listdir("/")):
        raise RuntimeError("缺少配对数据")
    path = Path("work/asr.json")
    with open("outputs/predictions.jsonl", "x", encoding="utf8") as out:
        for row in evaluate.remote_gen(
            json.loads(path.read_bytes()) if path.exists() else {}, seconds
        ):
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(
                row["stage"],
                row["id"],
                round(row["elapsed"], 1),
                str(row["res"])[:230],
                flush=True,
            )
