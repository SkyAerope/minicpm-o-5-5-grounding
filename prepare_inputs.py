"""从固定版本的公开数据集及随仓库提供的音频重建两份输入。"""

import argparse
import hashlib
import json
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PRO = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/210e78d3844251110bff86c95835ebd37a6930fa/images/"
V2 = "https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c/screenspotv2_image.zip"
WORK = Path("work")
DATA = WORK / "data"


def download(url, target):
    partial = target.with_suffix(".part")
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    backoff_factor=1,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        with session.get(url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with partial.open("wb") as stream:
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
    partial.replace(target)


def path(row, ext):
    return DATA / (row["id"] + "." + ext)


def checked(blob, row, ext):
    if hashlib.sha256(blob).hexdigest() != row[ext + "_sha256"]:
        raise ValueError(f"文件校验不通过 {row['id']}.{ext}")
    return blob


def fetch_pro(row):
    target = path(row, "png")
    if not target.exists():
        download(PRO + row["img_filename"], target)


def fetch_v2(rows):
    missing = [r for r in rows if not path(r, "png").exists()]
    if not missing:
        return
    archive = WORK / "full.zip"
    if not archive.exists():
        download(V2, archive)
    with zipfile.ZipFile(archive) as src:
        files = {
            Path(p).name: p for p in src.namelist() if not p.startswith("__MACOSX")
        }
        for r in missing:
            path(r, "png").write_bytes(
                checked(src.read(files[r["img_filename"]]), r, "png")
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="已有的按样本 ID 命名的 PNG 目录")
    parser.add_argument("--pro-only", action="store_true", help="仅准备专业集")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("inputs/manifest.json").read_bytes())
    for group, rows in manifest.items():
        if group == "direct" and args.pro_only:
            continue
        for r in rows:
            target = path(r, "png")
            if (
                args.cache
                and not target.exists()
                and (args.cache / target.name).is_file()
            ):
                shutil.copyfile(args.cache / target.name, target)
        if group == "pairs":
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(fetch_pro, rows))
        else:
            fetch_v2(rows)
        tmp = WORK / (group + ".zip.part")
        original = [
            {k: v for k, v in r.items() if not k.endswith("_sha256")} for r in rows
        ]
        with zipfile.ZipFile(tmp, "w") as out:
            for r in rows:
                wav = path(r, "wav")
                wav.write_bytes(
                    checked((Path("inputs/audio") / wav.name).read_bytes(), r, "wav")
                )
                png = path(r, "png")
                out.writestr(png.name, checked(png.read_bytes(), r, "png"))
                out.write(wav, wav.name)
            out.writestr("rows.json", json.dumps(original))
        tmp.replace(WORK / (group + ".zip"))
        (WORK / ("list.json" if group == "pairs" else "v2list.json")).write_text(
            json.dumps(original, ensure_ascii=False), encoding="utf8"
        )
        print(group, len(rows))
    shutil.copyfile("outputs/transcripts.json", WORK / "asr.json")


if __name__ == "__main__":
    main()
