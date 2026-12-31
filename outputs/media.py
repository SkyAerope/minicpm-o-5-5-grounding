import json
import shutil
import zipfile
from pathlib import Path

from PIL import Image

for name in ["screens", "audio"]:
    (Path("outputs") / name).mkdir(exist_ok=True)
for z in ["pairs", "direct"]:
    with zipfile.ZipFile(f"work/{z}.zip") as data:
        rows = json.loads(data.read("rows.json"))
        for r in rows[12 if z == "pairs" else 0 :]:
            name = r["id"]
            shutil.copyfile(f"work/data/{name}.wav", f"outputs/audio/{name}.wav")
            with Image.open(f"work/data/{name}.png") as im:
                im.thumbnail((1920, 1440))
                im.convert("RGB").save(f"outputs/screens/{name}.jpg", quality=88)
