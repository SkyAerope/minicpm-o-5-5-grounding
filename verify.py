"""在临时目录独立复算，保留已发布的原始结果。"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from prepare_inputs import checked


def verify():
    if not __debug__:
        raise RuntimeError("请关闭 Python 优化模式，以保留校验断言")
    source = Path("outputs")
    sys.path.insert(0, str(source.resolve()))
    from bench import score

    manifest = json.loads(Path("inputs/manifest.json").read_bytes())
    index = {r["id"]: r for rows in manifest.values() for r in rows}
    assert len(index) == 290
    for r in index.values():
        checked((Path("inputs/audio") / (r["id"] + ".wav")).read_bytes(), r, "wav")
    for name, count in [
        ("direct", 278),
        ("predictions", 328),
        ("ablation", 158),
        ("zoom", 158),
    ]:
        rows = [
            json.loads(line)
            for line in (source / (name + ".jsonl")).read_bytes().splitlines()
        ]
        assert len(rows) == count
        for row in rows:
            ref = index[row["id"]]
            for key in ["bbox", "img_size", "query"]:
                if key in row:
                    assert row[key] == ref[key]
            if name in ("direct", "predictions"):
                for arm, p in row["res"].items():
                    if arm != "transcript":
                        assert score(p["raw"], row.get("mode", arm), ref) == (
                            p["xy"],
                            p["hit"],
                        )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = root / "outputs"
        dest.mkdir()
        for pattern in ("*.py", "*.jsonl", "transcripts.json"):
            for p in source.glob(pattern):
                shutil.copyfile(p, dest / p.name)
        env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_")}
        env["MODAL_CONFIG_PATH"] = str(root / "offline.toml")
        for script, result in [
            ("report", "summary"),
            ("direct_report", "direct_summary"),
            ("ablation_report", "ablation_stats"),
            ("zoom_report", "zoom_stats"),
        ]:
            subprocess.run(
                [sys.executable, "outputs/" + script + ".py", "--stats-only"],
                cwd=root,
                env=env,
                check=True,
            )
            name = result + ".json"
            if json.loads((dest / name).read_bytes()) != json.loads(
                (source / name).read_bytes()
            ):
                raise ValueError("报告复算结果与快照不一致 " + name)
            print(name, "OK")


if __name__ == "__main__":
    verify()
