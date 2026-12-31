import html
import json
from pathlib import Path

from ablate import score_point
from report import stats
from zoom import window

root = Path("outputs")


def read(name):
    return [json.loads(line) for line in (root / name).read_bytes().splitlines()]


inputs = {r["id"]: r for r in read("direct.jsonl")[120:]}
rows = read("zoom.jsonl")
assert len({r["id"] for r in rows}) == len(rows)
for r in rows:
    orig = inputs[r["id"]]
    for field in ["query", "lang", "ui_type", "img_size", "bbox"]:
        r[field] = orig[field]
    for k, p in r["res"].items():
        if k.endswith("_zoom"):
            a = r["res"][k.split("_")[0]]
            p["sec"] += a["sec"]
            if not a["xy"]:
                assert p["raw"] is None and not p["hit"]
                continue
            assert tuple(p["rect"]) == window(r["img_size"], a["xy"])
        else:
            assert tuple(p["rect"]) == (0, 0, *r["img_size"])
        assert score_point(p["raw"], p["rect"], r["bbox"]) == (p["xy"], p["hit"])


def compare(data, key, other):
    s = stats(
        [dict(r, res={"text": r["res"][key], "voice": r["res"][other]}) for r in data]
    )
    return {
        "n": s["n"],
        "first": s["text"],
        "second": s["voice"],
        "gain": s["other_only"],
        "loss": s["text_only"],
        "both": s["both"],
        "neither": s["neither"],
        "delta": -s["loss"],
        "ci": [-v for v in s["loss_ci"][::-1]],
        "p": s["mcnemar"],
        "covered": sum(r["res"][other]["covered"] for r in data),
    }


summary = {}
for name, key, other in [
    ("text", "text", "text_zoom"),
    ("voice", "voice", "voice_zoom"),
    ("combo", "text", "combo"),
    ("modality", "text_zoom", "voice_zoom"),
]:
    summary[name] = compare(rows, key, other)
    for field in ["lang", "ui_type"]:
        summary[name][field] = {
            value: compare([r for r in rows if r[field] == value], key, other)
            for value in {r[field] for r in rows}
        }
summary["elapsed"] = rows[-1]["elapsed"]
summary["peak_gib"] = rows[-1]["peak_gib"]
(root / "zoom_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
page = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>MiniCPM-o 5.5 · 自动放大</title><style>body{max-width:1100px;margin:auto;padding:20px;color:#152641;font:16px/1.7 system-ui}summary{cursor:pointer}details{border-bottom:1px solid #ccd7df;padding:10px 0}svg{width:100%}h2{color:#046659}td,th{padding:7px 15px;text-align:right;border-bottom:1px solid #ddd}table{border-collapse:collapse}b{color:#1259a6}strong{color:#bd3114}</style><h1>模型自主定位后放大</h1><p>以首次预测为中心，裁取原图宽高各约三分之一的区域，越界时平移，再放大三倍。第二次使用相同原始指令。两步都不读取目标标注。首次未返回有效点则计失败。页面显示的是原图位置。</p><table><tr><th>输入<th>总数<th>首轮命中<th>完整覆盖目标<th>放大命中<th>挽回<th>丢失<th>两步中位秒数"""
for k, name in [("text", "文字"), ("voice", "语音")]:
    s = summary[k]
    page += f"<tr><td>{name}<td>{len(rows)}<td>{s['first']['hits']}<td>{s['covered']}<td>{s['second']['hits']}<td>{s['gain']}<td>{s['loss']}<td>{s['second']['sec_p50_p95'][0]:.2f}"
page += "</table><p>绿框为标注，黄框为自动裁剪范围，<b>蓝圈为首轮</b>，<strong>红圈为放大后</strong>。优先展示挽回与丢失案例。</p>"
for k, name in [("text", "文字"), ("voice", "语音")]:
    page += f"<h2>{name}</h2><details><summary>展开 {len(rows)} 个案例</summary>"
    for r in sorted(
        rows, key=lambda r: int(r["res"][k]["hit"]) - int(r["res"][k + "_zoom"]["hit"])
    ):
        p, q = r["res"][k], r["res"][k + "_zoom"]
        w, h = r["img_size"]
        i = r["id"]
        title = html.escape(r["query"])
        page += f"""<details><summary>{title}　<b>{"✓" if p["hit"] else "×"} {p["xy"]}</b> → <strong>{"✓" if q["hit"] else "×"} {q["xy"]}</strong></summary>"""
        if k == "voice":
            page += f'<audio controls preload="none" src="audio/{i}.wav"></audio>'
        page += f"""<p>{i}　原图 {w}×{h}　目标 {r["bbox"]}</p><svg viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" preserveAspectRatio="none" href="screens/{i}.jpg"/>"""
        for rect, col in [(q["rect"], "#ffa700"), (r["bbox"], "#00d668")]:
            if rect:
                x, y, u, v = rect
                page += f'<rect x="{x}" y="{y}" width="{u - x}" height="{v - y}" fill="none" stroke="{col}" stroke-width="4"/>'
        for pred, col, rad in [(p, "#167aff", 15), (q, "#ff3121", 8)]:
            if pred["xy"]:
                x, y = pred["xy"]
                page += f'<circle cx="{x}" cy="{y}" r="{rad}" fill="none" stroke="{col}" stroke-width="4"/>'
        page += "</svg></details>"
    page += "</details>"
(root / "zoom.html").write_text(page, encoding="utf8")
