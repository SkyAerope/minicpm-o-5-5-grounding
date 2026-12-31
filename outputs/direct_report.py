import html
import json
import sys

from bench import score
from PIL import Image
from report import out, stats


def read(name):
    return [json.loads(line) for line in (out / name).read_bytes().splitlines()]


records = read("direct.jsonl")
primary = {r["id"]: r for r in read("predictions.jsonl") if r["stage"] == "pair"}
summary = {}
images = out / "screens"
images.mkdir(exist_ok=True)
body = """<!doctype html><meta charset=utf-8><meta name="viewport" content="width=device-width, initial-scale=1"><title>直接坐标 · MiniCPM-o 5.5</title><style>body{max-width:1100px;margin:auto;padding:3%;font:16px/1.75 system-ui;color:#17293e}details{padding:12px 0;border-top:1px solid #ddd}summary{cursor:pointer}h2{color:#006756}svg{width:100%;background:#eee}table{background:#eff5fa}td,th{padding:5px 14px;text-align:right}strong{color:#1857ae}b{color:#ba2d19}</style><h1>MiniCPM-o 5.5 · 直接输出点击坐标</h1><p>模型输出 0–1000 的整数坐标。绿色框表示目标，蓝色为文字预测，红色为语音预测。点击标题展开原图比例预览。<a href="report.html">查看预测框中心实验</a></p>"""
for label, flag in [("ScreenSpot-v2", True), ("ScreenSpot-Pro", False)]:
    rows = [r for r in records if r["id"].startswith("v2_") == flag]
    if not rows:
        continue
    s = stats(rows)
    group = {"all": s}
    group["fallback"] = {}
    for k in ["text", "voice"]:
        boxes = [
            score(r["res"][k]["raw"], "box", r)
            for r in rows
            if r["res"][k]["xy"] is None
        ]
        gain = sum(hit for _, hit in boxes)
        group["fallback"][k] = {
            "boxes": sum(xy is not None for xy, _ in boxes),
            "gain": gain,
            "hits": s[k]["hits"] + gain,
        }
    for r in rows:
        x, y, u, v = r["bbox"]
        r["size"] = next(
            k
            for k, m in zip(["≤16", "17–32", "33–64", ">64"], [16, 32, 64, 1e6])
            if min(u - x, v - y) <= m
        )
    for col in ["lang", "platform", "ui_type", "size"]:
        group[col] = {
            key: stats([r for r in rows if r[col] == key])
            for key in sorted({r[col] for r in rows})
        }
    if not flag:
        for k in ["text", "voice"]:
            group[k + "_box_vs_point"] = stats(
                [
                    dict(
                        r,
                        res={"text": primary[r["id"]]["res"][k], "voice": r["res"][k]},
                    )
                    for r in rows
                ]
            )
    summary[label] = group
    if "--stats-only" in sys.argv:
        continue
    body += f"""<h2>{label}　{s["n"]} 对</h2><p><strong>文字 {s["text"]["accuracy"]:.1%}</strong>　<b>语音 {s["voice"]["accuracy"]:.1%}</b>　文字减语音 {s["loss"] * 100:+.2f} 个百分点，配对 95% 区间 [{s["loss_ci"][0] * 100:.2f}, {s["loss_ci"][1] * 100:.2f}]。精确 McNemar p = {s["mcnemar"]:.4f}。</p><table><tr><th>分组<th>样本<th>文字命中<th>语音命中<th>仅文字<th>仅语音"""
    for name, g in [
        ("全部", s),
        *group["platform"].items(),
        *group["ui_type"].items(),
        *group["size"].items(),
    ]:
        body += f"<tr><td>{html.escape(name)}<td>{g['n']}<td>{g['text']['hits']}<td>{g['voice']['hits']}<td>{g['text_only']}<td>{g['other_only']}"
    body += f"""</table><p>事后分析：对非标准输出尝试解析合法预测框，取中心后可多命中 {group["fallback"]["text"]["gain"]} 次文字和 {group["fallback"]["voice"]["gain"]} 次语音。上表仍按严格点坐标计分。</p><details><summary>展开逐条结果</summary>"""
    for r in sorted(
        rows, key=lambda r: r["res"]["text"]["hit"] == r["res"]["voice"]["hit"]
    ):
        name = r["id"]
        path = images / (name + ".jpg")
        if not path.exists():
            with Image.open("work/data/" + name + ".png") as im:
                im.thumbnail((1920, 1440))
                im.convert("RGB").save(path, quality=88)
        w, h = r["img_size"]
        x, y, u, v = r["bbox"]
        svg = f'<svg viewBox="0 0 {w} {h}"><image href="screens/{name}.jpg" width="{w}" height="{h}"/><rect x="{x}" y="{y}" width="{u - x}" height="{v - y}" fill="none" stroke="#00d586" stroke-width="4"/>'
        title = html.escape(r["query"])
        for k, color, radius, tag in [
            ("text", "#167aff", 16, "strong"),
            ("voice", "#ff463e", 9, "b"),
        ]:
            p = r["res"][k]
            title += (
                f"　<{tag}>{'✓' if p['hit'] else '×'} {html.escape(p['raw'])}</{tag}>"
            )
            if p["xy"]:
                a, b = p["xy"]
                svg += f'<circle cx="{a}" cy="{b}" r="{radius}" fill="none" stroke="{color}" stroke-width="4"/>'
        body += f"<details><summary>{title}</summary><audio controls preload='none' src='audio/{name}.wav'></audio>　{name}　{r['bbox']}{svg}</svg></details>"
    body += "</details>"
if "--stats-only" not in sys.argv:
    (out / "direct.html").write_text(body, encoding="utf8")
(out / "direct_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
)
