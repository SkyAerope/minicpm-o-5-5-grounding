import hashlib
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

out = Path("outputs")


def read(name):
    return [json.loads(line) for line in (out / name).read_bytes().splitlines()]


def geometry(w, h):
    # 根据固定版本处理器的候选网格和对齐规则复算尺寸
    def aligned(x, n):
        return max(n, round(x / n) * n)

    def resize(x, y):
        a = x / y
        b = int(448 / math.sqrt(a))
        return aligned(int(b * a), 56), aligned(b, 56)

    n = min(9, math.ceil(w * h / 448**2))
    base = resize(w, h)
    if n <= 1:
        return base, base, (1, 1)
    grids = [
        (i, j // i)
        for j in (n - 1, n, n + 1)
        if 1 < j <= 9
        for i in range(1, j + 1)
        if j % i == 0
    ]
    a, b = min(grids, key=lambda g: abs(math.log(w / h) - math.log(g[0] / g[1])))
    x, y = resize(aligned(w, a) / a, aligned(h, b) / b)
    return base, (x * a, y * b), (a, b)


def audit(rows, mode, archive):
    results = []
    with zipfile.ZipFile(archive) as z:
        ann = {r["id"]: r for r in json.loads(z.read("rows.json"))}
        for r in rows:
            name = r["id"]
            blob = z.read(name + ".png")
            assert blob == Path("work/data", name + ".png").read_bytes()
            w, h = Image.open(io.BytesIO(blob)).size
            assert [w, h] == r["img_size"] == ann[name]["img_size"]
            l, t, u, v = r["bbox"]
            assert (
                r["bbox"] == ann[name]["bbox"] and 0 <= l < u <= w and 0 <= t < v <= h
            )
            base, detail, grid = geometry(w, h)
            for k in ("text", "voice"):
                p = r["res"][k]
                row = {
                    "id": name,
                    "kind": r["ui_type"],
                    "lang": r["lang"],
                    "q": r["query"],
                    "input": k,
                    "size": [w, h],
                    "bbox": r["bbox"],
                    "base": base,
                    "detail": detail,
                    "grid": grid,
                    "short": min(u - l, v - t),
                    "effective": min((u - l) * detail[0] / w, (v - t) * detail[1] / h),
                    "raw": p["raw"],
                    "xy": p["xy"],
                    "hit": p["hit"],
                    "maps": {},
                    "sha": hashlib.sha256(blob).hexdigest(),
                }
                results.append(row)
                if p["xy"] is None:
                    continue
                a = json.loads(p["raw"])
                x, y = (
                    a[:2] if mode == "point" else [(a[0] + a[2]) / 2, (a[1] + a[3]) / 2]
                )

                def hit(i, j, bounds=(l, t, u, v)):
                    l, t, u, v = bounds
                    return l <= i <= u and t <= j <= v

                px, py = p["xy"]
                assert hit(px, py) == p["hit"]
                assert [round(x * (w - 1) / 1000), round(y * (h - 1) / 1000)] == p["xy"]
                row["maps"] = {
                    "standard": hit(x * w / 1000, y * h / 1000),
                    "round": hit(round(x * w / 1000), round(y * h / 1000)),
                    "floor": hit(int(x * w / 1000), int(y * h / 1000)),
                    "pixel": hit(x, y),
                    "swap": hit(y * w / 1000, x * h / 1000),
                    "scale1024": hit(x * w / 1024, y * h / 1024),
                    "base": hit(x * w / base[0], y * h / base[1]),
                    "detail": hit(x * w / detail[0], y * h / detail[1]),
                    "letterbox": hit(
                        (x - 500) * max(w, h) / 1000 + w / 2,
                        (y - 500) * max(w, h) / 1000 + h / 2,
                    ),
                }
                dx, dy = px - (l + u) / 2, py - (t + v) / 2
                row.update(
                    dx=dx,
                    dy=dy,
                    ex=max(0, l - px, px - u),
                    ey=max(0, t - py, py - v),
                    distance=round(math.hypot(dx, dy), 2),
                )
    return results


def summary(rows):
    valid = [r for r in rows if r["xy"]]
    return {
        "n": len(rows),
        "valid": len(valid),
        "hit": sum(r["hit"] for r in rows),
        "maps": {k: sum(r["maps"][k] for r in valid) for k in valid[0]["maps"]},
        "margin": [
            sum(max(r["ex"], r["ey"]) <= m for r in valid)
            for m in [1, 5, 10, 20, 50, 100]
        ],
        "far": sum(max(r["ex"], r["ey"]) > 100 for r in valid),
        "signed_median": [
            float(np.median([r[k] for r in valid])) for k in ["dx", "dy"]
        ],
        "corr": [
            float(
                np.corrcoef(
                    [r["xy"][k] / r["size"][k] for r in valid],
                    [
                        (r["bbox"][k] + r["bbox"][k + 2]) / 2 / r["size"][k]
                        for r in valid
                    ],
                )[0, 1]
            )
            for k in range(2)
        ],
        "short": float(np.median([r["short"] for r in rows])),
        "effective": float(np.median([r["effective"] for r in rows])),
    }


direct = read("direct.jsonl")
main = read("predictions.jsonl")
data = {}
for label, rows, mode, src in [
    ("v2", direct[:120], "point", "direct"),
    ("pro", direct[120:], "point", "pairs"),
    ("box", main[12:170], "box", "pairs"),
]:
    detail = audit(rows, mode, "work/" + src + ".zip")
    data[label] = {
        k: summary([r for r in detail if r["input"] == k]) for k in ("text", "voice")
    }
    data[label]["rows"] = detail
    print(label, data[label]["text"], data[label]["voice"]["maps"])
    print(
        "grids",
        Counter((tuple(r["size"]), r["detail"]) for r in detail[::2]).most_common(4),
    )
(out / "audit.json").write_text(
    json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8"
)
import html

page = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>ScreenSpot-Pro 失败复核</title>
<style>body{font:16px/1.7 system-ui;color:#152641;margin:auto;max-width:1080px;padding:24px}h2{color:#086958}select,button{font:inherit;padding:5px}section{padding:12px;border-bottom:1px solid #cbd5e1}svg{width:100%;background:#eef}details{cursor:pointer}small{color:#54627a}b{color:#0758cd}strong{color:#b54900}header{background:white;position:sticky;top:0;padding:10px 0}</style>
<h1>ScreenSpot-Pro · 文字定位复核</h1><p>158 张原图。<b>蓝圈为直接点</b>，<strong>橙圈为独立预测框的中心</strong>，绿色矩形为标注。展开后点击图片切换全局与目标局部视图。距离按点到标注框的最大轴向间距计算。</p>
<p>9 次命中，9 次格式失败，99 次偏出 100 像素以上。切片尺寸按处理器源码推算，非推理日志。图像为缩略预览，所有数字均基于原始像素。</p>
<header><select id="filter" onchange="showRows()"><option>代表案例</option><option>全部</option><option>超出 100 px</option><option>偏出 21–100 px</option><option>偏出 1–20 px</option><option>格式错误</option><option>命中</option></select>　<span id="count"></span></header>"""
examples = {
    "vscode_macos_28": "目标在左下方的笔记本标签，预测落在左上标签栏附近，纵向超出 795 px。",
    "word_macos_26": "横向越过导出按钮 5 px，纵坐标位于框内。",
    "vscode_macos_29": "直接点在标注上方 3 px，预测框中心命中。",
    "stata_windows_45": "要求输出点却返回四个数，中心换算后仍未命中。",
    "windows_common_windows_54": "4K 设置页中预测点与返回按钮远离，横纵两个方向均偏出。",
    "stata_windows_1": "直接点横向超过标注 105 px，但换成预测框后命中。",
}
for r, s in zip(data["pro"]["rows"][::2], data["box"]["rows"][::2], strict=True):
    assert r["id"] == s["id"]
    name = r["id"]
    w, h = r["size"]
    l, t, u, v = r["bbox"]
    dist = max(r["ex"], r["ey"]) if r["xy"] else None
    cat = (
        5
        if dist is None
        else 6
        if dist == 0
        else 4
        if dist <= 20
        else 3
        if dist <= 100
        else 2
    )
    note = examples.get(name, "")
    full = f"0 0 {w} {h}"
    cw = min(w, max(460, (u - l) * 2))
    ch = min(h, max(250, (v - t) * 2))
    zoom = f"{max(0, min(w - cw, (l + u - cw) / 2))} {max(0, min(h - ch, (t + v - ch) / 2))} {cw} {ch}"
    page += f"""<section data-cat="{cat}" data-example="{int(bool(note))}"><details><summary>{html.escape(r["q"])}　<b>{r["xy"] or "格式错误"}</b>　<strong>{s["xy"]}</strong>　{str(dist) + " px" if dist is not None else ""}</summary><p>{note}</p><small>{name}　原图 {w}×{h}　切片合计 {r["detail"]}　目标 {r["bbox"]}　预计缩放后短边 {r["effective"]:.1f} px<br>模型输出 {html.escape(r["raw"])} ／ {html.escape(s["raw"])}</small>
 <svg viewBox="{full}" onclick="this.setAttribute('viewBox',this.getAttribute('viewBox')=='{full}'?'{zoom}':'{full}')"><image href="screens/{name}.jpg" width="{w}" height="{h}" preserveAspectRatio="none"/><rect x="{l}" y="{t}" width="{u - l}" height="{v - t}" stroke="#00bf69" fill="none" vector-effect="non-scaling-stroke" stroke-width="2"/>"""
    for item, col, rad in [(r, "#007bff", 12), (s, "#ff7500", 7)]:
        if item["xy"]:
            x, y = item["xy"]
            page += f'<circle cx="{x}" cy="{y}" r="{rad}" stroke="{col}" fill="none" vector-effect="non-scaling-stroke" stroke-width="2"/>'
    page += "</svg></details></section>"
page += """<script>function showRows(){let n=0,k=document.querySelector('select').selectedIndex;for(let row of document.querySelectorAll('section')){row.hidden=!(k===1||k===0&&row.dataset.example==='1'||k===Number(row.dataset.cat));if(!row.hidden)n++;row.querySelector('details').open=k===0&&!row.hidden}document.querySelector('#count').textContent=n+' 个案例'}showRows()</script>"""
(out / "audit.html").write_text(page, encoding="utf8")
