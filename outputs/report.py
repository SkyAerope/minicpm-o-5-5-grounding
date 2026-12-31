import html
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

out = Path("outputs")


def stats(rows, key="voice"):
    a = np.array([[r["res"][k]["hit"] for k in ("text", key)] for r in rows], int)
    n = len(a)
    b, c = (int(sum(a[:, 0] - a[:, 1] == x)) for x in (1, -1))
    d = a[:, 0] - a[:, 1]
    ci = np.percentile(
        np.random.default_rng(55).choice(d, (10000, n)).mean(1), [2.5, 97.5]
    )
    result = {
        "n": n,
        "both": int(a.prod(1).sum()),
        "text_only": b,
        "other_only": c,
        "neither": int((a.sum(1) == 0).sum()),
        "loss": float(d.mean()),
        "loss_ci": ci.tolist(),
        "degradation": b / int(a[:, 0].sum()) if a[:, 0].sum() else None,
        "mcnemar": min(
            1, 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c)
        ),
    }
    drift = []
    for r in rows:
        p, q = [r["res"][k]["xy"] for k in ("text", key)]
        if p and q:
            drift.append(math.dist(p, q))
    result["drift_n"] = len(drift)
    result["drift_p50_p90"] = np.percentile(drift, [50, 90]).tolist() if drift else None
    for k in ("text", key):
        preds = [r["res"][k] for r in rows]
        errors = []
        margins = []
        for r, p in zip(rows, preds):
            if p["xy"]:
                x, y = p["xy"]
                l, t, u, v = r["bbox"]
                errors.append(math.dist((x, y), ((l + u) / 2, (t + v) / 2)))
                margins.append(max(l - x, t - y, x - u, y - v))
        hits = sum(p["hit"] for p in preds)
        acc = hits / n
        z = 1.96
        center = acc + z * z / (2 * n)
        delta = z * math.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n))
        result[k] = {
            "hits": hits,
            "accuracy": acc,
            "wilson": [(center + s * delta) / (1 + z * z / n) for s in (-1, 1)],
            "valid": len(errors),
            "sec_p50_p95": np.percentile([p["sec"] for p in preds], [50, 95]).tolist(),
            "error_p50_p90": np.percentile(errors, [50, 90]).tolist()
            if errors
            else None,
            "hit_5_10_20": [sum(m <= t for m in margins) / n for t in [5, 10, 20]],
        }
    return result


def main():
    records = [
        json.loads(s)
        for s in (out / "predictions.jsonl").read_text(encoding="utf8").splitlines()
    ]
    pilot = [r for r in records if r["stage"] == "pilot"]
    rows = [r for r in records if r["stage"] == "pair"]
    extras = {r["id"]: r for r in records if r["stage"] == "extra"}
    for r in rows:
        r["res"].update(extras.get(r["id"], {}).get("res", {}))
        l, t, u, v = r["bbox"]
        r["size"] = next(
            k
            for k, m in zip(["<=16", "17-32", "33-64", ">64"], [16, 32, 64, 1e6])
            if min(u - l, v - t) <= m
        )
    summary = {
        "pilot": {
            k: sum(r["res"][k]["hit"] for r in pilot) for k in ("norm", "box", "pixel")
        },
        "mode": rows[0]["mode"],
        "elapsed": records[-1]["elapsed"],
        "peak_gib": max(r["vram"] for r in records),
        "all": stats(rows),
    }
    for col in ("lang", "ui_type", "size", "group", "platform"):
        summary[col] = {
            v: stats([r for r in rows if r[col] == v])
            for v in sorted({r[col] for r in rows})
        }

    def normalized(s):
        return "".join(c for c in s.casefold() if c.isalnum())

    transcripts = json.loads((out / "transcripts.json").read_bytes())
    for r in rows:
        r["matched"] = normalized(r["query"]) == normalized(transcripts[r["id"]])
    summary["matched"] = {
        str(v): stats([r for r in rows if r["matched"] == v])
        for v in {r["matched"] for r in rows}
    }
    for k in ("asr", "noise", "fast"):
        subset = [r for r in rows if k in r["res"]]
        if subset:
            summary[k] = stats(subset, k)
            summary[k]["against_voice"] = stats(
                [dict(r, res=dict(r["res"], text=r["res"]["voice"])) for r in subset], k
            )
            summary[k]["clean_voice_hits"] = sum(
                r["res"]["voice"]["hit"] for r in subset
            )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
    )
    s = summary["all"]
    if "--stats-only" in sys.argv:
        return
    print(s)
    cards = []
    folder = out / "cases"
    folder.mkdir(exist_ok=True)
    for r in sorted(
        rows, key=lambda r: r["res"]["text"]["hit"] == r["res"]["voice"]["hit"]
    ):
        name = r["id"]
        im = Image.open("work/data/" + name + ".png").convert("RGB")
        draw = ImageDraw.Draw(im)
        draw.rectangle(r["bbox"], outline="#00c97b", width=4)
        lines = []
        for k, col, rad, label in [
            ("text", "#167aff", 14, "文字"),
            ("voice", "#ff463e", 8, "语音"),
            ("asr", "#ae48df", 19, "转写"),
        ]:
            if k not in r["res"]:
                continue
            p = r["res"][k]
            if p["xy"]:
                x, y = p["xy"]
                draw.ellipse((x - rad, y - rad, x + rad, y + rad), outline=col, width=4)
            lines.append(
                f"<span style='border-bottom:3px solid {col}'>{label} {'✓' if p['hit'] else '×'} {html.escape(p['raw'])}</span>"
            )
        im.thumbnail((1800, 1300))
        im.save(folder / (name + ".jpg"), quality=85)
        alt = extras.get(name, {}).get("asr_text") or ""
        cards.append(
            f"""<details><summary>{html.escape(r["query"])}　{"　".join(lines)}</summary><audio controls preload="none" src="audio/{name}.wav"></audio><p>{name}　独立转写 {html.escape(alt)}　模型转写 {html.escape(r["res"].get("transcript", ""))}</p><a href="cases/{name}.jpg"><img loading="lazy" src="cases/{name}.jpg"></a></details>"""
        )
    body = """<!doctype html><meta charset=utf-8><title>MiniCPM-o 5.5 配对评测</title><style>body{max-width:1150px;margin:5% auto;font:16px/1.8 system-ui;color:#152942;padding:1em}h2{color:#006b62}details{border-top:1px solid #ddd;padding:12px}summary{cursor:pointer}img{width:100%}td,th{padding:6px 18px;text-align:right}table{background:#eff5fa}</style><h1>MiniCPM-o 5.5 · 截图点击定位</h1>"""
    body += f"""<h2>文字 {s["text"]["accuracy"]:.1%}　语音 {s["voice"]["accuracy"]:.1%}　差值 {s["loss"] * 100:+.2f} 个百分点</h2><p>ScreenSpot-Pro · {len(rows)} 对 · Windows 合成语音 · BF16 · {summary["mode"]}。差值按文字减语音计算，配对 Bootstrap 95% 区间为 {s["loss_ci"][0] * 100:.2f} 至 {s["loss_ci"][1] * 100:.2f} 个百分点。McNemar 双侧 p = {s["mcnemar"]:.4f}。</p><table><tr><th>分组<th>样本<th>文字命中<th>语音命中<th>仅文字<th>仅语音"""
    for name, g in [
        ("全部", s),
        *summary["lang"].items(),
        *summary["ui_type"].items(),
        *summary["size"].items(),
    ]:
        body += f"<tr><td>{html.escape(name)}<td>{g['n']}<td>{g['text']['hits']}<td>{g['voice']['hits']}<td>{g['text_only']}<td>{g['other_only']}"
    body += "</table><h2>逐例检查</h2><p>绿色框为真值，蓝圈为文字，红圈为语音，紫圈为转写。点击展开，优先展示命中结果不同的样本。坐标按原图评分。</p>"
    (out / "report.html").write_text(body + "".join(cards), encoding="utf8")


if __name__ == "__main__":
    main()
