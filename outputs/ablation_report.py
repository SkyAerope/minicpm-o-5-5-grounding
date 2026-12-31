import json
import math
import statistics
from pathlib import Path

import numpy as np
from ablate import ARMS, region, score_point

root = Path("outputs")


def read(name):
    return [json.loads(line) for line in (root / name).read_bytes().splitlines()]


rows = read("ablation.jsonl")
old = {r["id"]: r for r in read("direct.jsonl")[120:]}
assert len({r["id"] for r in rows}) == len(rows)
for r in rows:
    orig = old[r["id"]]
    assert all(orig[k] == r[k] for k in ["bbox", "img_size", "query"])
    for k in ARMS:
        p = r["res"][k]
        assert p["tts"] == (k != "no_tts")
        rect = region(r) if k == "crop" else (0, 0, *r["img_size"])
        assert tuple(p["rect"]) == rect and score_point(p["raw"], rect, r["bbox"]) == (
            p["xy"],
            p["hit"],
        )
        assert p["count"] <= {"s16": 16, "s25": 25}.get(k, 9)


def calc(sample):
    n = len(sample)
    result = {}
    baseline = np.array([int(r["res"]["base"]["hit"]) for r in sample])
    for k in ARMS:
        preds = [r["res"][k] for r in sample]
        scores = np.array([int(p["hit"]) for p in preds])
        diff = scores - baseline
        win, loss = (int(sum(diff == v)) for v in [1, -1])
        total = win + loss
        prob = min(
            1,
            2 * sum(math.comb(total, i) for i in range(min(win, loss) + 1)) / 2**total,
        )
        distances = []
        for p, r in zip(preds, sample):
            if p["xy"]:
                x, y = p["xy"]
                l, t, u, v = r["bbox"]
                distances.append(max(0, l - x, x - u, t - y, y - v))
        result[k] = {
            "n": n,
            "hits": int(sum(scores)),
            "acc": float(scores.mean()),
            "delta": float(diff.mean()),
            "gained": win,
            "lost": loss,
            "p": prob,
            "ci": np.percentile(
                np.random.default_rng(5501).choice(diff, (10000, n)).mean(axis=1),
                [2.5, 97.5],
            ).tolist(),
            "valid": len(distances),
            "hit20": sum(d <= 20 for d in distances),
            "far": sum(d > 100 for d in distances),
            "median_sec": statistics.median(p["sec"] for p in preds),
            "mean_slices": statistics.mean(p["count"] for p in preds),
            "mean_tokens": statistics.mean(p["tokens"] for p in preds),
            "changed_grid": sum(
                p["grid"] != r["res"]["base"]["grid"] for r, p in zip(sample, preds)
            ),
        }
    return result


info = {
    "all": calc(rows),
    "first50": calc(rows[:50]),
    "center_hits": sum(score_point("[500,500]", region(r), r["bbox"])[1] for r in rows),
    "base_repeated": sum(
        r["res"]["base"]["raw"] == old[r["id"]]["res"]["text"]["raw"] for r in rows
    ),
    "base_same_hit": sum(
        r["res"]["base"]["hit"] == old[r["id"]]["res"]["text"]["hit"] for r in rows
    ),
    "elapsed": sum(
        max(r["elapsed"] for r in rows if r.get("resume_offset", 0) == offset)
        for offset in {r.get("resume_offset", 0) for r in rows}
    ),
    "peak_gib": max(r["peak_gib"] for r in rows),
}
for field in ["ui_type", "lang"]:
    info[field] = {
        v: calc([r for r in rows if r[field] == v])
        for v in sorted({r[field] for r in rows})
    }
(root / "ablation_stats.json").write_text(json.dumps(info, indent=2), encoding="utf8")
names = {
    "base": "原配置",
    "no_tts": "关闭 TTS 模板",
    "explicit": "明确坐标定义",
    "s16": "切片上限 16",
    "s25": "切片上限 25",
    "crop": "已知区域放大",
}
body = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>MiniCPM-o 5.5 · 消融实验</title>
<style>body{max-width:1150px;margin:auto;padding:24px;font:16px/1.7 system-ui;color:#152941}h2{color:#006857}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;border-bottom:1px solid #ddd}td:first-child,th:first-child{text-align:left}tr:last-child{background:#fff3dd}summary{cursor:pointer}details{padding:.6em;border-bottom:1px solid #ddd}select{padding:8px;font:inherit}svg{width:100%}header{background:#fff;position:sticky;top:0;padding:10px}</style><h1>MiniCPM-o 5.5 · 专业软件点击定位</h1>"""
body += f"<p>ScreenSpot-Pro · {len(rows)} 张配对截图 · 文字指令 · H200 BF16 · 每项只改一个因素。增减均与本轮原配置比较。最后一项使用标注选区，仅作诊断。</p><table><tr><th>条件<th>命中<th>准确率<th>新增 / 丢失<th>合法点<th>平均切片<th>平均视觉 token<th>中位秒数"
for k, s in info["all"].items():
    body += f"""<tr><td>{names[k]}<td>{s["hits"]}<td>{s["acc"]:.1%}<td>+{s["gained"]} / −{s["lost"]}<td>{s["valid"]}<td>{s["mean_slices"]:.1f}<td>{s["mean_tokens"]:.0f}<td>{s["median_sec"]:.2f}"""
body += (
    f"""</table><p>随机裁剪包含完整标注框，宽高各约为原图的三分之一，再放大三倍。猜裁剪中心命中 {info["center_hits"]} 次。最终坐标统一映射回原图。可部署方案没有标注框可用。</p>
<h2>逐例比较</h2><header><select id="arm" onchange="render()">"""
    + "".join(
        f'<option value="{k}">{v}</option>' for k, v in names.items() if k != "base"
    )
    + """</select>　绿框为标注，蓝圈为基线，红圈为所选条件，虚线为裁剪范围。优先展示命中状态改变的样本。</header><main></main>
<script>const rows="""
    + json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    + """;
function render(){
 const arm=document.querySelector('#arm').value,main=document.querySelector('main');main.replaceChildren();
 const changed=r=>Number(r.res[arm].hit)-Number(r.res.base.hit);
 for(const r of [...rows].sort((a,b)=>changed(b)-changed(a))){
 const p=r.res[arm],b=r.res.base,[w,h]=r.img_size;
 const d=document.createElement('details'),s=document.createElement('summary');
 s.textContent=r.query+'　'+(b.hit?'✓':'×')+b.raw+' → '+(p.hit?'✓':'×')+p.raw+'　'+r.id;
 d.append(s);main.append(d);
 d.ontoggle=()=>{if(!d.open||d.children.length>1)return;
 const rect=([x,y,u,v],dash)=>'<rect x="'+x+'" y="'+y+'" width="'+(u-x)+'" height="'+(v-y)+'" fill="none" stroke="'+(dash?'#ffad00':'#00ce83')+'" stroke-width="3" stroke-dasharray="'+(dash?'10 6':'none')+'"/>';
 const dot=(q,c,t)=>q.xy?'<circle cx="'+q.xy[0]+'" cy="'+q.xy[1]+'" r="'+t+'" stroke="'+c+'" stroke-width="4" fill="none"/>':'';
 d.insertAdjacentHTML('beforeend','<svg viewBox="0 0 '+w+' '+h+'"><image href="screens/'+r.id+'.jpg" width="'+w+'" height="'+h+'" preserveAspectRatio="none"/>'+rect(r.bbox,false)+(arm==='crop'?rect(p.rect,true):'')+dot(b,'#207aff',16)+dot(p,'#fd4231',9)+'</svg>');}
 }}
render()</script>"""
)
(root / "ablation.html").write_text(body, encoding="utf8")
