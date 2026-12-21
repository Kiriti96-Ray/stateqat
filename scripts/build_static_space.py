"""Build a zero-cost, self-contained Static Hugging Face Space (index.html + assets)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    results = json.loads((root / "docs" / "assets" / "experiment_results.json").read_text(encoding="utf-8"))
    out = root / "outputs" / "hf_static_space"
    if out.exists():
        shutil.rmtree(out)
    (out / "assets").mkdir(parents=True, exist_ok=True)

    for fname in (
        "hero_banner.png",
        "state_drift_race.gif",
        "memory_packing_demo.gif",
        "contraction_trap.gif",
        "retrieval_ablation.png",
        "memory_accuracy_pareto.png",
        "state_drift_curves.png",
        "memory_budget_scaling.png",
    ):
        src = root / "docs" / "assets" / fname
        if src.exists():
            shutil.copy2(src, out / "assets" / fname)

    space_readme = """---
title: StateQAT Lab
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
---
"""
    (out / "README.md").write_text(space_readme, encoding="utf-8")

    embedded_json = json.dumps(results)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>StateQAT Interactive Lab</title>
<style>
  :root {{
    --bg: #0b1220;
    --panel: #152033;
    --panel2: #0f172a;
    --edge: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #34d399;
    --blue: #38bdf8;
    --purple: #a78bfa;
    --warn: #f59e0b;
    --bad: #fb7185;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 20px; }}
  .hero img {{ width: 100%; border-radius: 14px; border: 1px solid var(--edge); display: block; }}
  .links {{ display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; margin: 14px 0 22px; }}
  .links a {{
    text-decoration: none; color: var(--text); background: var(--panel);
    border: 1px solid var(--edge); padding: 7px 14px; border-radius: 999px; font-size: 13px;
  }}
  .links a:hover {{ border-color: var(--accent); color: var(--accent); }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }}
  .tab {{
    cursor: pointer; background: var(--panel); color: var(--muted);
    border: 1px solid var(--edge); padding: 10px 18px; border-radius: 10px; font-weight: 600;
  }}
  .tab.active {{ background: #064e3b; color: #6ee7b7; border-color: var(--accent); }}
  .card {{
    background: var(--panel); border: 1px solid var(--edge);
    border-radius: 14px; padding: 20px; margin-bottom: 16px;
  }}
  .hidden {{ display: none; }}
  .controls {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 16px; }}
  label {{ display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; font-weight: 600; }}
  select, input[type=range] {{ width: 100%; }}
  select {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--edge);
    padding: 8px 10px; border-radius: 8px; font-size: 13px;
  }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .stat {{
    background: var(--panel2); border: 1px solid var(--edge); border-radius: 10px; padding: 12px 14px;
  }}
  .stat .v {{ font-size: 20px; font-weight: 700; color: var(--accent); }}
  .stat .k {{ font-size: 12px; color: var(--muted); }}
  svg {{ width: 100%; height: auto; background: var(--panel2); border-radius: 10px; border: 1px solid var(--edge); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #243045; text-align: center; }}
  th {{ color: var(--muted); font-weight: 600; background: var(--panel2); }}
  td:first-child, th:first-child {{ text-align: left; }}
  tr.hl td {{ background: rgba(52,211,153,0.08); font-weight: 600; }}
  .bits-grid {{ display: grid; grid-template-columns: repeat(8, 1fr); gap: 6px; max-width: 440px; margin: 12px 0; }}
  .cell {{ height: 34px; border-radius: 6px; border: 1px solid #263449; background: var(--panel2); }}
  .gif-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
  .gif-grid img {{ width: 100%; border-radius: 10px; border: 1px solid var(--edge); }}
  .checks {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; font-size: 12.5px; }}
  .checks label {{ display: inline-flex; align-items: center; gap: 6px; margin: 0; color: var(--text); cursor: pointer; }}
  .scroll {{ overflow-x: auto; }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin: 22px 0 10px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero"><img src="assets/hero_banner.png" alt="StateQAT Banner" /></div>
  <div class="links">
    <a href="https://github.com/Kiriti96-Ray/stateqat" target="_blank">GitHub Repository</a>
    <a href="https://huggingface.co/Kiriti-Ray/stateqat-minihybrid-int4" target="_blank">HF Model: stateqat-minihybrid-int4</a>
    <a href="https://github.com/Kiriti96-Ray/stateqat/blob/main/docs/RESEARCH_DESIGN.md" target="_blank">Research Design Doc</a>
  </div>

  <div class="tabs">
    <button class="tab active" data-tab="budget">Dual-Memory Budget Explorer</button>
    <button class="tab" data-tab="drift">Measured Drift &amp; Ablation Lab</button>
    <button class="tab" data-tab="pack">Bit-Packing Visualizer</button>
    <button class="tab" data-tab="gallery">Animated GIF Gallery</button>
  </div>

  <section id="tab-budget" class="card">
    <h2 style="margin-top:0">Dual-Memory Budget Explorer (KV Cache + Recurrent State)</h2>
    <div class="controls">
      <div><label>Model Preset</label>
        <select id="preset">
          <option value="qwen3_5_9b_like" selected>Qwen3.5-9B-like (32L 3:1 Hybrid)</option>
          <option value="qwen3_5_27b_like">Qwen3.5-27B-like (64L 3:1 Hybrid)</option>
          <option value="mini_hybrid_demo">MiniHybrid-Demo (4L 3:1)</option>
        </select>
      </div>
      <div><label>Budget: <span id="budgetVal">4.0</span> GiB</label><input id="budget" type="range" min="0.5" max="32" step="0.5" value="4" /></div>
      <div><label>Batch Size: <span id="batchVal">8</span></label><input id="batch" type="range" min="1" max="64" step="1" value="8" /></div>
      <div><label>Context: <span id="ctxVal">32</span>K tokens</label><input id="ctx" type="range" min="4" max="256" step="4" value="32" /></div>
    </div>
    <div class="stats" id="budgetStats"></div>
    <svg id="budgetSvg" viewBox="0 0 880 320"></svg>
  </section>

  <section id="tab-drift" class="card hidden">
    <h2 style="margin-top:0">Measured L=64 Extrapolation Drift Curves (Log Scale)</h2>
    <div class="checks" id="curveChecks"></div>
    <svg id="driftSvg" viewBox="0 0 880 320"></svg>
    <h3>Full Measured Ablation Table (4L Gated DeltaNet, MQAR + Streaming Key Overwrites)</h3>
    <div class="scroll"><table id="resultsTable"></table></div>
  </section>

  <section id="tab-pack" class="card hidden">
    <h2 style="margin-top:0">True <code>uint8</code> Recurrent-State Bit-Packing Inspector</h2>
    <div class="controls" style="max-width:420px">
      <div><label>Select Measured Configuration</label><select id="packSelect"></select></div>
    </div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:20px;align-items:center">
      <div>
        <div style="font-size:13px;color:var(--muted)">32-Bit FP32 Budget Grid (each cell = 1 bit/elem)</div>
        <div class="bits-grid" id="bitsGrid"></div>
        <div id="bitsLegend" style="font-size:12.5px;color:var(--muted)"></div>
      </div>
      <div class="stats" id="packStats" style="grid-template-columns:1fr 1fr"></div>
    </div>
  </section>

  <section id="tab-gallery" class="card hidden">
    <h2 style="margin-top:0">Research Animations &amp; Figures</h2>
    <div class="gif-grid">
      <div><img src="assets/state_drift_race.gif" alt="Drift Race" /><p style="font-size:12.5px;color:var(--muted)">Animated L=64 recurrent state drift race (log scale).</p></div>
      <div><img src="assets/contraction_trap.gif" alt="Contraction Trap" /><p style="font-size:12.5px;color:var(--muted)">The Recurrent Contraction Trap (clip_scale &lt; 1.0).</p></div>
      <div><img src="assets/memory_packing_demo.gif" alt="Packing Demo" /><p style="font-size:12.5px;color:var(--muted)">True uint8 bit-packing footprint vs L=64 recall.</p></div>
      <div><img src="assets/memory_accuracy_pareto.png" alt="Pareto" /><p style="font-size:12.5px;color:var(--muted)">Effective state bits vs L=64 accuracy Pareto frontier.</p></div>
    </div>
  </section>

  <footer>StateQAT • Apache-2.0 • Static Hugging Face Space (zero server latency) • Built from verified outputs/experiment_results.json</footer>
</div>

<script>
const RESULTS = {embedded_json};

const PRESETS = {{
  mini_hybrid_demo: {{ name: "MiniHybrid-Demo (4L)", nFull: 1, nKV: 2, dKV: 32, nLin: 3, nV: 4, dK: 32, dV: 32 }},
  qwen3_5_9b_like:  {{ name: "Qwen3.5-9B-like (32L)", nFull: 8, nKV: 4, dKV: 256, nLin: 24, nV: 32, dK: 128, dV: 128 }},
  qwen3_5_27b_like: {{ name: "Qwen3.5-27B-like (64L)", nFull: 16, nKV: 4, dKV: 256, nLin: 48, nV: 48, dK: 128, dV: 128 }},
}};
const KV_DIST = {{16:0, 8:0.005, 4:0.035, 3:0.14, 2:0.65}};
const ST_DIST = {{
  "16_none":0, "8_rtn":0.012, "4_rtn":0.95, "4_error_feedback":0.18, "4_stateqat":0.09,
  "3_rtn":1.85, "3_error_feedback":0.42, "3_stateqat":0.24, "2_rtn":3.4, "2_error_feedback":1.1, "2_stateqat":0.58
}};

function kvBytes(p, b, L, bits) {{
  const n = b * L * p.nFull * 2 * p.nKV * p.dKV;
  if (bits >= 16) return n * 2;
  return Math.ceil(n * bits / 8) + Math.ceil(n / 32) * 2;
}}
function stBytes(p, b, bits, mode) {{
  const n = b * p.nLin * p.nV * p.dK * p.dV;
  if (bits >= 16 || mode === "none") return n * 4;
  const data = Math.ceil(n * bits / 8);
  const scales = b * p.nLin * p.nV * p.dK * 2;
  const extra = mode === "error_feedback" ? n * 2 : 0;
  return data + scales + extra;
}}

function updateBudget() {{
  const pk = document.getElementById("preset").value;
  const p = PRESETS[pk];
  const bg = parseFloat(document.getElementById("budget").value);
  const b = parseInt(document.getElementById("batch").value, 10);
  const ck = parseInt(document.getElementById("ctx").value, 10);
  document.getElementById("budgetVal").textContent = bg.toFixed(1);
  document.getElementById("batchVal").textContent = b;
  document.getElementById("ctxVal").textContent = ck;

  const budgetB = bg * 1024**3;
  const L = ck * 1024;
  const bf16 = kvBytes(p, b, L, 16) + stBytes(p, b, 16, "none");
  let best = null;
  for (const kb of [16,8,4,3,2]) {{
    const kvb = kvBytes(p, b, L, kb);
    for (const [key, sd] of Object.entries(ST_DIST)) {{
      const [sbStr, mode] = key.split(/_(.+)/);
      const sb = parseInt(sbStr, 10);
      const stb = stBytes(p, b, sb, mode);
      const tot = kvb + stb;
      if (tot <= budgetB) {{
        const d = KV_DIST[kb] + sd;
        if (!best || d < best.d || (d === best.d && tot < best.tot)) {{
          best = {{ kb, sb, mode, kvb, stb, tot, d }};
        }}
      }}
    }}
  }}
  const stats = document.getElementById("budgetStats");
  if (!best) {{
    stats.innerHTML = `<div class="stat" style="grid-column:1/-1"><div class="v" style="color:var(--bad)">Budget Too Tight</div><div class="k">Increase GiB budget or reduce batch/context.</div></div>`;
  }} else {{
    stats.innerHTML = `
      <div class="stat"><div class="v">INT${{best.kb}} / INT${{best.sb}}</div><div class="k">Optimal KV / State (${{best.mode}})</div></div>
      <div class="stat"><div class="v">${{(best.tot/(1024**2)).toFixed(0)}} MiB</div><div class="k">Total Used (${{(bf16/best.tot).toFixed(2)}}x vs BF16/FP32)</div></div>
      <div class="stat"><div class="v">${{(best.stb/(1024**2)).toFixed(0)}} MiB</div><div class="k">Fixed Recurrent State (batch=${{b}})</div></div>
      <div class="stat"><div class="v">${{best.d.toFixed(3)}}</div><div class="k">Prior Excess NLL (nats)</div></div>`;
  }}

  // Draw SVG chart
  const lens = [4,8,16,32,64,128,256];
  const sBF = lens.map(k => (kvBytes(p,b,k*1024,16)+stBytes(p,b,16,"none"))/(1024**3));
  const sEF = lens.map(k => (kvBytes(p,b,k*1024,4)+stBytes(p,b,4,"error_feedback"))/(1024**3));
  const sSQ = lens.map(k => (kvBytes(p,b,k*1024,4)+stBytes(p,b,4,"stateqat"))/(1024**3));
  const maxY = Math.max(...sBF, bg * 1.15, 0.5);
  const W=880, H=320, pl=62, pr=24, pt=24, pb=42;
  const xPos = i => pl + (i/(lens.length-1))*(W-pl-pr);
  const yPos = v => H - pb - (v/maxY)*(H-pt-pb);
  const line = (arr, col, dash="") => `<polyline fill="none" stroke="${{col}}" stroke-width="2.6" ${{dash}} points="${{arr.map((v,i)=>`${{xPos(i)}},${{yPos(v)}}`).join(" ")}}" />` + arr.map((v,i)=>`<circle cx="${{xPos(i)}}" cy="${{yPos(v)}}" r="4" fill="${{col}}" />`).join("");
  let svg = "";
  for (let i=0;i<=4;i++) {{
    const gv = (maxY*i/4); const y = yPos(gv);
    svg += `<line x1="${{pl}}" y1="${{y}}" x2="${{W-pr}}" y2="${{y}}" stroke="#263449" stroke-dasharray="4 4"/>` +
           `<text x="${{pl-8}}" y="${{y+4}}" fill="#94a3b8" font-size="11" text-anchor="end">${{gv.toFixed(1)}}G</text>`;
  }}
  lens.forEach((k,i) => {{ svg += `<text x="${{xPos(i)}}" y="${{H-16}}" fill="#cbd5e1" font-size="11" text-anchor="middle">${{k}}K</text>`; }});
  svg += `<line x1="${{pl}}" y1="${{yPos(bg)}}" x2="${{W-pr}}" y2="${{yPos(bg)}}" stroke="#fb7185" stroke-width="1.8" stroke-dasharray="6 4"/>`;
  svg += `<text x="${{W-pr-4}}" y="${{yPos(bg)-6}}" fill="#fb7185" font-size="11" text-anchor="end">Budget ${{bg.toFixed(1)}} GiB</text>`;
  svg += line(sBF, "#94a3b8") + line(sEF, "#facc15") + line(sSQ, "#34d399");
  svg += `<text x="${{pl+10}}" y="20" fill="#94a3b8" font-size="11">● BF16 KV + FP32 State</text><text x="${{pl+180}}" y="20" fill="#facc15" font-size="11">● INT4 KV + ErrorFB</text><text x="${{pl+330}}" y="20" fill="#34d399" font-size="11">● INT4 KV + StateQAT</text>`;
  document.getElementById("budgetSvg").innerHTML = svg;
}}

const PALETTE = {{
  "INT2 RTN": ["#f43f5e", true],
  "INT2 StateQAT(g+L)": ["#a3e635", false],
  "INT3 RTN": ["#e879f9", true],
  "INT3 StateQAT(g+L)": ["#38bdf8", false],
  "MXFP4 RTN": ["#fb923c", true],
  "MXFP4 StateQAT(g+L)": ["#2dd4bf", false],
  "INT4 RTN": ["#f87171", true],
  "INT4 StateQAT(g+L)": ["#34d399", false],
  "INT4 ErrorFB": ["#facc15", true],
  "INT4 LRB(r=2)": ["#a78bfa", true],
}};
const selectedCurves = new Set(["INT2 RTN","INT2 StateQAT(g+L)","INT3 RTN","INT3 StateQAT(g+L)","INT4 RTN","INT4 StateQAT(g+L)","INT4 ErrorFB"]);

function renderDriftLab() {{
  const checks = document.getElementById("curveChecks");
  checks.innerHTML = Object.entries(PALETTE).map(([lbl, [col]]) =>
    `<label><input type="checkbox" data-lbl="${{lbl}}" ${{selectedCurves.has(lbl)?"checked":""}} /><span style="color:${{col}}">■</span> ${{lbl}}</label>`
  ).join("");
  checks.querySelectorAll("input").forEach(inp => {{
    inp.addEventListener("change", () => {{
      const l = inp.dataset.lbl;
      if (inp.checked) selectedCurves.add(l); else selectedCurves.delete(l);
      drawDriftSvg();
    }});
  }});
  drawDriftSvg();

  const rows = RESULTS.comparisons;
  let html = `<thead><tr><th>Method</th><th>Eff. Bits</th><th>L=28 Recall</th><th>L=28 OW</th><th>L=64 Extrap</th><th>L=64 ExNLL</th><th>L=64 Drift</th></tr></thead><tbody>`;
  for (const r of rows) {{
    const cls = r.label.includes("StateQAT") ? " class=\"hl\"" : "";
    html += `<tr${{cls}}><td>${{r.label}}</td><td>${{r.memory.effective_bits.toFixed(2)}}</td><td>${{(r.accuracy*100).toFixed(1)}}%</td><td>${{(r.overwrite_accuracy*100).toFixed(1)}}%</td><td>${{(r.extrap_l64.accuracy*100).toFixed(1)}}%</td><td>${{(r.extrap_l64.excess_nll>=0?"+":"")+r.extrap_l64.excess_nll.toFixed(3)}}</td><td>${{r.extrap_l64.final_state_rel_mse.toFixed(4)}}</td></tr>`;
  }}
  document.getElementById("resultsTable").innerHTML = html + "</tbody>";
}}

function drawDriftSvg() {{
  const W=880, H=320, pl=64, pr=24, pt=22, pb=42;
  const minLog=-3.2, maxLog=2.6;
  const xPos = t => pl + (t/63)*(W-pl-pr);
  const yPos = v => H - pb - ((Math.log10(Math.max(v,1e-3))-minLog)/(maxLog-minLog))*(H-pt-pb);
  let svg = "";
  for (const exp of [-3,-2,-1,0,1,2]) {{
    const y = yPos(10**exp);
    svg += `<line x1="${{pl}}" y1="${{y}}" x2="${{W-pr}}" y2="${{y}}" stroke="#263449" stroke-dasharray="4 4"/>` +
           `<text x="${{pl-8}}" y="${{y+4}}" fill="#94a3b8" font-size="11" text-anchor="end">10^${{exp}}</text>`;
  }}
  for (const t of [0,10,20,30,40,50,63]) {{
    svg += `<text x="${{xPos(t)}}" y="${{H-16}}" fill="#cbd5e1" font-size="11" text-anchor="middle">t=${{t}}</text>`;
  }}
  for (const r of RESULTS.comparisons) {{
    if (!selectedCurves.has(r.label) || !PALETTE[r.label]) continue;
    const [col, dashed] = PALETTE[r.label];
    const xs = r.extrap_l64.drift_steps, ys = r.extrap_l64.state_rel_mse_curve;
    const pts = xs.map((t,i) => `${{xPos(t)}},${{yPos(ys[i])}}`).join(" ");
    svg += `<polyline fill="none" stroke="${{col}}" stroke-width="${{dashed?2:2.6}}" ${{dashed?'stroke-dasharray="6 4"':""}} points="${{pts}}"/>`;
    xs.forEach((t,i) => {{ svg += `<circle cx="${{xPos(t)}}" cy="${{yPos(ys[i])}}" r="3.4" fill="${{col}}"/>`; }});
  }}
  document.getElementById("driftSvg").innerHTML = svg;
}}

function renderPackTab() {{
  const sel = document.getElementById("packSelect");
  const keep = ["FP32 Teacher","INT4 ErrorFB","INT4 LRB(r=2)","NVFP4 RTN","INT4 StateQAT(g+L)","MXFP4 StateQAT(g+L)","INT3 StateQAT(g+L)","INT2 StateQAT(g+L)"];
  sel.innerHTML = keep.map(l => `<option value="${{l}}" ${{l==="INT4 StateQAT(g+L)"?"selected":""}}>${{l}}</option>`).join("");
  const draw = () => {{
    const r = RESULTS.comparisons.find(x => x.label === sel.value);
    const eff = r.memory.effective_bits;
    const dataB = r.label.includes("FP32") ? 32 : (r.config.bits || 4);
    const extraB = r.label.includes("ErrorFB") ? 16 : (r.label.includes("LRB") ? 3 : 0);
    const scaleB = Math.max(0, eff - dataB - extraB);
    const nData = Math.round(dataB), nExtra = Math.round(extraB), nScale = scaleB > 0 ? 1 : 0;
    let g = "";
    for (let i=0;i<32;i++) {{
      let bg = "#0f172a";
      if (i < nData) bg = "#34d399";
      else if (i < nData + nExtra) bg = "#fb7185";
      else if (i < nData + nExtra + nScale) bg = "#e2e8f0";
      g += `<div class="cell" style="background:${{bg}}"></div>`;
    }}
    document.getElementById("bitsGrid").innerHTML = g;
    document.getElementById("bitsLegend").innerHTML = `<span style="color:#34d399">■</span> Data: ${{dataB.toFixed(1)}}b &nbsp; <span style="color:#e2e8f0">■</span> Scales: ${{scaleB.toFixed(2)}}b &nbsp; <span style="color:#fb7185">■</span> Sidecar: ${{extraB.toFixed(1)}}b`;
    document.getElementById("packStats").innerHTML = `
      <div class="stat"><div class="v">${{eff.toFixed(2)}}b</div><div class="k">Effective Bits / Elem</div></div>
      <div class="stat"><div class="v">${{r.memory.compression_vs_fp32.toFixed(1)}}x</div><div class="k">Smaller vs FP32</div></div>
      <div class="stat"><div class="v">${{(r.extrap_l64.accuracy*100).toFixed(1)}}%</div><div class="k">L=64 Extrap Recall</div></div>
      <div class="stat"><div class="v">${{r.extrap_l64.final_state_rel_mse.toFixed(4)}}</div><div class="k">L=64 Rel-MSE Drift</div></div>`;
  }};
  sel.addEventListener("change", draw);
  draw();
}}

document.querySelectorAll(".tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll("section.card").forEach(s => s.classList.add("hidden"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.remove("hidden");
  }});
}});
["preset","budget","batch","ctx"].forEach(id => document.getElementById(id).addEventListener("input", updateBudget));
updateBudget();
renderDriftLab();
renderPackTab();
</script>
</body>
</html>
"""
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"Built static HF Space at {out}")


if __name__ == "__main__":
    main()
