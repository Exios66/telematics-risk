/* Case-study charts: vanilla SVG, theme tokens from CSS custom properties.
   Every chart has a hover layer and a table view; colours are read from CSS so the
   light/dark switch restyles charts without re-rendering data. */
(function () {
  "use strict";
  const D = window.CASE_DATA;
  const NS = "http://www.w3.org/2000/svg";
  const fmt = (v, d = 2) => (v == null || isNaN(v) ? "–" : Number(v).toFixed(d));
  const pct = (v, d = 0) => (v == null ? "–" : (100 * v).toFixed(d) + "%");
  const label = (f) => (D.labels[f] || f);

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, s, cls, anchor) {
    const t = el("text", { x, y, class: cls || "tick", "text-anchor": anchor || "start" }, parent);
    t.textContent = s;
    return t;
  }
  function linear(d0, d1, r0, r1) {
    const f = (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
    f.inv = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0);
    return f;
  }
  function logScale(d0, d1, r0, r1) {
    const a = Math.log(d0), b = Math.log(d1);
    const f = (v) => r0 + ((Math.log(Math.max(v, d0 * 1e-3)) - a) / (b - a)) * (r1 - r0);
    return f;
  }
  function niceTicks(lo, hi, n) {
    const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n)));
    const err = ((hi - lo) / n) / step;
    const m = err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1;
    const s = m * step, out = [];
    for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-9; v += s) out.push(+v.toFixed(10));
    return out;
  }
  function logTicks(lo, hi) {
    const out = [], mults = Math.log10(hi / lo) > 2.2 ? [1] : Math.log10(hi / lo) > 1.2 ? [1, 3] : [1, 2, 5];
    for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
      for (const m of mults) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
    return out;
  }
  const narrowHost = (host) => host.getBoundingClientRect().width < 560;
  const short = (v) => (v >= 1 ? +v.toFixed(2) + "" : +v.toPrecision(2) + "");

  /* ---------- frame: svg with plot area, gridlines and axes ---------- */
  function frame(host, opts) {
    const W0 = opts.width || 720, H0 = opts.height || 360;
    const W = Math.max(260, Math.round(host.getBoundingClientRect().width) || W0);
    const H = opts.fixedH || W >= W0 ? H0 : Math.round(Math.max(opts.minH || 220, H0 * Math.min(1, (W / W0) * 1.35)));
    const m = Object.assign({ t: 12, r: 16, b: 44, l: 56 }, opts.margin || {});
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
                            "aria-label": opts.aria || "" }, host);
    const g = el("g", {}, svg);
    const px = [m.l, W - m.r], py = [H - m.b, m.t];
    const x = opts.xlog ? logScale(opts.x[0], opts.x[1], px[0], px[1]) : linear(opts.x[0], opts.x[1], px[0], px[1]);
    const y = opts.ylog ? logScale(opts.y[0], opts.y[1], py[0], py[1]) : linear(opts.y[0], opts.y[1], py[0], py[1]);
    const grid = el("g", {}, g);
    const yt = opts.yticks || (opts.ylog ? logTicks(opts.y[0], opts.y[1]) : niceTicks(opts.y[0], opts.y[1], 5));
    for (const v of yt) {
      el("line", { x1: px[0], x2: px[1], y1: y(v), y2: y(v), class: "grid" }, grid);
      text(grid, px[0] - 8, y(v) + 4, opts.yfmt ? opts.yfmt(v) : short(v), "tick", "end");
    }
    if (opts.xticks) for (const [v, s] of opts.xticks) text(grid, x(v), py[0] + 18, s, "tick", "middle");
    el("line", { x1: px[0], x2: px[1], y1: py[0], y2: py[0], class: "axis" }, grid);
    if (opts.xlabel) text(g, (px[0] + px[1]) / 2, H - 6, opts.xlabel, "axis-label", "middle");
    if (opts.ylabel) {
      const t = text(g, 0, 0, opts.ylabel, "axis-label", "middle");
      t.setAttribute("transform", `translate(12 ${(py[0] + py[1]) / 2}) rotate(-90)`);
    }
    return { svg, g, x, y, px, py, W, H };
  }

  /* ---------- tooltip ---------- */
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.setAttribute("role", "status");
  document.body.appendChild(tip);
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.style.display = "block";
    const r = tip.getBoundingClientRect();
    let x = evt.clientX + 14, y = evt.clientY + 14;
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hideTip() { tip.style.display = "none"; }
  function hoverTarget(parent, attrs, html) {
    const t = el(attrs.tag || "rect", Object.assign({ class: "hit", tabindex: 0 }, attrs), parent);
    t.removeAttribute("tag");
    t.addEventListener("mousemove", (e) => showTip(e, html()));
    t.addEventListener("mouseleave", hideTip);
    t.addEventListener("focus", () => { const b = t.getBoundingClientRect();
      showTip({ clientX: b.right, clientY: b.top }, html()); });
    t.addEventListener("blur", hideTip);
    return t;
  }

  /* ---------- table view ---------- */
  function table(host, head, rows, caption) {
    const det = document.createElement("details");
    det.className = "table-view";
    det.innerHTML = `<summary>Table view${caption ? ": " + caption : ""}</summary>`;
    const tbl = document.createElement("table");
    tbl.innerHTML = "<thead><tr>" + head.map((h) => `<th>${h}</th>`).join("") + "</tr></thead><tbody>" +
      rows.map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody>";
    /* the box that scrolls is a labelled, focusable region, so keyboards can scroll it too */
    const box = document.createElement("div");
    box.className = "table-scroll";
    box.tabIndex = 0;
    box.setAttribute("role", "region");
    const title = host.closest("figure")?.querySelector("figcaption b")?.textContent;
    box.setAttribute("aria-label", [title || "Chart", caption || "data table"].join(": "));
    box.appendChild(tbl);
    det.appendChild(box);
    host.appendChild(det);
  }
  function legend(host, items) {
    const div = document.createElement("div");
    div.className = "legend";
    div.innerHTML = items.map(([cls, s, kind]) =>
      `<span><i class="key ${kind || "line"} ${cls}"></i>${s}</span>`).join("");
    host.appendChild(div);
  }
  function line(g, pts, cls) {
    return el("path", { d: "M" + pts.map((p) => p.join(",")).join("L"), class: "line " + cls }, g);
  }
  function dot(g, x, y, cls, r) { return el("circle", { cx: x, cy: y, r: r || 4.5, class: "dot " + cls }, g); }
  function crosshair(f, xs, fn) {
    /* nearest-x crosshair over the whole plot area */
    const v = el("line", { y1: f.py[1], y2: f.py[0], class: "crosshair" }, f.g);
    v.style.display = "none";
    const r = el("rect", { x: f.px[0], y: f.py[1], width: f.px[1] - f.px[0], height: f.py[0] - f.py[1], class: "hit" }, f.svg);
    r.addEventListener("mousemove", (e) => {
      const pt = f.svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      const loc = pt.matrixTransform(f.svg.getScreenCTM().inverse());
      let best = 0;
      xs.forEach((xv, i) => { if (Math.abs(f.x(xv) - loc.x) < Math.abs(f.x(xs[best]) - loc.x)) best = i; });
      v.setAttribute("x1", f.x(xs[best])); v.setAttribute("x2", f.x(xs[best])); v.style.display = "";
      showTip(e, fn(best));
    });
    r.addEventListener("mouseleave", () => { v.style.display = "none"; hideTip(); });
  }

  /* ================= Chart 1: frequency by telematics band ================= */
  function chart1(host) {
    const c = D.chart1;
    const panels = [["annual_miles", "Annual miles (device)"], ["harsh_brake", "Harsh brakes per 1,000 mi"],
                    ["rush_hour_share", "Share of driving in rush hour"]];
    const ymax = Math.max(...panels.flatMap(([k]) => c[k].hi)) * 1.05;
    const wrap = document.createElement("div"); wrap.className = "multiples"; host.appendChild(wrap);
    panels.forEach(([k, xl], pi) => {
      const p = c[k], n = p.bands.length, cell = document.createElement("div");
      wrap.appendChild(cell);
      const f = frame(cell, { width: 340, height: 280, fixedH: true, x: [-0.5, n - 0.5], y: [0, ymax],
        margin: { l: pi === 0 ? 62 : 40, b: 58 }, ylabel: pi === 0 ? "Claims per policy-year" : "",
        xlabel: xl, yfmt: (v) => v.toFixed(2), aria: `Claim frequency by ${xl}` });
      const bw = (f.x(1) - f.x(0)) * 0.72;
      const crowded = Math.max(...p.bands.map((b) => String(b).length)) * 6.4 > (f.x(1) - f.x(0)) - 4;
      p.bands.forEach((b, i) => {
        const x0 = f.x(i) - bw / 2, y0 = f.y(p.freq[i]);
        el("path", { d: roundedTop(x0, y0, bw, f.py[0] - y0, 3), class: "bar s1" }, f.g);
        el("line", { x1: f.x(i), x2: f.x(i), y1: f.y(p.lo[i]), y2: f.y(p.hi[i]), class: "whisker" }, f.g);
        const t = text(f.g, f.x(i) + (crowded ? 3 : 0), f.py[0] + 14, b, "tick small", crowded ? "end" : "middle");
        if (crowded) t.setAttribute("transform", `rotate(-40 ${f.x(i) + 3} ${f.py[0] + 14})`);
        hoverTarget(f.g, { x: f.x(i) - bw / 2 - 2, y: f.py[1], width: bw + 4, height: f.py[0] - f.py[1] }, () =>
          `<b>${xl}: ${b}</b><br>${fmt(p.freq[i], 3)} claims / policy-year<br>95% interval ${fmt(p.lo[i], 3)}–${fmt(p.hi[i], 3)}<br>${pct(p.share[i], 1)} of drivers · ${p.claims[i].toLocaleString()} claims`);
      });
      el("line", { x1: f.px[0], x2: f.px[1], y1: f.y(c.portfolio_freq), y2: f.y(c.portfolio_freq), class: "ref" }, f.g);
      if (pi === 2) text(f.g, f.px[1], f.y(c.portfolio_freq) - 6, "portfolio average", "tick small", "end");
    });
    table(host, ["Feature", "Band", "Drivers", "Claims", "Frequency", "95% interval"],
      panels.flatMap(([k, xl]) => c[k].bands.map((b, i) => [xl, b, c[k].policies[i].toLocaleString(),
        c[k].claims[i], fmt(c[k].freq[i], 3), `${fmt(c[k].lo[i], 3)}–${fmt(c[k].hi[i], 3)}`])));
  }
  function roundedTop(x, y, w, h, r) {
    r = Math.min(r, w / 2, h);
    return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
  }

  /* ================= Chart 2: Lorenz curves ================= */
  function chart2(host) {
    const ms = D.chart2.models, cls = ["s1", "s2", "s3"];
    legend(host, ms.map((m, i) => [cls[i], `${m.label} · Gini ${fmt(m.gini)}`]));
    const f = frame(host, { width: 720, height: 420, x: [0, 1], y: [0, 1], ylabel: "Share of claims", margin: { l: 60 }, minH: 320,
      xlabel: "Share of exposure, safest drivers first", yfmt: (v) => pct(v),
      xticks: [0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => [v, pct(v)]), aria: "Lorenz curves" });
    el("path", { d: `M${f.x(0)},${f.y(0)}L${f.x(1)},${f.y(1)}`, class: "ref" }, f.g);
    text(f.g, f.x(0.6), f.y(0.64), "random order", "tick small", "start");
    const lab = [0.3, 0.2, 0.1];
    ms.forEach((m, i) => {
      line(f.g, m.x.map((xv, j) => [f.x(xv), f.y(m.y[j])]), cls[i]);
      const j = Math.max(0, m.y.findIndex((v) => v >= lab[i]));
      if (f.W >= 560) text(f.g, f.x(m.x[j]) + 8, f.y(m.y[j]) + 4, `Gini ${fmt(m.gini)}`, "direct halo", "start");
    });
    crosshair(f, ms[0].x, (j) => `<b>Safest ${pct(ms[0].x[j])} of exposure</b><br>` +
      ms.map((m, i) => `<i class="key line ${cls[i]}"></i>${m.label}: ${pct(m.y[j], 1)} of claims`).join("<br>"));
    table(host, ["Safest share of exposure", ...ms.map((m) => m.label)],
      [0.1, 0.25, 0.5, 0.75, 0.9].map((q) => { const j = Math.round(q * (ms[0].x.length - 1));
        return [pct(ms[0].x[j]), ...ms.map((m) => pct(m.y[j], 1))]; }), "share of claims");
  }

  /* ================= Chart 3: double lift ================= */
  function chart3(host) {
    const b = D.chart3.bins;
    const keys = [["actual_rel", "Actual", "ink"], ["model_a_rel", "GBM", "s1"], ["model_b_rel", "Telematics GLM", "s2"]];
    legend(host, keys.map(([, s, c]) => [c, s]));
    const all = b.flatMap((r) => keys.map(([k]) => r[k]));
    const f = frame(host, { width: 720, height: 360, x: [0.5, b.length + 0.5], y: [0, Math.max(...all) * 1.08],
      margin: { r: narrowHost(host) ? 96 : 110 }, ylabel: "Frequency ÷ average", xlabel: narrowHost(host) ? "Decile of GBM ÷ GLM prediction" : "Decile of GBM ÷ GLM prediction (left: GBM lower · right: GBM higher)",
      xticks: b.map((r) => [r.bin, r.bin]), aria: "Double lift chart" });
    el("line", { x1: f.px[0], x2: f.px[1], y1: f.y(1), y2: f.y(1), class: "ref" }, f.g);
    keys.forEach(([k, s, c]) => {
      line(f.g, b.map((r) => [f.x(r.bin), f.y(r[k])]), c);
      b.forEach((r) => dot(f.g, f.x(r.bin), f.y(r[k]), c));
      const last = b[b.length - 1];
      text(f.g, f.x(last.bin) + 10, f.y(last[k]) + 4, s, "direct", "start");
    });
    crosshair(f, b.map((r) => r.bin), (i) => `<b>Decile ${b[i].bin}</b><br>` +
      keys.map(([k, s, c]) => `<i class="key line ${c}"></i>${s}: ${fmt(b[i][k])}`).join("<br>"));
    table(host, ["Decile", "Actual", "GBM", "Telematics GLM"], b.map((r) => [r.bin, fmt(r.actual_rel), fmt(r.model_a_rel), fmt(r.model_b_rel)]));
  }

  /* ================= Chart 4: calibration ================= */
  function chart4(host) {
    const sel = document.createElement("div"); sel.className = "controls"; host.appendChild(sel);
    const models = [["gbm", "LightGBM"], ["glm_telematics", "Telematics GLM"], ["glm_traditional", "Traditional GLM"]];
    const k0 = host.dataset.k || "gbm";
    sel.innerHTML = models.map(([k, s]) => `<button type="button" data-k="${k}" aria-pressed="${k === k0}">${s}</button>`).join("");
    const body = document.createElement("div"); host.appendChild(body);
    function draw(k) {
      body.innerHTML = ""; host.dataset.k = k;
      const rows = D.chart4.deciles[k];
      const lo = Math.max(1e-4, Math.min(...rows.map((r) => r.expected_freq), ...rows.map((r) => r.actual_freq_lo).filter((v) => v > 0)) * 0.7);
      const hi = Math.max(...rows.map((r) => r.actual_freq_hi)) * 1.3;
      legend(body, [["s1", "Predicted"], ["s2", "Actual, with 95% interval", "dot"]]);
      const f = frame(body, { width: 720, height: 360, x: [0.5, 10.5], y: [lo, hi], ylog: true, margin: { r: 76, l: 66 },
        ylabel: "Claims per policy-year (log)", xlabel: "Decile of predicted frequency (equal exposure)",
        xticks: rows.map((r) => [r.bin, r.bin]), yfmt: short, aria: "Calibration by decile" });
      line(f.g, rows.map((r) => [f.x(r.bin), f.y(r.expected_freq)]), "s1");
      rows.forEach((r, i) => {
        dot(f.g, f.x(r.bin), f.y(r.expected_freq), "s1", 4);
        el("line", { x1: f.x(r.bin), x2: f.x(r.bin), y1: f.y(Math.max(r.actual_freq_lo, lo)), y2: f.y(r.actual_freq_hi), class: "whisker s2" }, f.g);
        dot(f.g, f.x(r.bin), f.y(Math.max(r.actual_freq, lo)), "s2", 5);
        hoverTarget(f.g, { x: f.x(r.bin) - 22, y: f.py[1], width: 44, height: f.py[0] - f.py[1] }, () =>
          `<b>Decile ${r.bin}</b><br>Predicted ${fmt(r.expected_freq, 4)}<br>Actual ${fmt(r.actual_freq, 4)} [${fmt(r.actual_freq_lo, 4)}, ${fmt(r.actual_freq_hi, 4)}] (${r.claims} claims)<br>A/E ${fmt(r.ae)}`);
      });
      const last = rows[rows.length - 1];
      const up = last.actual_freq >= last.expected_freq;
      text(f.g, f.x(10) + 10, f.y(last.expected_freq) + (up ? 14 : -6), "Predicted", "direct");
      text(f.g, f.x(10) + 10, f.y(last.actual_freq) + (up ? -6 : 14), "Actual", "direct");
      const note = document.createElement("p"); note.className = "chart-note";
      note.textContent = `Overall actual-to-expected on the test set: ${fmt(D.chart4.overall_ae[k], 3)}.`;
      body.appendChild(note);
      table(body, ["Decile", "Drivers", "Claims", "Predicted", "Actual", "A/E"], rows.map((r) =>
        [r.bin, r.policies.toLocaleString(), r.claims, fmt(r.expected_freq, 4), fmt(r.actual_freq, 4), fmt(r.ae)]));
    }
    sel.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return;
      sel.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b)); draw(b.dataset.k); });
    draw(k0);
  }

  /* ================= Chart 5: SHAP beeswarm + driver waterfall ================= */
  function chart5(host) {
    const feats = D.chart5.features.slice(0, 10);
    const lo = Math.min(...feats.flatMap((f) => f.shap)), hi = Math.max(...feats.flatMap((f) => f.shap));
    const nw = narrowHost(host), rowH = nw ? 48 : 30, H = feats.length * rowH + 56, sh = nw ? 7 : 0;
    const f = frame(host, { width: 720, height: H, fixedH: true, x: [lo * 1.02, hi * 1.02], y: [feats.length - 0.5, -0.5],
      margin: { l: nw ? 10 : 230, r: nw ? 10 : 16, b: 40, t: 8 }, yticks: [], xlabel: "SHAP value: effect on log claim frequency (right = riskier)",
      xticks: niceTicks(lo, hi, 6).map((v) => [v, v.toFixed(1)]), aria: "SHAP beeswarm" });
    el("line", { x1: f.x(0), x2: f.x(0), y1: f.py[0], y2: f.py[1], class: "ref" }, f.g);
    let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    feats.forEach((ft, i) => {
      if (nw) text(f.g, f.px[0], f.y(i) - 14, label(ft.feature), "tick halo", "start");
      else text(f.g, f.px[0] - 10, f.y(i) + 4, label(ft.feature), "tick", "end");
      const bins = new Array(80).fill(0), bi = (v) => Math.min(79, Math.floor(((v - lo) / (hi - lo)) * 80));
      ft.shap.forEach((v) => bins[bi(v)]++);
      const mx = Math.max(...bins);
      ft.shap.forEach((v, j) => {
        const off = (rnd() * 2 - 1) * (nw ? 13 : 12.6) * Math.sqrt(bins[bi(v)] / mx);
        el("circle", { cx: f.x(v), cy: f.y(i) + sh + off, r: 2.2, class: "swarm", style: `--v:${ft.value_norm[j]}` }, f.g);
      });
      hoverTarget(f.g, { x: f.px[0], y: f.y(i) - rowH / 2, width: f.px[1] - f.px[0], height: rowH }, () =>
        `<b>${label(ft.feature)}</b><br>Mean |SHAP| ${fmt(ft.mean_abs_shap, 3)}<br>Dot colour shows the feature value; see the low–high scale`);
    });
    const sc = document.createElement("div"); sc.className = "scale-legend";
    sc.innerHTML = `<span>Feature value: low</span><i class="ramp"></i><span>high</span>`;
    host.appendChild(sc);
    table(host, ["Feature", "Mean |SHAP|"], D.chart5.importance.slice(0, 15).map((r) => [label(r.feature), fmt(r.mean_abs_shap, 3)]), "global importance, top 15");

    /* ---- waterfall with driver picker ---- */
    const h = document.createElement("h3"); h.textContent = "Pick a driver, see why their tier"; host.appendChild(h);
    const ctl = document.createElement("div"); ctl.className = "controls"; host.appendChild(ctl);
    const drivers = D.chart5.drivers;
    const opts = [1, 2, 3, 4, 5].map((t) => `<optgroup label="Tier ${t}">` + drivers.filter((d) => d.tier === t).map((d) =>
      `<option value="${d.driver}">${d.driver} · ${fmt(d.pred_freq, 3)} claims/yr</option>`).join("") + "</optgroup>").join("");
    ctl.innerHTML = `<label>Driver <select>${opts}</select></label>`;
    const body = document.createElement("div"); host.appendChild(body);
    function draw(id) {
      body.innerHTML = "";
      const d = drivers.find((x) => x.driver === id);
      const steps = d.steps.map((s) => Object.assign({}, s, { value: typeof s.value === "string" ? s.value.replaceAll("_", " ") : s.value }));
      let cum = d.base_log_freq; const spans = steps.map((s) => { const a = cum; cum += s.shap; return [a, cum]; });
      const xs = spans.flat().concat([d.base_log_freq]);
      const xlo = Math.min(...xs), xhi = Math.max(...xs), pad = (xhi - xlo) * 0.12 || 0.5;
      const summ = document.createElement("p"); summ.className = "chart-note";
      summ.innerHTML = `<b>Tier ${d.tier}</b> · predicted <b>${fmt(d.pred_freq, 3)}</b> claims a year vs. ${fmt(d.base_freq, 3)} at the portfolio base · traditional plan alone: ${fmt(d.traditional_freq, 3)} · telematics relativity <b>${fmt(d.telematics_relativity)}</b>`;
      body.appendChild(summ);
      const nw = narrowHost(body), rowH = nw ? 50 : 34, sh = nw ? 8 : 0;
      const f = frame(body, { width: 720, height: steps.length * rowH + 60, fixedH: true, x: [xlo - pad, xhi + pad], y: [steps.length - 0.5, -0.5],
        margin: { l: nw ? 10 : 300, r: nw ? 44 : 50, b: 40, t: 8 }, yticks: [], xlabel: "Log claim frequency: portfolio base → this driver",
        xticks: niceTicks(xlo - pad, xhi + pad, 6).map((v) => [v, v.toFixed(1)]), aria: "SHAP waterfall" });
      el("line", { x1: f.x(d.base_log_freq), x2: f.x(d.base_log_freq), y1: f.py[0], y2: f.py[1], class: "ref" }, f.g);
      steps.forEach((s, i) => {
        const [a, b] = spans[i], x0 = f.x(Math.min(a, b)), w = Math.max(Math.abs(f.x(b) - f.x(a)), 1.5);
        const cy = f.y(i) + sh, name = label(s.feature) + (s.value ? ` = ${s.value}` : "");
        el("rect", { x: x0, y: cy - 11, width: w, height: 22, rx: 3, class: s.shap > 0 ? "bar up" : "bar down" }, f.g);
        if (nw) text(f.g, f.px[0], cy - 17, name, "tick halo", "start");
        else text(f.g, f.px[0] - 10, cy + 4, name, "tick", "end");
        text(f.g, x0 + w + 5, cy + 4, (s.shap > 0 ? "+" : "") + fmt(s.shap), "tick small", "start");
        if (i < steps.length - 1) el("line", { x1: f.x(b), x2: f.x(b), y1: cy + 11, y2: f.y(i + 1) + sh - 11, class: "connector" }, f.g);
        hoverTarget(f.g, { x: f.px[0], y: f.y(i) - rowH / 2, width: f.px[1] - f.px[0], height: rowH }, () =>
          `<b>${label(s.feature)}</b>${s.value ? " = " + s.value : ""}<br>${s.shap > 0 ? "Raises" : "Lowers"} predicted frequency ×${fmt(Math.exp(s.shap))}`);
      });
      legend(body, [["up", "raises predicted frequency", "box"], ["down", "lowers it", "box"]]);
      table(body, ["Feature", "Value", "SHAP (log scale)", "Multiplier"], steps.map((s) => [label(s.feature), s.value, fmt(s.shap, 3), "×" + fmt(Math.exp(s.shap))]));
    }
    ctl.querySelector("select").addEventListener("change", (e) => { host.dataset.driver = e.target.value; draw(e.target.value); });
    const first = drivers.find((d) => d.driver === host.dataset.driver) || drivers.find((d) => d.tier === 5) || drivers[0];
    ctl.querySelector("select").value = first.driver; draw(first.driver);
  }

  /* ================= Chart 6: tiers and fairness ================= */
  function chart6(host) {
    const c = D.chart6, tiers = c.tiers_test;
    const ctl = document.createElement("div"); ctl.className = "controls"; host.appendChild(ctl);
    ctl.innerHTML = `<span class="ctl-label">Program</span>
      <button type="button" data-p="surcharge_and_discount" aria-pressed="true">Discount and surcharge</button>
      <button type="button" data-p="discount_only" aria-pressed="false">Discount only</button>
      <span class="ctl-label">Fairness model</span>
      <button type="button" data-v="all_factors" aria-pressed="true">All factors</button>
      <button type="button" data-v="no_sex_no_credit" aria-pressed="false">Without sex and credit</button>`;
    const wrap = document.createElement("div"); wrap.className = "multiples two"; host.appendChild(wrap);
    const left = document.createElement("div"), right = document.createElement("div");
    wrap.appendChild(left); wrap.appendChild(right);
    const stats = document.createElement("div"); stats.className = "stat-row"; host.appendChild(stats);
    const tabHost = document.createElement("div"); host.appendChild(tabHost);
    let prog = host.dataset.prog || "surcharge_and_discount", ver = host.dataset.ver || "all_factors";
    ctl.querySelectorAll("[data-p]").forEach((x) => x.setAttribute("aria-pressed", x.dataset.p === prog));
    ctl.querySelectorAll("[data-v]").forEach((x) => x.setAttribute("aria-pressed", x.dataset.v === ver));
    function draw() {
      host.dataset.prog = prog; host.dataset.ver = ver;
      left.innerHTML = ""; right.innerHTML = ""; stats.innerHTML = ""; tabHost.innerHTML = "";
      const P = c.programs[prog];
      const fac = tiers.map((r) => P.factors[String(r.tier)]);
      const vals = tiers.flatMap((r) => [r.indicated_factor, r.credible_factor]);
      const ymax = Math.max(...vals) * 1.4, ymin = Math.min(...vals, 0.5) * 0.7;
      legend(left, [["ord3", "Indicated factor (test, all-factor model)", "box"], ["s2", "Credibility-weighted (validation)", "line"], ["ink", "Filed UBI factor", "diamond"]]);
      const f = frame(left, { width: 400, height: 320, fixedH: true, x: [0.5, 5.5], y: [ymin, ymax], ylog: true, yfmt: short,
        margin: { l: 54, b: 60, r: 32 }, ylabel: "Factor on the traditional rate (log)", xlabel: "Tier · share of drivers", aria: "Indicated vs filed factors" });
      el("line", { x1: f.px[0], x2: f.px[1], y1: f.y(1), y2: f.y(1), class: "ref" }, f.g);
      tiers.forEach((r, i) => {
        const x = f.x(r.tier), w = 44, yv = r.indicated_factor;
        const top = Math.min(f.y(yv), f.y(1)), h = Math.abs(f.y(yv) - f.y(1));
        el("rect", { x: x - w / 2, y: top, width: w, height: Math.max(h, 1.5), rx: 3, class: `bar ord${i + 1}` }, f.g);
        el("line", { x1: x - w / 2 - 5, x2: x + w / 2 + 5, y1: f.y(r.credible_factor), y2: f.y(r.credible_factor), class: "cred-mark" }, f.g);
        el("path", { d: `M${x},${f.y(fac[i]) - 7}L${x + 7},${f.y(fac[i])}L${x},${f.y(fac[i]) + 7}L${x - 7},${f.y(fac[i])}Z`, class: "diamond" }, f.g);
        text(f.g, x, f.py[0] + 16, r.name, "tick small", "middle");
        text(f.g, x, f.py[0] + 30, pct(r.share_drivers), "tick small", "middle");
        text(f.g, x + w / 2 + 3, f.y(yv) + (yv >= 1 ? -4 : 12), fmt(yv), "tick small", "start");
        hoverTarget(f.g, { x: x - 30, y: f.py[1], width: 60, height: f.py[0] - f.py[1] }, () =>
          `<b>${r.name}</b><br>${pct(r.share_drivers, 1)} of drivers<br>Actual frequency ${fmt(r.actual_freq, 3)} vs. ${fmt(r.trad_freq, 3)} charged by the traditional plan<br>Indicated ${fmt(r.indicated_factor)} (test) · credibility-weighted ${fmt(r.credible_factor)} (validation, Z = ${fmt(r.Z_bs)}) → filed ${fmt(fac[i])}`);
      });
      /* tier mix by sex */
      const mix = c.fairness.tier_mix_by_sex[ver];
      legend(right, [["s1", "Female", "box"], ["s2", "Male", "box"]]);
      const all = ["Female", "Male"].flatMap((s) => [1, 2, 3, 4, 5].map((t) => mix[s][String(t)]));
      const g = frame(right, { width: 400, height: 320, fixedH: true, x: [0.5, 5.5], y: [0, Math.max(0.3, Math.max(...all) * 1.15)],
        margin: { l: 58, b: 52 }, ylabel: "Share of the group in tier", yfmt: (v) => pct(v), aria: "Tier mix by sex",
        xticks: [1, 2, 3, 4, 5].map((t) => [t, "Tier " + t]) });
      ["Female", "Male"].forEach((s, j) => [1, 2, 3, 4, 5].forEach((t) => {
        const v = mix[s][String(t)], bw = 20, x0 = g.x(t) + (j === 0 ? -bw - 1 : 1);
        el("path", { d: roundedTop(x0, g.y(v), bw, g.py[0] - g.y(v), 3), class: `bar ${j ? "s2" : "s1"}` }, g.g);
        hoverTarget(g.g, { x: x0, y: g.py[1], width: bw, height: g.py[0] - g.py[1] }, () => `<b>${s}, Tier ${t}</b><br>${pct(v, 1)} of ${s.toLowerCase()} drivers`);
      }));
      const F = c.fairness, V = F.variants[ver], ae = F.ae_by_sex[ver].gbm;
      const mig = ver === "all_factors" ? null : F.migration_vs_all_factors[ver];
      stats.innerHTML = [
        ["Premium change before off-balance", pct(P.premium_change, 1)],
        ["Base-rate off-balance needed", "×" + fmt(P.off_balance, 3)],
        ["Drivers discounted", pct(P.share_discounted)],
        ["GBM Gini, this version", fmt(V.gini_gbm[0], 3)],
        ["A/E female · male, this version", `${fmt(ae.Female)} · ${fmt(ae.Male)}`],
        ["Drivers changing tier", mig ? pct(mig.ubi_tier) : "–"],
      ].map(([k, v]) => `<div class="stat"><div class="stat-v">${v}</div><div class="stat-k">${k}</div></div>`).join("");
      table(tabHost, ["Tier", "Drivers", "Actual freq.", "Traditional freq.", "Indicated", "Z (B-S)", "Credibility-weighted", "Limited-fluctuation view", "Filed", "Rel. loss ratio before", "after"],
        tiers.map((r, i) => [r.name, pct(r.share_drivers, 1), fmt(r.actual_freq, 3), fmt(r.trad_freq, 3), fmt(r.indicated_factor),
          fmt(r.Z_bs), fmt(r.credible_factor), fmt(r.lf_factor), fmt(fac[i]), fmt(P.relative_loss_ratio_before[String(r.tier)]), fmt(P.relative_loss_ratio_after[String(r.tier)])]),
        "tiers and pricing from the all-factor model");
      table(tabHost, ["Model version", "Traditional GLM Gini", "GBM Gini", "Difference"],
        Object.entries(F.variants).map(([k, v]) => [k.replaceAll("_", " "), fmt(v.gini_traditional_glm[0], 3), fmt(v.gini_gbm[0], 3), fmt(v.telematics_gini_lift, 3)]), "with and without contested factors");
    }
    ctl.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return;
      if (b.dataset.p) { prog = b.dataset.p; ctl.querySelectorAll("[data-p]").forEach((x) => x.setAttribute("aria-pressed", x === b)); }
      if (b.dataset.v) { ver = b.dataset.v; ctl.querySelectorAll("[data-v]").forEach((x) => x.setAttribute("aria-pressed", x === b)); }
      draw(); });
    draw();
  }

  /* ================= Chart 7: GLM relativities vs GBM partial dependence ================= */
  function chart7(host) {
    const keys = ["tm_annual_miles", "Brake.08miles", "tm_days_driven_share", "Credit.score"];
    legend(host, [["s2", "Telematics GLM relativity"], ["s1", "GBM partial dependence"]]);
    const wrap = document.createElement("div"); wrap.className = "multiples two"; host.appendChild(wrap);
    keys.forEach((k, ki) => {
      const p = D.pdp[k], cell = document.createElement("div"); wrap.appendChild(cell);
      const ys = p.glm_relativity.concat(p.relativity);
      const f = frame(cell, { width: 380, height: 240, fixedH: true, x: [p.grid[0], p.grid[p.grid.length - 1]], y: [Math.min(...ys) * 0.85, Math.max(...ys) * 1.15],
        ylog: true, yfmt: short, margin: { l: 52, b: 46 }, ylabel: ki % 2 === 0 ? "Relativity to median" : "",
        xlabel: label(k), xticks: niceTicks(p.grid[0], p.grid[p.grid.length - 1], 3).map((v) => [v, v >= 1000 ? (v / 1000) + "k" : v]), aria: label(k) });
      el("line", { x1: f.px[0], x2: f.px[1], y1: f.y(1), y2: f.y(1), class: "ref" }, f.g);
      line(f.g, p.grid.map((g, i) => [f.x(g), f.y(p.glm_relativity[i])]), "s2");
      line(f.g, p.grid.map((g, i) => [f.x(g), f.y(p.relativity[i])]), "s1");
      crosshair(f, p.grid, (i) => `<b>${label(k)} = ${fmt(p.grid[i], p.grid[i] > 50 ? 0 : 2)}</b><br><i class="key line s2"></i>GLM ×${fmt(p.glm_relativity[i])}<br><i class="key line s1"></i>GBM ×${fmt(p.relativity[i])}`);
    });
    table(host, ["Feature", "Value", "GLM relativity", "GBM relativity"], keys.flatMap((k) => {
      const p = D.pdp[k]; return [0, Math.floor(p.grid.length / 2), p.grid.length - 1].map((i) => [label(k), fmt(p.grid[i], p.grid[i] > 50 ? 0 : 2), fmt(p.glm_relativity[i]), fmt(p.relativity[i])]); }));
  }

  /* ================= Chart 8: real-data check (forest plots) ================= */
  function chart8(host) {
    const r = D.realdata, rows = r.features.slice().sort((a, b) => b.rate_ratio_per_sd - a.rate_ratio_per_sd);
    const nw = narrowHost(host);
    const ticks = (lo, hi) => [0.5, 0.75, 1, 1.25, 1.5, 2, 3].filter((v) => v > lo && v < hi).map((v) => [v, v]);
    /* Panel A: every fleet behaviour, per SD of its own spread (a screen, not a comparison) */
    const head = (txt) => { const h = document.createElement("p"); h.className = "panel-title"; h.textContent = txt; host.appendChild(h); };
    head("All 13 fleet behaviours: rate ratio per standard deviation, with 95% bootstrap interval");
    const rowH = nw ? 44 : 28, sh = nw ? 7 : 0;
    const vals = rows.flatMap((x) => [x.rr_lo, x.rr_hi]), lo = Math.min(...vals) * 0.9, hi = Math.max(...vals) * 1.1;
    const f = frame(host, { width: 720, height: rows.length * rowH + 56, fixedH: true, x: [lo, hi], xlog: true,
      y: [rows.length - 0.5, -0.5], margin: { l: nw ? 10 : 250, r: nw ? 12 : 16, b: 40, t: 8 }, yticks: [], xlabel: "Claim rate ratio per standard deviation (log scale)",
      xticks: ticks(lo, hi), aria: "Fleet behaviours, rate ratio per standard deviation" });
    el("line", { x1: f.x(1), x2: f.x(1), y1: f.py[0], y2: f.py[1], class: "ref" }, f.g);
    rows.forEach((x, i) => {
      const cy = f.y(i) + sh;
      if (nw) text(f.g, f.px[0], cy - 13, x.label, "tick halo", "start");
      else text(f.g, f.px[0] - 10, cy + 4, x.label, "tick", "end");
      el("line", { x1: f.x(x.rr_lo), x2: f.x(x.rr_hi), y1: cy, y2: cy, class: "whisker s1" }, f.g);
      dot(f.g, f.x(x.rate_ratio_per_sd), cy, "s1", 5);
      hoverTarget(f.g, { x: f.px[0], y: f.y(i) - rowH / 2, width: f.px[1] - f.px[0], height: rowH }, () =>
        `<b>${x.label}</b><br>Rate ratio per SD ${fmt(x.rate_ratio_per_sd)} [${fmt(x.rr_lo)}, ${fmt(x.rr_hi)}]<br>AUC ${fmt(x.auc)} [${fmt(x.auc_lo)}, ${fmt(x.auc_hi)}]`);
    });
    table(host, ["Behaviour", "Rate ratio / SD", "95% interval", "AUC", "Median, claimants", "Median, others"], rows.map((x) =>
      [x.label, fmt(x.rate_ratio_per_sd), `${fmt(x.rr_lo)}–${fmt(x.rr_hi)}`, fmt(x.auc), fmt(x.median_claimants), fmt(x.median_non_claimants)]));
    /* Panel B: the three behaviours both sets record, on one scale */
    const comps = r.synthetic_comparators, fd = r.fleet_per_doubling, keys = Object.keys(fd);
    const name = (k) => r.features.find((x) => x.feature === k).label;
    head("Same behaviour, both sets: rate ratio per doubling, fleet converted to the synthetic set's units");
    legend(host, [["s1", "Irish fleet, 95% bootstrap interval", "dot"], ["s2", "Synthetic set, 95% interval", "ring"]]);
    const v2 = keys.flatMap((k) => [fd[k].lo, fd[k].hi, comps[k].per_doubling_lo, comps[k].per_doubling_hi]);
    const lo2 = Math.min(...v2) * 0.9, hi2 = Math.max(...v2) * 1.1, rowH2 = nw ? 56 : 44;
    const g = frame(host, { width: 720, height: keys.length * rowH2 + 56, fixedH: true, x: [lo2, hi2], xlog: true,
      y: [keys.length - 0.5, -0.5], margin: { l: nw ? 10 : 250, r: nw ? 12 : 16, b: 40, t: 8 }, yticks: [], xlabel: "Claim rate ratio per doubling (log scale)",
      xticks: ticks(lo2, hi2), aria: "Fleet and synthetic rate ratio per doubling" });
    el("line", { x1: g.x(1), x2: g.x(1), y1: g.py[0], y2: g.py[1], class: "ref" }, g.g);
    keys.forEach((k, i) => {
      const cy = g.y(i) + (nw ? 9 : 0), a = fd[k], c = comps[k];
      if (nw) text(g.g, g.px[0], cy - 17, name(k), "tick halo", "start");
      else text(g.g, g.px[0] - 10, cy + 4, name(k), "tick", "end");
      el("line", { x1: g.x(a.lo), x2: g.x(a.hi), y1: cy - 6, y2: cy - 6, class: "whisker s1" }, g.g);
      dot(g.g, g.x(a.rate_ratio), cy - 6, "s1", 5);
      el("line", { x1: g.x(c.per_doubling_lo), x2: g.x(c.per_doubling_hi), y1: cy + 6, y2: cy + 6, class: "whisker s2" }, g.g);
      el("circle", { cx: g.x(c.rate_ratio_per_doubling), cy: cy + 6, r: 5, class: "ring s2" }, g.g);
      hoverTarget(g.g, { x: g.px[0], y: g.y(i) - rowH2 / 2, width: g.px[1] - g.px[0], height: rowH2 }, () =>
        `<b>${name(k)}, per doubling</b><br><i class="key dot s1"></i>Fleet ${fmt(a.rate_ratio)} [${fmt(a.lo)}, ${fmt(a.hi)}]<br><i class="key ring s2"></i>Synthetic ${fmt(c.rate_ratio_per_doubling)} [${fmt(c.per_doubling_lo)}, ${fmt(c.per_doubling_hi)}]`);
    });
    table(host, ["Behaviour", "Fleet, per doubling", "95% interval", "Synthetic, per doubling", "95% interval"], keys.map((k) =>
      [name(k), fmt(fd[k].rate_ratio), `${fmt(fd[k].lo)}–${fmt(fd[k].hi)}`, fmt(comps[k].rate_ratio_per_doubling),
        `${fmt(comps[k].per_doubling_lo)}–${fmt(comps[k].per_doubling_hi)}`]), "common scale");
  }

  /* ================= Calibration by driver group ================= */
  function chart9(host) {
    const V = D.chart9.variants;
    let ver = host.dataset.ver || "all_factors";
    const ctl = document.createElement("div"); ctl.className = "controls"; host.appendChild(ctl);
    ctl.innerHTML = `<span class="ctl-label">Filed model</span>
      <button type="button" data-g="all_factors">All factors</button>
      <button type="button" data-g="no_sex_no_credit">Without sex and credit</button>`;
    const body = document.createElement("div"); host.appendChild(body);
    const every = Object.values(V).flat().flatMap((r) => [r.lo, r.hi]);
    const lo = Math.min(...every) * 0.95, hi = Math.max(...every) * 1.05; // one scale for both versions
    /* round ticks in order of usefulness, skipping any closer than 38 px to one already kept */
    const spaced = (a, b, px) => [1, 0.5, 2, 0.75, 1.5, 1.25, 0.9, 1.1, 0.6, 0.8].filter((v) => v > a && v < b)
      .reduce((kept, v) => kept.every((k) => Math.abs(Math.log(v / k)) * px / Math.log(b / a) >= 38) ? [...kept, v] : kept, []).map((v) => [v, v]);
    function draw() {
      host.dataset.ver = ver; body.innerHTML = "";
      ctl.querySelectorAll("[data-g]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.g === ver));
      const rows = V[ver], nw = narrowHost(host), rowH = nw ? 40 : 26, sh = nw ? 7 : 0;
      const f = frame(body, { width: 720, height: rows.length * rowH + 56, fixedH: true, x: [lo, hi], xlog: true,
        y: [rows.length - 0.5, -0.5], margin: { l: nw ? 10 : 190, r: nw ? 12 : 16, b: 40, t: 8 }, yticks: [],
        xlabel: "Actual-to-expected claims (log scale)", xticks: spaced(lo, hi, body.clientWidth < 720 ? body.clientWidth - 22 : 514),
        aria: "Actual-to-expected claims by driver group" });
      el("line", { x1: f.x(1), x2: f.x(1), y1: f.py[0], y2: f.py[1], class: "ref" }, f.g);
      rows.forEach((r, i) => {
        const cy = f.y(i) + sh, label = `${r.attribute}: ${r.group}`;
        if (nw) text(f.g, f.px[0], cy - 12, label, "tick halo", "start");
        else text(f.g, f.px[0] - 10, cy + 4, label, "tick", "end");
        el("line", { x1: f.x(r.lo), x2: f.x(r.hi), y1: cy, y2: cy, class: "whisker s1" }, f.g);
        dot(f.g, f.x(r.ae), cy, "s1", 5);
        hoverTarget(f.g, { x: f.px[0], y: f.y(i) - rowH / 2, width: f.px[1] - f.px[0], height: rowH }, () =>
          `<b>${label}</b><br>Actual-to-expected ${fmt(r.ae)} [${fmt(r.lo)}, ${fmt(r.hi)}]<br>${r.claims.toLocaleString()} claims, ${r.expected.toFixed(0)} expected, ${r.drivers.toLocaleString()} drivers`);
      });
      table(body, ["Group", "Drivers", "Claims", "Expected", "A/E", "95% interval", `Interval adjusted for ${rows.length} groups`], rows.map((r) =>
        [`${r.attribute}: ${r.group}`, r.drivers.toLocaleString(), r.claims, r.expected.toFixed(1), fmt(r.ae), `${fmt(r.lo)}–${fmt(r.hi)}`, `${fmt(r.family_lo)}–${fmt(r.family_hi)}`]));
    }
    ctl.addEventListener("click", (e) => { const b = e.target.closest("[data-g]"); if (b) { ver = b.dataset.g; draw(); } });
    draw();
  }

  /* ================= Rate a driver: the filed GLM's telematics block ================= */
  /* Mirrors glm_score.interp_score: clamp each input, interpolate its log relativity linearly
     in the curve's grid space (log1p(scale·x) or x), sum, exponentiate, normalize. */
  function rate(host) {
    const R = D.rate, F = R.features;
    const space = (f) => (f.space === "log1p" ? (v) => Math.log1p(f.scale * v) : (v) => v);
    const unspace = (f) => (f.space === "log1p" ? (t) => Math.expm1(t) / f.scale : (t) => t);
    /* sliders move in each curve's own grid space, so skewed inputs get fine steps where
       drivers are; the state keeps exact values and the thumb only shows where they sit */
    const N = 1000;
    const toPos = (f, v) => { const g = space(f), g0 = g(f.min), g1 = g(f.max);
      return Math.round(N * (g(Math.min(Math.max(v, f.min), f.max)) - g0) / (g1 - g0)); };
    const fromPos = (f, p) => { if (p <= 0) return f.min; if (p >= N) return f.max;
      const g = space(f), g0 = g(f.min), g1 = g(f.max); return unspace(f)(g0 + (p / N) * (g1 - g0)); };
    const grids = F.map((f) => { const s = space(f); return f.x.map(s); });
    function logRel(i, v) {
      const f = F[i], xs = grids[i], ys = f.log_rel;
      const t = space(f)(Math.min(Math.max(v, f.min), f.max));
      if (t <= xs[0]) return ys[0];
      if (t >= xs[xs.length - 1]) return ys[ys.length - 1];
      let lo = 0, hi = xs.length - 1;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] <= t) lo = mid; else hi = mid; }
      const slope = (ys[lo + 1] - ys[lo]) / (xs[lo + 1] - xs[lo]);
      return slope * (t - xs[lo]) + ys[lo];
    }
    const show = (f, v) => f.format === "pct" ? pct(v, v < 0.05 ? 2 : 0)
      : f.format === "int" ? Math.round(v).toLocaleString("en-US") : fmt(v, v < 10 ? 2 : 1);
    const money = (v) => "$" + Math.round(Math.abs(v)).toLocaleString("en-US");

    /* state survives re-render on resize */
    let st;
    try { st = JSON.parse(host.dataset.state || "null"); } catch (e) { st = null; }
    st = st || { preset: R.presets.length - 1, prog: "surcharge_and_discount",
      vals: { ...R.presets[R.presets.length - 1].values } };
    const save = () => { host.dataset.state = JSON.stringify(st); };

    const ctl = document.createElement("div"); host.appendChild(ctl);
    ctl.innerHTML = `<div class="controls"><span class="ctl-label">Start from</span>` +
      R.presets.map((p, i) => `<button type="button" data-preset="${i}" aria-pressed="false">${p.name}</button>`).join("") +
      `</div><div class="controls"><span class="ctl-label">Program</span>
      <button type="button" data-rprog="surcharge_and_discount" aria-pressed="false">Discount and surcharge</button>
      <button type="button" data-rprog="discount_only" aria-pressed="false">Discount only</button></div>`;

    const body = document.createElement("div"); body.className = "rate"; host.appendChild(body);
    const inputs = document.createElement("div"); inputs.className = "rate-inputs"; body.appendChild(inputs);
    const rows = [];
    [...new Set(F.map((f) => f.group))].forEach((g) => {
      const fs = document.createElement("fieldset"); fs.innerHTML = `<legend>${g}</legend>`; inputs.appendChild(fs);
      F.forEach((f, i) => {
        if (f.group !== g) return;
        const id = "rate-" + i, row = document.createElement("div"); row.className = "rate-row";
        row.innerHTML = `<label for="${id}">${f.label}</label>
          <input type="range" id="${id}" data-key="${f.key}" min="0" max="${N}" step="1">
          <output for="${id}" class="rate-out"></output><span class="rate-rel rate-out"></span>`;
        fs.appendChild(row);
        const inp = row.querySelector("input");
        inp.addEventListener("input", () => { st.vals[f.key] = fromPos(f, +inp.value); st.preset = null; draw(); });
        inp.addEventListener("change", announce);
        rows.push({ f, i, inp, out: row.querySelector("output"), rel: row.querySelector(".rate-rel") });
      });
    });
    const res = document.createElement("div"); res.className = "rate-result"; body.appendChild(res);
    /* one persistent polite region: announced on preset, program and slider release, not on
       every slider step */
    const live = document.createElement("p"); live.className = "sr-only";
    live.setAttribute("role", "status"); live.setAttribute("aria-live", "polite"); host.appendChild(live);
    live.textContent = st.said || ""; /* restored after a resize re-render, not re-announced */
    let last = null;
    function announce() {
      if (!last) return;
      st.said = live.textContent = `Tier ${last.tier}, ${last.prog === "discount_only" ? "discount only" : "discount and surcharge"}: ` +
        `${money(last.prem)} on a ${money(R.base_premium)} traditional premium.`;
      save();
    }

    function draw() {
      save();
      ctl.querySelectorAll("[data-preset]").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.preset === st.preset)));
      ctl.querySelectorAll("[data-rprog]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.rprog === st.prog)));
      let total = 0;
      rows.forEach((r) => {
        const v = st.vals[r.f.key], lr = logRel(r.i, v);
        total += lr;
        r.inp.value = toPos(r.f, v);
        r.out.textContent = show(r.f, Math.min(Math.max(v, r.f.min), r.f.max)) + " " + r.f.unit;
        r.inp.setAttribute("aria-valuetext", r.out.textContent);
        r.rel.textContent = "×" + fmt(Math.exp(lr));
        r.rel.className = "rate-rel rate-out " + (lr > 0.005 ? "up" : lr < -0.005 ? "down" : "");
      });
      const score = Math.exp(total) / R.normalizer;
      const tier = 1 + R.edges.filter((e) => e <= score).length;
      const T = R.tiers[tier - 1], P = R.programs[st.prog];
      const filed = P.factors[String(tier)], after = filed * P.off_balance;
      const prem = R.base_premium * after, change = prem - R.base_premium;
      last = { tier, prog: st.prog, prem };
      /* tier strip on a log scale spanning the edges */
      const lo = Math.log(R.edges[0] / 2.5), hi = Math.log(R.edges[3] * 2.5);
      const pos = (v) => 100 * (Math.min(Math.max(Math.log(v), lo), hi) - lo) / (hi - lo);
      const cuts = [lo, ...R.edges.map(Math.log), hi].map((v) => 100 * (v - lo) / (hi - lo));
      res.innerHTML = `
        <div class="rate-score">Telematics score <b data-rate-score data-value="${score}">×${fmt(score)}</b>
          <span aria-hidden="true">→</span> <b class="rate-tier">Tier ${tier}</b></div>
        <div class="tier-strip" role="img" aria-label="Score ${fmt(score)} falls in Tier ${tier} of 5">
          ${[0, 1, 2, 3, 4].map((k) => `<span class="seg ord${k + 1}${k + 1 === tier ? " on" : ""}" style="left:${cuts[k]}%;width:${cuts[k + 1] - cuts[k]}%">${k + 1}</span>`).join("")}
          <span class="marker" style="left:${pos(score)}%"></span></div>
        <div class="stat-row">
          <div class="stat"><div class="stat-v">×${fmt(T.indicated)}</div><div class="stat-k">Indicated tier factor</div></div>
          <div class="stat"><div class="stat-v">×${fmt(T.credible)}</div><div class="stat-k">Credibility-weighted (Z = ${fmt(T.z)})</div></div>
          <div class="stat"><div class="stat-v">×${fmt(filed)}</div><div class="stat-k">Filed factor, ${st.prog === "discount_only" ? "discount only" : "0.70 to 1.25"}</div></div>
          <div class="stat"><div class="stat-v">×${fmt(after)}</div><div class="stat-k">After the ×${fmt(P.off_balance)} base-rate off-balance</div></div>
        </div>
        <p class="rate-premium">On a ${money(R.base_premium)} traditional premium (illustrative): <b>${money(prem)}</b>
          <span class="${change > 0 ? "up" : "down"}">(${change >= 0 ? "+" : "−"}${money(change)})</span></p>`;
    }
    ctl.addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      if (b.dataset.preset != null) { st.preset = +b.dataset.preset; st.vals = { ...R.presets[st.preset].values }; }
      if (b.dataset.rprog) st.prog = b.dataset.rprog;
      draw();
      announce();
    });
    const note = document.createElement("p"); note.className = "chart-note"; host.appendChild(note);
    note.textContent = "Each slider moves one input with the others held. Real inputs move together " +
      "(more miles usually means more days driven), so treat single-input changes as the model's " +
      "partial effects. Each slider spans the middle 98% of validation drivers; beyond that the " +
      "spline tails rest on too few drivers, and a real filing would cap or smooth them. Book " +
      "median sets every input to its median, so each shows ×1.00, yet its score is not 1.00: " +
      "scores are normalized to average 1.0 over validation drivers weighted by traditional expected claims, and the average of a product of " +
      "relativities is not the product at the medians. The tier factors are indicated on " +
      "validation drivers; the presets are real test drivers near each tier's median score. " +
      "Synthetic data: no real person is priced here.";
    draw();
  }

  const charts = { chart1, chart2, chart3, chart4, chart5, chart6, chart7, chart8, chart9, rate };
  const hosts = [...document.querySelectorAll("[data-chart]")];
  const widths = new Map();
  function render(host) { host.innerHTML = ""; widths.set(host, host.clientWidth); charts[host.dataset.chart](host); }
  hosts.forEach(render);
  let pending;
  window.addEventListener("resize", () => { clearTimeout(pending); pending = setTimeout(() => hosts.forEach((h) => {
    if (Math.abs(h.clientWidth - widths.get(h)) > 24) render(h); }), 150); });

  /* section nav: mark the section being read */
  const links = [...document.querySelectorAll(".toc a[href^='#']")];
  const sections = links.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
  if (sections.length) {
    /* the current section is the last whose heading has passed the top third of the viewport */
    let ticking = false;
    function markCurrent() {
      ticking = false;
      let cur = null;
      for (const s of sections) if (s.getBoundingClientRect().top < window.innerHeight / 3) cur = s.id;
      links.forEach((a) => { if (a.getAttribute("href") === "#" + cur) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current"); });
    }
    window.addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(markCurrent); } },
      { passive: true });
    markCurrent();
  }

  /* a scroll hint above a wide table, shown only while the table overflows its box */
  document.querySelectorAll(".scroll-hint").forEach((hint) => {
    const box = hint.nextElementSibling;
    const fit = () => { hint.hidden = box.scrollWidth <= box.clientWidth + 1; };
    fit();
    window.addEventListener("resize", fit, { passive: true });
  });

  /* theme toggle: stamps data-theme on <html>, remembered per viewer (applied early in <head>) */
  const btn = document.getElementById("theme-toggle");
  const root = document.documentElement;
  if (!btn) return; /* embedded copies let the host set the theme */
  function current() { return root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); }
  function sync() { btn.textContent = current() === "dark" ? "Light mode" : "Dark mode"; }
  btn.addEventListener("click", () => { root.dataset.theme = current() === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* ignore */ } sync(); });
  sync();
})();
