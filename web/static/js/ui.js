/* Retail AI Portfolio — shared UI helpers for every product page.
   Usage: <div id="suite-nav" data-active="analyst"></div> then UI.init(). */
(function () {
  const UI = {};

  UI.esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  UI.api = async (path, opts = {}) => {
    const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return r.json();
  };

  // ---- formatting (mirrors retail_core.formatting) ----
  UI.fmt = {
    money(x, d = 2) {
      if (x == null || isNaN(x)) return "n/a";
      const s = x < 0 ? "-" : "", a = Math.abs(x);
      if (a >= 995e6) return `${s}$${(a / 1e9).toFixed(d)}B`;
      if (a >= 995e3) return `${s}$${(a / 1e6).toFixed(d)}M`;
      if (a >= 1e4) { const v = a / 1e3; return `${s}$${Math.abs(v - Math.round(v)) < .05 ? v.toFixed(0) : v.toFixed(1)}K`; }
      if (a >= 1e3) return `${s}$${a.toLocaleString(undefined, { maximumFractionDigits: 0 })}`;
      return `${s}$${a.toFixed(2)}`;
    },
    count(x) {
      if (x == null || isNaN(x)) return "n/a";
      const a = Math.abs(x), s = x < 0 ? "-" : "";
      if (a < 1e4) return s + Math.round(a).toLocaleString();
      if (a < 995e3) { const v = a / 1e3; return `${s}${Math.abs(v - Math.round(v)) < .05 ? v.toFixed(0) : v.toFixed(1)}K`; }
      return `${s}${(a / 1e6).toFixed(2)}M`;
    },
    pct(x, d = 1) { return x == null || isNaN(x) ? "n/a" : `${(x * 100).toFixed(d)}%`; },
    change(x, d = 1) { if (x == null || isNaN(x)) return "n/a"; const v = (x * 100).toFixed(d); return (x > 0 ? "+" : "") + v + "%"; },
    bps(x) { return x == null || isNaN(x) ? "n/a" : `${x > 0 ? "+" : ""}${Math.round(x * 1e4)} bps`; },
  };
  UI.deltaClass = (x) => (x == null || isNaN(x) ? "" : x >= 0 ? "pos" : "neg");

  // ---- theme ----
  UI.cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  UI.palette = () => ["--c1", "--c2", "--c3", "--c4", "--c5", "--c6", "--c7"].map(UI.cssVar);
  UI.toggleTheme = () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    localStorage.setItem("theme", root.dataset.theme);
    document.dispatchEvent(new Event("themechange"));
  };
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;

  // ---- suite nav ----
  UI.nav = async (el) => {
    const active = el.dataset.active || "";
    let products = [];
    try { products = await UI.api("/api/products"); } catch (e) { /* hub offline */ }
    const links = products.map((p) => {
      const cls = [p.slug === active ? "active" : "", p.live ? "" : "soon"].join(" ");
      return `<a class="${cls}" href="${p.live ? "/" + p.slug + "/" : "/#" + p.slug}" title="${UI.esc(p.title)}: ${UI.esc(p.tagline)}">${UI.esc(p.nav || p.title)}</a>`;
    }).join("");
    el.innerHTML = `<nav class="suite-nav"><div class="wrap">
      <a class="brand" href="/"><span class="logo">RA</span><span class="brand-name">Retail AI Portfolio</span></a>
      <div class="nav-links">${links}</div><div class="spacer"></div>
      <button class="icon-btn" title="Toggle theme" aria-label="Toggle theme" onclick="UI.toggleTheme()">◐</button></div></nav>`;
    const on = el.querySelector(".nav-links a.active");
    if (on) on.parentElement.scrollLeft = on.offsetLeft - on.parentElement.offsetLeft - 8;
  };

  // ---- components ----
  UI.tiles = (items) => `<div class="tiles">${items.map((t) => `
      <div class="tile fade-in"><div class="label">${UI.esc(t.label)}</div><div class="value">${UI.esc(t.value)}</div>
      ${t.delta != null ? `<div class="delta ${t.deltaClass ?? UI.deltaClass(t.deltaRaw)}">${UI.esc(t.delta)}</div>` : ""}
      ${t.sub ? `<div class="sub">${UI.esc(t.sub)}</div>` : ""}</div>`).join("")}</div>`;

  /** columns: [{key, label, num?, fmt?(v,row)}]; rows: objects */
  UI.table = (columns, rows, opts = {}) => {
    const head = columns.map((c) => `<th class="${c.num ? "num" : ""}">${UI.esc(c.label)}</th>`).join("");
    const body = rows.map((r) => `<tr class="${r.__total ? "total" : ""}">${columns.map((c) => {
      const v = r[c.key]; const s = c.fmt ? c.fmt(v, r) : v;
      return `<td class="${c.num ? "num" : ""}">${c.html ? s : UI.esc(s)}</td>`;
    }).join("")}</tr>`).join("");
    return `<div class="table-wrap" style="${opts.maxHeight ? `max-height:${opts.maxHeight}px` : ""}"><table class="data"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
  };

  /** Plotly wrapper with theme-aware layout. Re-renders on theme change.
      Pass traces/layout as functions when they read theme colors, so they are rebuilt too. */
  UI.plot = (el, tracesIn, layoutIn = {}, config = {}) => {
    const val = (v) => (typeof v === "function" ? v() : v);
    const draw = () => {
      const traces = val(tracesIn), layout = val(layoutIn);
      const pal = UI.palette();
      const base = {
        paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
        font: { family: UI.cssVar("--font"), color: UI.cssVar("--text-2"), size: 12 },
        margin: { l: 56, r: 16, t: 10, b: 40 }, colorway: pal, hovermode: "x unified",
        xaxis: { gridcolor: UI.cssVar("--border"), zeroline: false, linecolor: UI.cssVar("--border") },
        yaxis: { gridcolor: UI.cssVar("--border"), zeroline: false },
        legend: { orientation: "h", y: -0.18 },
      };
      const merged = { ...base, ...layout, xaxis: { ...base.xaxis, ...(layout.xaxis || {}) }, yaxis: { ...base.yaxis, ...(layout.yaxis || {}) } };
      Plotly.react(el, traces, merged, { displayModeBar: false, responsive: true, ...config });
    };
    draw();
    document.addEventListener("themechange", draw);
  };

  UI.init = () => {
    const nav = document.getElementById("suite-nav");
    if (nav) UI.nav(nav);
  };

  window.UI = UI;
})();
