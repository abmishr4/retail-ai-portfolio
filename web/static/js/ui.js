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

  UI.id = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");   // names one conversation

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

  // ---- suite nav ---- (links are written here, so the menu works before any data arrives)
  const WORK = [
    ["next-purchase", "Next Purchase", "Win back repeat sales before they slip"],
    ["analyst", "Analyst Agent", "Ask why a number moved"],
    ["analytics", "Retail Reports", "Find sales missing from the website"],
    ["also-bought", "Also Bought", "What to show next to each product"],
    ["category-search", "Category and Search", "Send every search to the right page"],
    ["demand-forecast", "Demand Forecast", "Plan 120 days of sales"],
    ["fulfillment-forecast", "Fulfillment Forecast", "Plan online shipments by store"],
  ];
  const LOGO = `<svg class="mark" viewBox="102 345 1081 563" aria-hidden="true"><path fill="currentColor" fill-rule="evenodd" d="M102 908 417 345H655L841 615 1031 345H1183V908H1031V576L839 840 659 580V908H505V763H320L242 908ZM471 473 372 670H559V664Z"/><path fill="currentColor" d="M372 670H559V763H320Z"/></svg>`;
  UI.nav = (el) => {
    const active = el.dataset.active || "", reach = el.innerHTML;   // the server may put contact icons here (web/site_mode.py)
    el.innerHTML = `<nav class="suite-nav" aria-label="Main"><div class="wrap">
      <a class="brand" href="/">${LOGO}Abhishek Mishra</a>
      <details class="menu"><summary>Work</summary><div class="menu-list"><a href="/work/">All work<span>Results, demos and the calls I made</span></a>${WORK.map(([slug, name, line]) =>
        `<a class="${slug === active ? "active" : ""}" href="/${slug}/">${name}<span>${line}</span></a>`).join("")}
        <a href="/about-data/">About the data<span>How the sample retailer works</span></a><a class="phone" href="/work/#about">About<span>Background and education</span></a></div></details>
      <a class="link opt" href="/analyst/">Analyst Agent</a><a class="link opt" href="/work/#about">About</a>${reach}
      <button class="icon-btn" title="Switch light or dark" aria-label="Switch light or dark" data-theme-toggle>
        <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" stroke-width="1.3"/><path d="M8 1.500a6.500 6.500 0 0 1 0 13z" fill="currentColor"/></svg></button></div></nav>` + (active === "work" || active === "analyst" ? "" : `
      <div class="wrap small muted disclosure" style="padding-block:10px">Rebuilt from my professional work using fictional data as of November 28, 2026. Working code and models, adaptable to other industries, data and platforms. <a href="/about-data/">About the data</a></div>`);   // the work page says this beside its demos, the analyst under its question box
    el.querySelector("[data-theme-toggle]").addEventListener("click", UI.toggleTheme);
    const menu = el.querySelector(".menu"), narrow = matchMedia("(max-width: 720px)");   // on a phone the word "Work" becomes two lines, so it is named for screen readers
    const named = () => { const s = menu.querySelector("summary"); if (narrow.matches) s.setAttribute("aria-label", "Menu"); else s.removeAttribute("aria-label"); }; named(); narrow.addEventListener("change", named);
    document.addEventListener("click", (e) => { if (!menu.contains(e.target)) menu.open = false; });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && menu.open) { menu.open = false; menu.querySelector("summary").focus(); } });
  };

  // ---- product pictures ----
  const ICON = [[/sneaker|shoe care/i, "shoe"], [/boots|sandals/i, "footprints"], [/socks/i, "footprints"], [/bottoms/i, "pants"],
    [/tops|polos|dresses|fleece/i, "shirt"], [/jackets|outerwear/i, "wind"], [/rainwear/i, "umbrella"], [/coffee/i, "coffee"], [/filters/i, "droplets"],
    [/cleaning/i, "spray-can"], [/cookware/i, "cooking-pot"], [/utensils/i, "utensils"], [/appliances/i, "microwave"], [/bedding|pillows/i, "bed"],
    [/towels/i, "bath"], [/decor/i, "frame"], [/candles/i, "lamp"], [/storage/i, "archive"], [/grill/i, "flame"], [/furniture/i, "armchair"],
    [/lighting/i, "lightbulb"], [/planters/i, "flower-2"], [/fertilizer/i, "sprout"], [/garden|snow/i, "shovel"], [/coolers/i, "refrigerator"], [/heaters/i, "heater"]];
  const PHOTOS = new Set("bath-towels bedding candles cleaning-supplies coffee-and-tea cookware coolers dresses fleece garden-tools grill-accessories grill-fuel grills jackets kids-bottoms kids-outerwear kids-sandals kids-sneakers kids-tops kitchen-utensils lawn-fertilizer mens-boots mens-bottoms mens-polos mens-sandals mens-sneakers mens-tops outdoor-lighting patio-decor patio-furniture patio-heaters pillows planters rainwear shoe-care small-appliances snow-tools socks storage wall-decor water-filters womens-boots womens-bottoms womens-sandals womens-sneakers womens-tops".split(" "));
  const icon = (cls) => `<svg><use href="/static/img/icons.svg#${(ICON.find(([re]) => re.test(cls)) || [0, "package"])[1]}"/></svg>`;
  UI.pic = (cls) => {   // a photo of the product type, or an icon where there is none
    const name = cls.toLowerCase().replace(/&amp;|&/g, "and").replace(/[^a-z]+/g, "-");
    return `<div class="pic" aria-hidden="true">${PHOTOS.has(name) ? `<img src="/static/img/products/${name}.webp" width="480" height="360" alt="" loading="lazy">` : icon(cls)}</div>`;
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

  /** Loads the chart library on first use, so a slow download never holds up a page. */
  let plotly;
  const loadPlotly = () => plotly ||= window.Plotly ? Promise.resolve() : new Promise((ok, fail) => {
    const s = document.createElement("script");
    s.src = "https://cdn.plot.ly/plotly-2.35.2.min.js"; s.onload = ok;
    // The browser refuses the file if its contents ever differ from the version checked here.
    s.integrity = "sha384-cCVCZkAjYNxaYKbM8lsArLznDF/SvMFr1jcZrvOpSTCa0W40ZAdLzHCEulnUa5i7"; s.crossOrigin = "anonymous";
    s.onerror = () => { plotly = null; fail(new Error("chart library")); };
    document.head.append(s);
  });

  /** Plotly wrapper with theme-aware layout. Resolves with the element once drawn. Re-renders on theme change.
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
    return loadPlotly().then(() => {
      draw();
      if (el.themeDraw) document.removeEventListener("themechange", el.themeDraw);
      document.addEventListener("themechange", el.themeDraw = draw);
      return el;
    }, () => { el.innerHTML = '<p class="muted small">The chart could not load. The numbers are in the table.</p>'; return el; });
  };

  UI.init = () => {
    const nav = document.getElementById("suite-nav");
    if (nav) UI.nav(nav);
  };

  window.UI = UI;
})();
