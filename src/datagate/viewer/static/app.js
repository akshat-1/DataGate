// DataGate triage viewer. Vanilla JS, no external resources. All dataset/report text is inserted with
// textContent (never parsed as HTML) so sample text cannot inject markup.
(function () {
  "use strict";
  const TOKEN = document.querySelector('meta[name="dg-token"]').content;
  const SEVS = ["CRITICAL", "HIGH", "WARN", "INFO"];
  const state = { overview: null, findings: [], visible: [], sel: -1, ev: 0, pair: null,
                  suspects: [], susSel: 0, decisions: { exclude: {}, keep: {}, relabel: {} },
                  seq: 0 };  // bumped on every navigation; responses for an older seq are dropped
  let storeKey = "datagate-view";

  function api(path, opts) {
    opts = opts || {};
    opts.headers = Object.assign({ "X-DataGate-Token": TOKEN }, opts.headers || {});
    return fetch(path, opts).then(function (r) {
      if (!r.ok) { return r.json().then(function (j) { throw new Error(j.error || r.status); }); }
      return r.json();
    });
  }
  function el(tag, attrs, text) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === "class") e.className = attrs[k]; else e.setAttribute(k, attrs[k]);
    }
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); return node; }
  function toast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg; t.classList.remove("hidden");
    clearTimeout(toast.timer); toast.timer = setTimeout(function () { t.classList.add("hidden"); }, 2500);
  }
  function save() { try { localStorage.setItem(storeKey, JSON.stringify(state.decisions)); } catch (e) { /* private mode */ } }
  function load() {
    try {
      const d = JSON.parse(localStorage.getItem(storeKey) || "null");
      if (d && d.exclude && d.keep && d.relabel) state.decisions = d;
    } catch (e) { /* ignore */ }
  }
  function withToken(url) { return url + (url.indexOf("?") >= 0 ? "&" : "?") + "token=" + encodeURIComponent(TOKEN); }

  // ---- header & filters ------------------------------------------------------------------------
  function renderHeader(o) {
    document.getElementById("target").textContent = o.target;
    document.getElementById("target").title = o.target;
    document.getElementById("badge").textContent = o.coverage_badge || "";
    const c = clear(document.getElementById("counts"));
    SEVS.forEach(function (s) {
      const n = (o.counts_by_severity || {})[s] || 0;
      const span = el("span"); span.appendChild(el("b", { class: "sev sev-" + s }, s)); span.appendChild(document.createTextNode(n));
      c.appendChild(span);
    });
    document.getElementById("nsus").textContent = o.suspects ? "(" + o.suspects + ")" : "";
    const sf = clear(document.getElementById("sev-filters"));
    SEVS.forEach(function (s) {
      const lab = el("label"); const cb = el("input", { type: "checkbox", value: s }); cb.checked = true;
      cb.addEventListener("change", renderList); lab.appendChild(cb); lab.appendChild(document.createTextNode(" " + s));
      sf.appendChild(lab);
    });
    const cats = Array.from(new Set(o.findings.map(function (f) { return f.category; }))).sort();
    const sel = document.getElementById("cat");
    cats.forEach(function (c2) { sel.appendChild(el("option", { value: c2 }, c2)); });
  }

  function renderList() {
    const q = document.getElementById("q").value.toLowerCase();
    const cat = document.getElementById("cat").value;
    const sevs = Array.from(document.querySelectorAll("#sev-filters input:checked")).map(function (i) { return i.value; });
    state.visible = state.findings.filter(function (f) {
      return sevs.indexOf(f.severity) >= 0 && (!cat || f.category === cat) &&
        (!q || (f.rule_code + " " + f.summary).toLowerCase().indexOf(q) >= 0);
    });
    const list = clear(document.getElementById("list"));
    state.visible.forEach(function (f, i) {
      const li = el("li", { "data-i": i });
      li.appendChild(el("span", { class: "sev sev-" + f.severity }, f.severity));
      li.appendChild(el("span", { class: "rule" }, f.rule_code));
      li.appendChild(el("span", { class: "sum" }, f.summary));
      li.addEventListener("click", function () { select(i); });
      list.appendChild(li);
    });
    if (state.visible.length) select(Math.min(Math.max(state.sel, 0), state.visible.length - 1));
    else clear(document.getElementById("detail")).appendChild(el("p", { class: "muted" }, "No findings match."));
  }

  // ---- finding detail & pairs ------------------------------------------------------------------
  function select(i) {
    state.sel = i; state.ev = 0;
    document.querySelectorAll("#list li").forEach(function (li, k) { li.classList.toggle("sel", k === i); });
    const cur = document.querySelector("#list li.sel"); if (cur) cur.scrollIntoView({ block: "nearest" });
    const brief = state.visible[i];
    const seq = ++state.seq;
    api("/api/finding/" + encodeURIComponent(brief.finding_id)).then(function (f) {
      if (seq === state.seq) renderDetail(f);
    }).catch(function (e) { toast(e.message); });
  }

  function renderDetail(f) {
    const d = clear(document.getElementById("detail"));
    const h = el("h2"); h.appendChild(el("span", { class: "sev sev-" + f.severity }, f.severity));
    h.appendChild(document.createTextNode(f.rule_code)); d.appendChild(h);
    d.appendChild(el("p", null, f.summary));
    const kv = el("dl", { class: "kv" });
    [["category", f.category], ["basis", f.confidence_basis], ["affected", f.affected_count +
      (f.affected_ratio != null ? " (" + (100 * f.affected_ratio).toFixed(2) + "%)" : "")],
     ["fix", f.recommended_fix]].forEach(function (p) {
      if (p[1] === undefined || p[1] === null || p[1] === "") return;
      kv.appendChild(el("dt", null, p[0])); kv.appendChild(el("dd", null, p[1]));
    });
    d.appendChild(kv);
    (f.locations || []).forEach(function (loc) {
      d.appendChild(el("div", { class: "sid" }, loc.file + ":" + loc.line + (loc.snippet ? "  " + loc.snippet : "")));
    });
    const ev = f.evidence_samples || [];
    if (ev.length) {
      const nav = el("div", { class: "evnav" });
      const prev = el("button", null, "‹ prev"); const next = el("button", null, "next ›");
      const pos = el("span", { id: "evpos", class: "muted" });
      prev.addEventListener("click", function () { moveEv(-1); }); next.addEventListener("click", function () { moveEv(1); });
      nav.appendChild(prev); nav.appendChild(pos); nav.appendChild(next); d.appendChild(nav);
      d.appendChild(el("div", { id: "pairbox" }));
      loadPair(f.finding_id, state.ev);
    }
    if (f.details && Object.keys(f.details).length) {
      const det = el("details"); det.appendChild(el("summary", null, "details"));
      det.appendChild(el("pre", null, JSON.stringify(f.details, null, 2))); d.appendChild(det);
    }
  }

  function moveEv(delta) {
    const p = state.pair; if (!p) return;
    const n = Math.min(Math.max(state.ev + delta, 0), p.total - 1);
    if (n !== state.ev) { state.ev = n; loadPair(p.finding_id, n); }
  }

  function loadPair(fid, i) {
    const seq = ++state.seq;
    api("/api/pair/" + encodeURIComponent(fid) + "/" + i).then(function (p) {
      if (seq !== state.seq || !document.getElementById("pairbox")) return;  // stale response
      state.pair = p; renderPair(p);
    }).catch(function (e) { toast(e.message); });
  }

  function decisionOf(sid) {
    if (state.decisions.exclude[sid]) return "excluded";
    if (state.decisions.keep[sid]) return "kept";
    return "";
  }

  function side(s, title) {
    const box = el("div", { class: "side " + (s ? decisionOf(s.sample_id) : "") });
    box.appendChild(el("div", { class: "muted" }, title + (s && s.split ? " · " + s.split : "")));
    if (!s) { box.appendChild(el("div", { class: "muted" }, "—")); return box; }
    box.appendChild(el("div", { class: "sid" }, s.sample_id));
    const st = decisionOf(s.sample_id); if (st) box.appendChild(el("div", { class: "muted" }, st));
    if (s.is_text_file && s.media_url) {
      const t = el("div", { class: "text", "data-sid": s.sample_id }, "loading…"); box.appendChild(t);
      fetch(withToken(s.media_url)).then(function (r) { return r.text(); }).then(function (txt) {
        t.textContent = txt.slice(0, 20000); t.dataset.loaded = "1"; highlightTexts();
      });
    } else if (s.media_url || s.thumbnail) {
      box.appendChild(el("img", { src: s.media_url ? withToken(s.media_url) : s.thumbnail, alt: s.sample_id }));
    }
    return box;
  }

  function renderPair(p) {
    document.getElementById("evpos").textContent = "evidence " + (p.index + 1) + " / " + p.total;
    const box = clear(document.getElementById("pairbox"));
    if (p.detail) box.appendChild(el("div", { class: "text" }, p.detail));
    const grid = el("div", { class: "pair" });
    grid.appendChild(side(p.related, "related"));
    grid.appendChild(side(p.sample, "sample"));
    box.appendChild(grid);
    const a = p.related, b = p.sample;
    const srcA = a && !a.is_text_file && (a.media_url ? withToken(a.media_url) : a.thumbnail);
    const srcB = b && !b.is_text_file && (b.media_url ? withToken(b.media_url) : b.thumbnail);
    if (srcA && srcB) {  // overlay slider: drag to compare the two images
      const cmp = el("div", { class: "compare" });
      const base = el("img", { src: srcA, alt: "related" });
      const topWrap = el("div", { class: "top" }); const top = el("img", { src: srcB, alt: "sample" });
      topWrap.appendChild(top); cmp.appendChild(base); cmp.appendChild(topWrap);
      const slider = el("input", { type: "range", min: "0", max: "100", value: "50", "aria-label": "compare" });
      const setClip = function () { topWrap.style.clipPath = "inset(0 0 0 " + slider.value + "%)"; };
      slider.addEventListener("input", setClip); setClip();
      box.appendChild(el("div", { class: "muted" }, "overlay (drag to compare)"));
      box.appendChild(cmp); box.appendChild(slider);
    }
  }

  // Word-level highlight of tokens that differ between two loaded text samples.
  function highlightTexts() {
    const nodes = Array.from(document.querySelectorAll("#pairbox .text[data-loaded]"));
    if (nodes.length !== 2) return;
    const words = nodes.map(function (n) { return n.textContent.split(/(\s+)/); });
    const sets = words.map(function (w) { return new Set(w); });
    nodes.forEach(function (n, k) {
      const other = sets[1 - k]; clear(n);
      words[k].forEach(function (w) {
        if (/^\s+$/.test(w) || other.has(w)) n.appendChild(document.createTextNode(w));
        else n.appendChild(el("mark", null, w));
      });
    });
  }

  function decide(kind) {
    const p = state.pair; if (!p || !p.sample) return;
    const sid = p.sample.sample_id;
    delete state.decisions.exclude[sid]; delete state.decisions.keep[sid];
    if (kind === "exclude") state.decisions.exclude[sid] = { split: p.sample.split, reason: p.rule_code + " " + p.finding_id };
    else state.decisions.keep[sid] = true;
    save(); renderPair(p); toast((kind === "exclude" ? "exclude " : "keep ") + sid);
    if (state.ev < p.total - 1) moveEv(1);
  }

  // ---- label suspects --------------------------------------------------------------------------
  function renderSuspects() {
    const body = clear(document.getElementById("sus"));
    state.suspects.forEach(function (r, i) {
      const tr = el("tr", { class: i === state.susSel ? "sel" : "" });
      const dec = state.decisions.relabel[r.sample_id] ? "relabel → " + r.suggested :
        state.decisions.exclude[r.sample_id] ? "exclude" : state.decisions.keep[r.sample_id] ? "keep" : "";
      [i + 1, r.sample_id, r.split, r.given, r.suggested, r.p_given != null ? Number(r.p_given).toFixed(3) : "", dec]
        .forEach(function (v) { tr.appendChild(el("td", null, v)); });
      tr.addEventListener("click", function () { state.susSel = i; renderSuspects(); });
      body.appendChild(tr);
    });
    const cur = document.querySelector("#sus tr.sel"); if (cur) cur.scrollIntoView({ block: "nearest" });
  }

  function decideSuspect(kind) {
    const r = state.suspects[state.susSel]; if (!r) return;
    const sid = r.sample_id;
    delete state.decisions.relabel[sid]; delete state.decisions.exclude[sid]; delete state.decisions.keep[sid];
    if (kind === "relabel") state.decisions.relabel[sid] = { split: r.split, given: r.given, suggested: r.suggested };
    else if (kind === "exclude") state.decisions.exclude[sid] = { split: r.split, reason: "SUSPECTED_LABEL_ERROR" };
    else state.decisions.keep[sid] = true;
    save(); state.susSel = Math.min(state.susSel + 1, state.suspects.length - 1); renderSuspects();
  }

  // ---- charts (inline SVG) -----------------------------------------------------------------------
  function svg(tag, attrs, text) {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = String(text);
    return e;
  }
  function renderCharts(o) {
    const root = clear(document.getElementById("charts"));
    const splits = (o.dataset && o.dataset.splits) || [];
    if (!splits.length) { root.appendChild(el("p", { class: "muted" }, "No dataset summary in this report.")); return; }
    splits.forEach(function (s) {
      const entries = Object.entries(s.label_counts || {}).sort(function (a, b) { return b[1] - a[1]; }).slice(0, 40);
      const wrap = el("div", { class: "chart" });
      wrap.appendChild(el("h3", null, s.name + " — " + s.samples + " samples"));
      if (!entries.length) { wrap.appendChild(el("p", { class: "muted" }, "no labels")); root.appendChild(wrap); return; }
      const max = Math.max.apply(null, entries.map(function (e) { return e[1]; }));
      const rowH = 18, w = 640, labelW = 160;
      const g = svg("svg", { width: w, height: entries.length * rowH + 4, role: "img",
        "aria-label": "label distribution of " + s.name });
      entries.forEach(function (e, i) {
        const y = i * rowH + 2, bw = Math.max(1, (w - labelW - 70) * e[1] / max);
        g.appendChild(svg("text", { x: labelW - 6, y: y + 12, "text-anchor": "end", "font-size": 11, fill: "currentColor" },
          e[0].length > 24 ? e[0].slice(0, 23) + "…" : e[0]));
        g.appendChild(svg("rect", { x: labelW, y: y + 2, width: bw, height: rowH - 6, fill: "#2f5bd3", rx: 2 }));
        g.appendChild(svg("text", { x: labelW + bw + 4, y: y + 12, "font-size": 11, fill: "currentColor" }, e[1]));
      });
      wrap.appendChild(g); root.appendChild(wrap);
    });
  }

  // ---- export -------------------------------------------------------------------------------------
  function exportDecisions() {
    const d = state.decisions;
    const body = {
      exclude: Object.keys(d.exclude).map(function (sid) { return { sample_id: sid, split: d.exclude[sid].split, reason: d.exclude[sid].reason }; }),
      relabel: Object.keys(d.relabel).map(function (sid) { const r = d.relabel[sid]; return { sample_id: sid, split: r.split, given: r.given, suggested: r.suggested }; }),
    };
    api("/api/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      .then(function (r) {
        const n = function (k, word) { return k + " " + word + (k === 1 ? "" : "s"); };
        toast("wrote " + n(r.excluded, "exclusion") + ", " + n(r.relabelled, "relabel"));
      })
      .catch(function (e) { toast("export failed: " + e.message); });
  }

  // ---- tabs & keys --------------------------------------------------------------------------------
  let tab = "findings";
  function showTab(name) {
    tab = name;
    document.querySelectorAll(".tab").forEach(function (b) { b.classList.toggle("active", b.dataset.tab === name); });
    ["findings", "suspects", "charts"].forEach(function (t) { document.getElementById("tab-" + t).classList.toggle("hidden", t !== name); });
  }
  document.querySelectorAll(".tab").forEach(function (b) { b.addEventListener("click", function () { showTab(b.dataset.tab); }); });
  document.getElementById("export").addEventListener("click", exportDecisions);
  document.getElementById("q").addEventListener("input", renderList);
  document.getElementById("cat").addEventListener("change", renderList);
  document.addEventListener("keydown", function (e) {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
    if (tab === "findings") {
      if (e.key === "j" && state.sel < state.visible.length - 1) select(state.sel + 1);
      else if (e.key === "k" && state.sel > 0) select(state.sel - 1);
      else if (e.key === "n") moveEv(1);
      else if (e.key === "p") moveEv(-1);
      else if (e.key === "a") decide("exclude");
      else if (e.key === "r") decide("keep");
    } else if (tab === "suspects") {
      if (e.key === "j") { state.susSel = Math.min(state.susSel + 1, state.suspects.length - 1); renderSuspects(); }
      else if (e.key === "k") { state.susSel = Math.max(state.susSel - 1, 0); renderSuspects(); }
      else if (e.key === "a") decideSuspect("relabel");
      else if (e.key === "x") decideSuspect("exclude");
      else if (e.key === "r") decideSuspect("keep");
    }
  });

  api("/api/findings").then(function (o) {
    state.overview = o; state.findings = o.findings;
    storeKey = "datagate-view:" + o.target + ":" + o.generated_at;
    load(); renderHeader(o); renderList(); renderCharts(o);
    return api("/api/labels/suspects");
  }).then(function (s) { state.suspects = s.suspects || []; renderSuspects(); })
    .catch(function (e) { toast("failed to load report: " + e.message); });
})();
