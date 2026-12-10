"use strict";
(() => {
  const TOKEN = document.querySelector('meta[name="datagate-token"]').content;
  const $ = (id) => document.getElementById(id);
  const SEVS = ["CRITICAL", "HIGH", "WARN", "INFO"];
  const SEV_TEXT = { CRITICAL: "Critical", HIGH: "High", WARN: "Warning", INFO: "Info" };
  const CATS = {
    integrity: "File & data integrity", leakage: "Leakage & duplicates", distribution: "Labels & distribution",
    pipeline_code: "Training code", loader_runtime: "DataLoader runtime", remote_coverage: "Remote coverage",
  };
  let RULES = {};
  let source = "folder";
  let currentJob = null;
  let currentReport = null;
  let pollTimer = null;

  // ---------- helpers ----------
  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else if (k === "style") n.style.cssText = v; // CSSOM: allowed by the strict CSP, unlike style attributes
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? "" : v);
    }
    for (const k of kids.flat()) if (k != null && k !== false) n.append(k instanceof Node ? k : document.createTextNode(String(k)));
    return n;
  }
  async function api(path, opts = {}) {
    const res = await fetch(path, { ...opts, headers: { "X-DataGate-Token": TOKEN, ...(opts.headers || {}) } });
    let body = null;
    try { body = await res.json(); } catch (e) { body = null; }
    if (!res.ok) throw new Error((body && body.error) || `request failed (${res.status})`);
    return body;
  }
  const fmtInt = (n) => (n == null ? "–" : Number(n).toLocaleString());
  function fmtBytes(n) {
    if (n == null) return "–";
    const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0; let x = n;
    while (x >= 1024 && i < u.length - 1) { x /= 1024; i++; }
    return `${x.toFixed(x < 10 && i ? 1 : 0)} ${u[i]}`;
  }
  const pct = (r) => (r == null ? "" : `${(r * 100).toFixed(r < 0.01 ? 2 : 1)}%`);
  function show(id) { for (const s of ["welcome", "running", "failed", "results"]) $(s).classList.toggle("hidden", s !== id); }
  function formError(msg) { const e = $("form-error"); e.textContent = msg || ""; e.classList.toggle("hidden", !msg); }

  // ---------- source tabs ----------
  function setSource(src) {
    source = src;
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.src === src));
    document.querySelectorAll(".src-pane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== src));
    document.querySelectorAll(".data-only").forEach((n) => n.classList.toggle("hidden", src === "code"));
    document.querySelectorAll(".link-only").forEach((n) => n.classList.toggle("hidden", src !== "link"));
    document.querySelectorAll(".code-only-opt").forEach((n) => n.classList.toggle("hidden", src !== "code"));
    $("run-btn").textContent = src === "code" ? "Check code" : "Run audit";
    scheduleDetect();
  }
  document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => setSource(b.dataset.src)));
  document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
    $("link-input").value = c.dataset.example; $("link-input").focus(); $("link-input").select(); scheduleDetect();
  }));

  // ---------- detection hint ----------
  let detectTimer = null;
  function targetValue() { return source === "folder" ? $("folder-input").value.trim() : source === "link" ? $("link-input").value.trim() : ""; }
  function scheduleDetect() { clearTimeout(detectTimer); detectTimer = setTimeout(runDetect, 300); }
  async function runDetect() {
    const box = $("detect"); const t = targetValue();
    if (!t) { box.classList.add("hidden"); return; }
    try {
      const d = await api(`/api/detect?target=${encodeURIComponent(t)}`);
      box.className = `detect ${d.ok ? "ok" : "bad"}`;
      box.textContent = d.ok ? `✓ Detected: ${d.label}` : `✕ ${d.message}`;
    } catch (e) { box.classList.add("hidden"); }
  }
  ["folder-input", "link-input"].forEach((id) => $(id).addEventListener("input", scheduleDetect));

  // ---------- folder browser ----------
  let browseTarget = null; let browseData = null; let browseSel = null;
  async function openBrowser(inputId) {
    browseTarget = inputId;
    $("browser").classList.remove("hidden");
    await loadDir($(inputId).value.trim() || "");
  }
  async function loadDir(path) {
    $("browser-error").classList.add("hidden");
    try {
      browseData = await api(`/api/browse?path=${encodeURIComponent(path)}`);
      browseSel = null;
      renderDir();
    } catch (e) {
      $("browser-error").textContent = e.message; $("browser-error").classList.remove("hidden");
      if (!browseData) { browseData = await api("/api/browse"); renderDir(); }
    }
  }
  function joinPath(dir, name) { const s = browseData.sep; return dir.endsWith(s) ? dir + name : dir + s + name; }
  function renderDir() {
    const d = browseData; const showHidden = $("browser-hidden").checked;
    $("browser-path").value = d.path;
    $("browser-up").disabled = !d.parent;
    const roots = $("browser-roots");
    if (d.roots.length > 1) {
      roots.replaceChildren(...d.roots.map((r) => el("option", { value: r, text: r, selected: d.path.startsWith(r) || null })));
      roots.classList.remove("hidden");
    }
    const list = $("browser-list"); list.replaceChildren();
    const dirs = d.dirs.filter((x) => showHidden || !x.hidden);
    const files = d.files.filter((x) => showHidden || !x.hidden);
    for (const x of dirs) {
      const li = el("li", { class: "dir", title: "Double-click to open" }, el("span", {}, `📁 ${x.name}`));
      li.addEventListener("click", () => selectEntry(li, joinPath(d.path, x.name)));
      li.addEventListener("dblclick", () => loadDir(joinPath(d.path, x.name)));
      list.append(li);
    }
    for (const x of files) {
      const li = el("li", { class: "file" }, el("span", {}, `📄 ${x.name}`), el("span", { class: "sz" }, fmtBytes(x.size)));
      li.addEventListener("click", () => selectEntry(li, joinPath(d.path, x.name)));
      li.addEventListener("dblclick", () => { selectEntry(li, joinPath(d.path, x.name)); useSelection(); });
      list.append(li);
    }
    if (!dirs.length && !files.length) list.append(el("li", { class: "file" }, "(empty folder)"));
    if (d.truncated) list.append(el("li", { class: "file" }, "… more entries not shown"));
    $("browser-select").textContent = "Use this folder";
  }
  function selectEntry(li, path) {
    document.querySelectorAll("#browser-list li").forEach((n) => n.classList.remove("sel"));
    li.classList.add("sel"); browseSel = path;
    $("browser-select").textContent = li.classList.contains("dir") ? "Use selected folder" : "Use selected file";
  }
  function useSelection() {
    $(browseTarget).value = browseSel || browseData.path;
    $("browser").classList.add("hidden");
    scheduleDetect();
  }
  document.querySelectorAll("[data-browse]").forEach((b) => b.addEventListener("click", () => openBrowser(b.dataset.browse)));
  $("browser-close").addEventListener("click", () => $("browser").classList.add("hidden"));
  $("browser").addEventListener("click", (e) => { if (e.target === $("browser")) $("browser").classList.add("hidden"); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("browser").classList.add("hidden"); });
  $("browser-up").addEventListener("click", () => browseData.parent && loadDir(browseData.parent));
  $("browser-home").addEventListener("click", () => loadDir(browseData.home));
  $("browser-roots").addEventListener("change", (e) => loadDir(e.target.value));
  $("browser-go").addEventListener("click", () => loadDir($("browser-path").value));
  $("browser-path").addEventListener("keydown", (e) => { if (e.key === "Enter") loadDir($("browser-path").value); });
  $("browser-hidden").addEventListener("change", renderDir);
  $("browser-select").addEventListener("click", useSelection);

  // ---------- run ----------
  function collect() {
    const v = (id) => $(id).value.trim();
    const preset = v("preset");
    if (source === "code") return { mode: "code", code: v("code-only-input"), preset, target_columns: v("target-columns") };
    const body = {
      mode: "dataset", target: targetValue(), preset, splits: v("splits"), code: v("code-input"),
      label_column: v("label-column"), text_column: v("text-column"), group_column: v("group-column"),
      time_column: v("time-column"), semantic: $("semantic").checked,
    };
    if (source === "link") Object.assign(body, {
      remote_mode: v("remote-mode"), max_samples: v("max-samples"), max_download_mb: v("max-mb"), anon: $("anon").checked,
    });
    return body;
  }
  async function startRun() {
    formError("");
    const body = collect();
    if (body.mode === "dataset" && !body.target) { formError(source === "link" ? "Paste a dataset link first." : "Choose a dataset folder or file first."); return; }
    if (body.mode === "code" && !body.code) { formError("Choose a folder or .py file with training code first."); return; }
    $("run-btn").disabled = true;
    try {
      const job = await api("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      await refreshHistory();
      openJob(job.id);
    } catch (e) { formError(e.message); }
    finally { $("run-btn").disabled = false; }
  }
  $("run-btn").addEventListener("click", startRun);
  ["folder-input", "link-input", "code-only-input"].forEach((id) => $(id).addEventListener("keydown", (e) => { if (e.key === "Enter") startRun(); }));

  // ---------- history ----------
  function statusChip(j) {
    if (j.status === "done") {
      const c = (j.summary && j.summary.counts) || {};
      const bad = (c.CRITICAL || 0) + (c.HIGH || 0);
      if (bad) return el("span", { class: "sev HIGH" }, `${bad} serious`);
      if (j.summary && j.summary.findings) return el("span", { class: "sev WARN" }, `${j.summary.findings} findings`);
      return el("span", { class: "sev INFO" }, "clean");
    }
    if (j.status === "error") return el("span", { class: "sev CRITICAL" }, "failed");
    return el("span", { class: "sev INFO" }, j.status === "queued" ? "queued" : "running…");
  }
  async function refreshHistory() {
    const jobs = await api("/api/jobs");
    const ul = $("history"); ul.replaceChildren();
    if (!jobs.length) { ul.append(el("li", { class: "empty" }, "No runs yet.")); return jobs; }
    for (const j of jobs) {
      const when = new Date(j.created * 1000).toLocaleTimeString();
      const li = el("li", { class: currentJob === j.id ? "sel" : null, title: j.title },
        el("div", { class: "h-title" }, j.title),
        el("div", { class: "h-meta" }, statusChip(j), el("span", {}, when)));
      li.addEventListener("click", () => openJob(j.id));
      ul.append(li);
    }
    return jobs;
  }

  async function openJob(id) {
    currentJob = id;
    clearTimeout(pollTimer);
    document.querySelectorAll("#history li").forEach((li) => li.classList.remove("sel"));
    let job;
    try { job = await api(`/api/jobs/${id}`); } catch (e) { formError(e.message); return; }
    if (currentJob !== id) return;
    if (job.status === "queued" || job.status === "running") {
      $("running-title").textContent = job.status === "queued" ? `Waiting for the previous run… (${job.title})` : `Running: ${job.title}`;
      $("running-elapsed").textContent = Math.round(job.elapsed);
      show("running");
      pollTimer = setTimeout(() => openJob(id), 800);
      return;
    }
    refreshHistory();
    if (job.status === "error") {
      $("failed-msg").textContent = job.error || "Unknown error";
      $("failed-hint").textContent = job.hint ? `→ ${job.hint}` : "";
      show("failed");
      return;
    }
    renderReport(job);
  }

  // ---------- results ----------
  function renderReport(job) {
    const r = job.report; currentReport = r;
    $("res-title").textContent = job.title;
    $("res-target").textContent = r.target;
    for (const f of ["html", "json", "sarif"]) $(`dl-${f}`).href = `/api/jobs/${job.id}/download?format=${f}&token=${encodeURIComponent(TOKEN)}`;

    const counts = r.counts_by_severity || {};
    const crit = counts.CRITICAL || 0; const high = counts.HIGH || 0; const warn = counts.WARN || 0; const info = counts.INFO || 0;
    const v = $("verdict"); v.replaceChildren();
    let cls; let icon; let title; let text;
    if (crit || high) {
      cls = "bad"; icon = "⛔"; title = `${crit + high} serious problem${crit + high > 1 ? "s" : ""} found`;
      text = "Fix the critical and high findings below before training: they can silently inflate or break your results.";
    } else if (warn) {
      cls = "warn"; icon = "⚠️"; title = `No serious problems · ${warn} warning${warn > 1 ? "s" : ""}`;
      text = "Nothing blocking, but review the warnings below.";
    } else {
      cls = "ok"; icon = "✅"; title = "No problems found";
      text = r.coverage_badge === "Code Only" ? "The code checks found none of the training-pipeline bugs DataGate looks for." : "DataGate found none of the issues it checks for.";
    }
    if (r.coverage_badge === "Remote Bounded Sample" || r.coverage_badge === "Local Bounded Sample") text += " Results come from a sample of the data, not every file.";
    if (r.coverage_badge === "Metadata Only") text += " Only metadata was inspected (no samples were read).";
    v.className = `verdict ${cls}`;
    v.append(el("div", { class: "v-icon" }, icon), el("div", {}, el("div", { class: "v-title" }, title), el("div", {}, text)));

    const tiles = $("tiles"); tiles.replaceChildren();
    const tile = (num, lbl, c) => el("div", { class: `tile ${c || ""}` }, el("div", { class: "t-num" }, num), el("div", { class: "t-lbl" }, lbl));
    tiles.append(tile(crit, "Critical", "crit"), tile(high, "High", "high"), tile(warn, "Warnings", "warn"), tile(info, "Info", "info"));
    if (r.coverage_badge === "Code Only") tiles.append(tile(fmtInt(r.code_files_scanned), "Python files checked"));
    else {
      tiles.append(tile(fmtInt(r.dataset.total_samples), "Samples scanned"));
      if (r.code_files_scanned != null) tiles.append(tile(fmtInt(r.code_files_scanned), "Python files checked"));
    }

    renderDataset(r);
    renderLabels(r);
    renderFilters(r);
    renderFindings();
    const notes = [...new Set([...(r.dataset.inferences || []), ...((r.manifest && r.manifest.inferences) || [])])];
    if (r.remote && r.remote.coverage_note) notes.unshift(r.remote.coverage_note);
    $("notes").replaceChildren(...notes.map((n) => el("li", {}, n)));
    $("notes-card").classList.toggle("hidden", !notes.length);
    show("results");
  }

  function badgeClass(b) { return b.includes("Full") ? "full" : b.includes("Bounded") ? "bounded" : "meta"; }
  function renderDataset(r) {
    const box = $("dataset-info"); box.replaceChildren();
    const rows = [];
    const add = (k, v) => v != null && v !== "" && rows.push(el("tr", {}, el("th", {}, k), el("td", {}, v)));
    add("Coverage", el("span", { class: `badge ${badgeClass(r.coverage_badge)}` }, r.coverage_badge));
    if (r.coverage_badge !== "Code Only") {
      add("Source", r.dataset.provider);
      add("Data type", r.dataset.modality);
      add("Samples", fmtInt(r.dataset.total_samples));
      const cols = Object.entries(r.dataset.columns || {}).filter(([, c]) => c).map(([k, c]) => `${k.replace(/_column$/, "")}: ${c}`);
      if (cols.length) add("Columns used", cols.join(" · "));
    }
    if (r.remote) {
      add("Downloaded", `${fmtBytes(r.remote.bytes_transferred)}${r.remote.total_remote_bytes ? ` of ${fmtBytes(r.remote.total_remote_bytes)}` : ""}`);
      add("Complete scan", r.remote.is_complete_scan ? "yes" : "no (sampled)");
    }
    if (r.code_files_scanned != null) add("Python files checked", fmtInt(r.code_files_scanned));
    add("Check depth", r.preset);
    if (r.perf && r.perf.total_seconds != null) add("Time", `${Number(r.perf.total_seconds).toFixed(1)} s`);
    box.append(el("table", { class: "kv" }, el("tbody", {}, rows)));
    const splits = r.dataset.splits || [];
    if (splits.length) {
      box.append(el("table", { class: "splits" },
        el("thead", {}, el("tr", {}, el("th", {}, "Split"), el("th", {}, "Samples"), el("th", {}, "Classes"), el("th", {}, "Type"))),
        el("tbody", {}, splits.map((s) => el("tr", {}, el("td", {}, s.name), el("td", {}, fmtInt(s.samples)),
          el("td", {}, Object.keys(s.label_counts || {}).length || "–"), el("td", {}, s.modality || "–"))))));
    }
  }

  function renderLabels(r) {
    const card = $("labels-card"); const box = $("labels"); box.replaceChildren();
    const splits = (r.dataset.splits || []).filter((s) => Object.keys(s.label_counts || {}).length);
    card.classList.toggle("hidden", !splits.length);
    if (!splits.length) return;
    const tabs = el("div", { class: "split-tabs" }); const bars = el("div", { class: "bars" });
    const draw = (s) => {
      tabs.querySelectorAll("button").forEach((b) => b.classList.toggle("primary", b.dataset.split === s.name));
      const entries = Object.entries(s.label_counts).sort((a, b) => b[1] - a[1]);
      const top = entries.slice(0, 15); const max = top.length ? top[0][1] : 1; const total = entries.reduce((a, [, n]) => a + n, 0);
      bars.replaceChildren(...top.map(([name, n]) => el("div", { class: "bar-row", title: `${name}: ${n} (${pct(n / total)})` },
        el("span", { class: "bar-name" }, name),
        el("span", { class: "bar-track" }, el("span", { class: "bar-fill", style: `width:${Math.max(2, (100 * n) / max)}%; display:block` })),
        el("span", { class: "bar-n" }, fmtInt(n)))));
      if (entries.length > top.length) bars.append(el("div", { class: "muted small" }, `+ ${entries.length - top.length} more classes`));
    };
    if (splits.length > 1) for (const s of splits) tabs.append(el("button", { class: "btn sm", type: "button", "data-split": s.name, onclick: () => draw(s) }, s.name));
    box.append(tabs, bars);
    draw(splits[0]);
  }

  function renderFilters(r) {
    const sel = $("f-category"); const cur = sel.value;
    const cats = [...new Set(r.findings.map((f) => f.category))];
    sel.replaceChildren(el("option", { value: "" }, "All categories"), ...cats.map((c) => el("option", { value: c, selected: c === cur || null }, CATS[c] || c)));
  }
  ["f-search", "f-category", "f-info"].forEach((id) => $(id).addEventListener("input", renderFindings));

  function renderFindings() {
    const r = currentReport; if (!r) return;
    const box = $("findings"); box.replaceChildren();
    const q = $("f-search").value.trim().toLowerCase(); const cat = $("f-category").value; const showInfo = $("f-info").checked;
    const all = r.findings;
    const list = all.filter((f) => (showInfo || f.severity !== "INFO") && (!cat || f.category === cat) &&
      (!q || `${f.rule_code} ${f.summary} ${(RULES[f.rule_code] || {}).title || ""}`.toLowerCase().includes(q)));
    if (!all.length) { box.append(el("div", { class: "no-findings" }, "🎉 No findings.")); return; }
    if (!list.length) {
      const hiddenInfo = all.filter((f) => f.severity === "INFO").length;
      box.append(el("div", { class: "no-findings" }, hiddenInfo && !showInfo && !q && !cat ? `Only informational notes (${hiddenInfo}). Tick "Show info" to see them.` : "No findings match the filters."));
      return;
    }
    for (const sev of SEVS) {
      const group = list.filter((f) => f.severity === sev);
      if (!group.length) continue;
      const g = el("div", { class: "sev-group" }, el("div", { class: "sev-head", style: `color:var(--${{ CRITICAL: "crit", HIGH: "high", WARN: "warn", INFO: "info" }[sev]})` }, `${SEV_TEXT[sev]} · ${group.length}`));
      group.forEach((f, i) => g.append(renderFinding(f, sev !== "INFO" && list.length <= 3 && i === 0)));
      box.append(g);
    }
  }

  function renderFinding(f, open) {
    const rule = RULES[f.rule_code] || {};
    const meta = [];
    if (f.affected_count) meta.push(`${fmtInt(f.affected_count)} affected${f.affected_ratio != null ? ` (${pct(f.affected_ratio)})` : ""}`);
    if (f.confidence_basis === "bounded_estimate") meta.push("estimated from sample");
    const scope = [];
    if (f.scope && f.scope.splits && f.scope.splits.length) scope.push(`splits: ${f.scope.splits.join(", ")}`);
    if (f.scope && f.scope.column) scope.push(`column: ${f.scope.column}`);
    if (f.scope && f.scope.file) scope.push(`file: ${f.scope.file}`);
    const body = el("div", { class: "f-body" });
    if (rule.description) body.append(el("div", {}, el("h4", {}, "What this means"), el("div", {}, rule.description)));
    if (scope.length) body.append(el("div", { class: "muted small" }, scope.join(" · ")));
    if (f.locations && f.locations.length) {
      body.append(el("div", {}, el("h4", {}, "Where in the code"),
        f.locations.map((l) => el("div", { class: "loc" }, el("div", { class: "mono" }, `${l.file}:${l.line}${l.col ? `:${l.col}` : ""}`),
          l.snippet ? el("pre", { class: "mono" }, l.snippet) : null))));
    }
    if (f.evidence_samples && f.evidence_samples.length) {
      const evs = f.evidence_samples.slice(0, 12);
      body.append(el("div", {}, el("h4", {}, `Examples (${f.evidence_samples.length}${f.affected_count > f.evidence_samples.length ? ` of ${fmtInt(f.affected_count)}` : ""})`),
        el("div", { class: "ev-list" }, evs.map(renderEvidence)),
        f.evidence_samples.length > evs.length ? el("div", { class: "muted small" }, `+ ${f.evidence_samples.length - evs.length} more in the downloaded report`) : null));
    }
    if (f.recommended_fix) body.append(el("div", {}, el("h4", {}, "How to fix"), el("div", { class: "fix" }, f.recommended_fix)));
    body.append(el("div", { class: "muted small mono" }, `${f.rule_code} · ${CATS[f.category] || f.category}`));
    return el("details", { class: `finding ${f.severity}`, open: open || null },
      el("summary", {},
        el("span", { class: `sev ${f.severity}` }, SEV_TEXT[f.severity]),
        el("div", {}, el("div", { class: "f-title" }, rule.title || f.rule_code), el("div", { class: "f-sum" }, f.summary)),
        el("div", { class: "f-meta" }, meta.join(" · "))),
      body);
  }

  function renderEvidence(e) {
    const img = (src) => (src && src.startsWith("data:image/") ? el("img", { src, alt: "" }) : null);
    const name = (id, split, path) => `${split ? `[${split}] ` : ""}${path || id}`;
    const parts = [img(e.thumbnail), el("div", { class: "ev-txt" }, el("div", { class: "mono" }, name(e.sample_id, e.split, e.path)), e.detail ? el("div", { class: "muted" }, e.detail) : null)];
    if (e.related_sample_id) parts.push(el("span", { class: "arrow" }, "↔"), img(e.related_thumbnail), el("div", { class: "ev-txt mono" }, name(e.related_sample_id, e.related_split)));
    return el("div", { class: "ev" }, parts);
  }

  // ---------- init ----------
  (async () => {
    try {
      const [info, rules] = await Promise.all([api("/api/info"), api("/api/rules")]);
      RULES = rules;
      $("version").textContent = `v${info.version}`;
      const jobs = await refreshHistory();
      if (jobs.length) openJob(jobs[0].id);
    } catch (e) { formError(`Cannot reach the DataGate server: ${e.message}`); }
    setSource("folder");
  })();
})();
