// In-page overlay: alert badge, per-second timeline, suspicious ranges, face outlines.
// Holds scores in memory only; cleared on close. "Export report" is opt-in and saves numbers only.
(() => {
  if (window.__synthidOverlay) return;
  window.__synthidOverlay = true;

  const LABEL = { green: "Likely real", amber: "Suspicious", red: "Likely FAKE" };
  const SHOW_SECONDS = 120;
  let timeline = [];
  let segments = [];
  let lastEvent = null;

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  // --- panel -------------------------------------------------------------
  const panel = el("div", "sid-panel");
  const head = el("div", "sid-head");
  const badge = el("div", "sid-badge sid-green", "Starting…");
  const close = el("button", "sid-close", "×");
  close.title = "Close and clear";
  head.append(badge, close);

  const scores = el("div", "sid-scores", "Voice –   Face –");
  const bars = el("canvas", "sid-bars");
  bars.width = 240;
  bars.height = 36;
  const segList = el("div", "sid-segs");
  const heat = el("div", "sid-heat");
  const foot = el("div", "sid-foot");
  const exportBtn = el("button", "sid-export", "Export report");
  const note = el("span", "sid-note", "Analysed locally · nothing recorded");
  foot.append(note, exportBtn);
  panel.append(head, scores, bars, segList, heat, foot);

  const faceLayer = el("div", "sid-faces");
  document.documentElement.append(faceLayer, panel);

  const fmt = (t) => {
    const s = Math.max(0, Math.floor(t));
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  };
  const pct = (p) => (p == null ? "–" : `${Math.round(p * 100)}%`);

  function drawBars() {
    const g = bars.getContext("2d");
    g.clearRect(0, 0, bars.width, bars.height);
    const pts = timeline.slice(-SHOW_SECONDS);
    const w = bars.width / SHOW_SECONDS;
    const color = { green: "#16a34a", amber: "#d97706", red: "#dc2626" };
    pts.forEach((p, i) => {
      const v = p.fused ?? 0;
      const h = Math.max(2, v * bars.height);
      g.fillStyle = color[p.level] || "#9ca3af";
      g.fillRect(i * w, bars.height - h, Math.max(1, w - 0.5), h);
    });
  }

  function drawSegments() {
    segList.textContent = "";
    if (!segments.length) return;
    segList.append(el("div", "sid-segs-title", "Suspicious seconds"));
    segments.slice(-4).forEach((s) => {
      segList.append(el("div", `sid-seg sid-${s.level}`, `${fmt(s.start)} – ${fmt(s.end)}  (${s.level})`));
    });
  }

  // Outlines are drawn just outside the analysed crop so they never feed back into the model.
  function drawFaces(faces) {
    faceLayer.textContent = "";
    heat.textContent = "";
    const W = window.innerWidth, H = window.innerHeight;
    (faces || []).forEach((f) => {
      const [x, y, w, h] = f.box;
      const lvl = f.p >= 0.7 ? "red" : f.p >= 0.5 ? "amber" : "green";
      const box = el("div", `sid-face sid-${lvl}`);
      Object.assign(box.style, {
        left: `${x * W - 4}px`, top: `${y * H - 4}px`, width: `${w * W + 8}px`, height: `${h * H + 8}px`,
      });
      box.append(el("span", "sid-face-tag", `Face ${f.id}: ${pct(f.p)} fake`));
      faceLayer.append(box);

      if (f.heat) {
        const wrap = el("div", "sid-heat-item");
        wrap.append(el("div", "sid-heat-title", `Face ${f.id}: suspicious regions`));
        const grid = el("div", "sid-grid");
        grid.style.gridTemplateColumns = `repeat(${f.heat.length}, 1fr)`;
        f.heat.flat().forEach((v) => {
          const c = el("div", "sid-cell");
          c.style.background = `rgba(220,38,38,${0.08 + 0.85 * v})`;
          grid.append(c);
        });
        wrap.append(grid);
        heat.append(wrap);
      }
    });
  }

  function onEvent(e) {
    lastEvent = e;
    timeline.push({ t: e.t, audio_p: e.audio_p, video_p: e.video_p, fused: e.fused, level: e.level });
    if (timeline.length > 7200) timeline.shift();
    segments = e.segments || [];
    badge.className = `sid-badge sid-${e.level}`;
    badge.textContent = `${LABEL[e.level]}${e.fused != null ? ` · ${pct(e.fused)}` : ""}`;
    const missing = [];
    if (e.models && !e.models.audio) missing.push("voice model missing");
    if (e.models && !e.models.video) missing.push("face model missing");
    scores.textContent = `Voice ${pct(e.audio_p)}   Face ${pct(e.video_p)}   t=${fmt(e.t)}` +
      (missing.length ? `   (${missing.join(", ")})` : "");
    drawBars();
    drawSegments();
    drawFaces(e.faces);
  }

  function onStatus(s) {
    if (s === "connected") badge.textContent = "Listening…";
    else if (s === "error") {
      badge.className = "sid-badge sid-amber";
      badge.textContent = "Detector not running";
      scores.textContent = "Start it with: python -m detect";
    } else if (s === "closed" || s === "stopped") {
      badge.textContent = `Stopped${lastEvent ? ` · last: ${LABEL[lastEvent.level]}` : ""}`;
      faceLayer.textContent = "";
    }
  }

  function clearAll() {
    timeline = [];
    segments = [];
    lastEvent = null;
    faceLayer.remove();
    panel.remove();
    window.__synthidOverlay = false;
    chrome.runtime.onMessage.removeListener(listener);
  }

  exportBtn.onclick = () => {
    const report = {
      tool: "Synth-ID Live Shield",
      generated: new Date().toISOString(),
      page: location.hostname,
      note: "Scores only. No audio, video or images are included or were recorded.",
      segments,
      timeline,
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
    const a = el("a");
    a.href = url;
    a.download = `synthid-report-${Date.now()}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  close.onclick = clearAll;

  const listener = (msg) => {
    if (msg.type === "synthid-event") onEvent(msg.data);
    else if (msg.type === "synthid-status") onStatus(msg.status);
    else if (msg.type === "synthid-stop") onStatus("stopped");
    else if (msg.type === "synthid-start") badge.textContent = "Connecting…";
  };
  chrome.runtime.onMessage.addListener(listener);
})();
