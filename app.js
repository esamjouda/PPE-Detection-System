/* In-browser PPE demo: letterbox -> ONNX Runtime Web -> ppe_core.js -> canvas.
 * Drawing follows demo.py: one card per worker, missing items first. */
(() => {
  "use strict";
  const ORT_VER = "1.31.1";
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VER}/dist/`;
  ort.env.wasm.numThreads = (self.crossOriginIsolated && navigator.hardwareConcurrency) ? Math.min(4, navigator.hardwareConcurrency) : 1;

  const MAX_SIDE = 1600;
  const COL = { ok: "rgb(90,200,90)", bad: "rgb(235,60,60)", warn: "rgb(245,190,60)", dim: "rgb(150,150,150)",
                part: "rgba(210,210,210,0.9)", card: "rgba(28,28,28,0.80)", white: "#fff" };
  const $ = (id) => document.getElementById(id);
  const statusEl = $("status"), out = $("out"), video = $("video"), empty = $("empty"), summary = $("summary");
  const camWrap = $("camWrap"), overlay = $("overlay");
  const sessions = {};
  let current = null;   // ImageBitmap or canvas of the last photo
  let stream = null;
  let busy = false;

  const opt = (name) => document.querySelector(`input[name=${name}]:checked`).value;
  const setStatus = (t) => { statusEl.textContent = t; };

  async function getSession(tag) {
    if (!sessions[tag]) {
      const m = PPE.MODELS[tag];
      setStatus(`Loading ${m.label} (about 10 MB, once)…`);
      sessions[tag] = ort.InferenceSession.create(m.file, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    }
    return sessions[tag];
  }

  // Letterbox with OpenCV-style bilinear resize (cv2.INTER_LINEAR, half-pixel centres,
  // no anti-aliasing), the same resampling the model saw in training. The browser's
  // own drawImage smoothing differs enough to flip borderline detections.
  function letterbox(src, w0, h0, imgsz) {
    const r = Math.min(imgsz / h0, imgsz / w0);
    const nw = Math.round(w0 * r), nh = Math.round(h0 * r);
    const top = Math.floor((imgsz - nh) / 2), left = Math.floor((imgsz - nw) / 2);
    const c = document.createElement("canvas");
    c.width = w0; c.height = h0;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(src, 0, 0);
    const px = g.getImageData(0, 0, w0, h0).data;
    const n = imgsz * imgsz, data = new Float32Array(3 * n).fill(114 / 255);
    const sx = w0 / nw, sy = h0 / nh;
    const xi0 = new Int32Array(nw), xi1 = new Int32Array(nw), xw = new Float32Array(nw);
    for (let x = 0; x < nw; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      let ix = Math.floor(fx); let wx = fx - ix;
      if (ix < 0) { ix = 0; wx = 0; }
      if (ix >= w0 - 1) { ix = w0 - 1; wx = 0; }
      xi0[x] = ix; xi1[x] = Math.min(ix + 1, w0 - 1); xw[x] = wx;
    }
    for (let y = 0; y < nh; y++) {
      let fy = (y + 0.5) * sy - 0.5;
      let iy = Math.floor(fy); let wy = fy - iy;
      if (iy < 0) { iy = 0; wy = 0; }
      if (iy >= h0 - 1) { iy = h0 - 1; wy = 0; }
      const r0 = iy * w0, r1 = Math.min(iy + 1, h0 - 1) * w0;
      const o = (top + y) * imgsz + left;
      for (let x = 0; x < nw; x++) {
        const a = (r0 + xi0[x]) * 4, b = (r0 + xi1[x]) * 4, cc = (r1 + xi0[x]) * 4, d = (r1 + xi1[x]) * 4;
        const wx = xw[x];
        for (let ch = 0; ch < 3; ch++) {
          const top_ = px[a + ch] + (px[b + ch] - px[a + ch]) * wx;
          const bot = px[cc + ch] + (px[d + ch] - px[cc + ch]) * wx;
          data[ch * n + o + x] = Math.round(top_ + (bot - top_) * wy) / 255;
        }
      }
    }
    return { tensor: new ort.Tensor("float32", data, [1, 3, imgsz, imgsz]), top, left, ratio: r };
  }

  const overlaps = (a, b) => !(a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1]);

  function card(g, W, H, x, y, lines, taken, s) {
    const fs = Math.round(13 * s), pad = Math.round(6 * s), lead = Math.round(5 * s);
    g.font = `600 ${fs}px "Segoe UI", system-ui, sans-serif`;
    const w = Math.max(...lines.map(([t]) => g.measureText(t).width)) + 2 * pad;
    const rh = fs + lead, h = rh * lines.length + pad;
    x = Math.max(2, Math.min(x, W - w - 2));
    let top = Math.max(2, y - h);
    for (let k = 0; k < 30; k++) {
      if (!taken.some((t) => overlaps([x, top, x + w, top + h], t))) break;
      top += 6 * s;
      if (top + h > H - 2) { top = Math.max(2, y - h); x = Math.min(x + w + 4 * s, W - w - 2); }
    }
    taken.push([x, top, x + w, top + h]);
    g.fillStyle = COL.card;
    g.fillRect(x, top, w, h);
    g.textBaseline = "alphabetic";
    lines.forEach(([t, c], n) => { g.fillStyle = c; g.fillText(t, x + pad, top + rh * (n + 1) - lead / 2); });
  }

  function draw(canvas, src, dets, withPhoto) {
    const W = src.width, H = src.height;
    canvas.width = W; canvas.height = H;
    const g = canvas.getContext("2d");
    g.clearRect(0, 0, W, H);
    if (withPhoto) g.drawImage(src, 0, 0, W, H);
    const s = Math.max(1, Math.max(W, H) / 900);
    const groups = PPE.groupByPerson(dets).sort((a, b) =>
      (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) - (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]));
    let nBad = 0, nPart = 0, nLoose = 0, looseBad = false;
    const rows = [];
    for (const grp of groups) {                 // pass 1: geometry
      const v = PPE.verdict(grp);
      if (!grp.person) { nLoose++; looseBad = looseBad || v.missing.length > 0; }
      else if (v.missing.length) nBad++;
      else if (v.unchecked.length) nPart++;
      const col = v.missing.length ? COL.bad : v.unchecked.length ? COL.warn : v.worn.length ? COL.ok : COL.dim;
      const [x1, y1, x2, y2] = grp.box;
      g.strokeStyle = col; g.lineWidth = 2 * s; g.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const L = Math.max(10 * s, Math.min(26 * s, (x2 - x1) / 5));
      g.lineWidth = 4 * s; g.beginPath();
      for (const [cx, cy, dx, dy] of [[x1, y1, 1, 1], [x2, y1, -1, 1], [x1, y2, 1, -1], [x2, y2, -1, -1]]) {
        g.moveTo(cx + dx * L, cy); g.lineTo(cx, cy); g.lineTo(cx, cy + dy * L);
      }
      g.stroke();
      g.strokeStyle = COL.part; g.lineWidth = Math.max(1, s);
      for (const q of grp.parts) g.strokeRect(q.box[0], q.box[1], q.box[2] - q.box[0], q.box[3] - q.box[1]);
    }
    const taken = [];
    let n = 0;
    for (const grp of groups) {                 // pass 2: cards
      const v = PPE.verdict(grp);
      if (grp.person) n++;
      if (!(v.worn.length || v.missing.length || v.unchecked.length)) continue;
      const name = grp.person ? `worker ${n}` : "unattached";
      const lines = [[name, COL.white]];
      if (v.missing.length) lines.push(["MISSING   " + v.missing.join(", "), COL.bad]);
      if (v.worn.length) lines.push(["wearing   " + v.worn.join(", "), COL.ok]);
      if (v.unchecked.length) lines.push(["not seen  " + v.unchecked.join(", "), COL.warn]);
      card(g, W, H, grp.box[0], grp.box[1] - 4 * s, lines, taken, s);
      rows.push({ name, ...v });
    }
    const nWorkers = groups.length - nLoose, okN = nWorkers - nBad - nPart;
    const bits = [];
    if (nBad) bits.push(`${nBad} missing gear`);
    if (nPart) bits.push(`${nPart} not fully seen`);
    if (okN) bits.push(`${okN} fully equipped`);
    if (nLoose) bits.push(`${nLoose} unattached`);
    const tag = groups.length ? `${nWorkers} ${nWorkers === 1 ? "worker" : "workers"}: ${bits.join(", ")}` : "Nobody found";
    const tagCol = (nBad || looseBad) ? "var(--bad)" : nPart ? "var(--warn)" : groups.length ? "var(--ok)" : "var(--muted)";
    return { tag, tagCol, rows };
  }

  function esc(t) { return t.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c])); }

  const TIP = "Nobody found. Make sure a person's head or upper body is clearly visible, well lit and not too far " +
              "from the camera, then try again (Safety mode is slightly more sensitive).";

  function showSummary(r) {
    summary.innerHTML = `<div class="tag" style="color:${r.tagCol}">${esc(r.rows.length ? r.tag : TIP)}</div>` +
      (r.rows.length ? "<ul>" + r.rows.map((w) => `<li><strong>${esc(w.name)}</strong>: ` +
        [w.missing.length ? `<span style="color:var(--bad)">missing ${esc(w.missing.join(", "))}</span>` : "",
         w.worn.length ? `<span style="color:var(--ok)">wearing ${esc(w.worn.join(", "))}</span>` : "",
         w.unchecked.length ? `<span style="color:var(--warn)">not seen ${esc(w.unchecked.join(", "))}</span>` : ""]
          .filter(Boolean).join(" \u00b7 ") + "</li>").join("") + "</ul>" : "");
  }

  /** Run the selected model on one image or canvas. */
  async function detect(src) {
    const tag = opt("model"), mode = opt("mode"), m = PPE.MODELS[tag];
    const W = src.width, H = src.height;
    const session = await getSession(tag);
    const lb = letterbox(src, W, H, m.imgsz);
    const t0 = performance.now();
    const res = await session.run({ images: lb.tensor });
    const ms = performance.now() - t0;
    const dets = PPE.postprocess(res.boxes.data, res.scores.data, { tag, mode, top: lb.top, left: lb.left, ratio: lb.ratio, w0: W, h0: H });
    return { dets, ms, m, mode };
  }

  // ---- still photos. One run at a time; a request that arrives mid-run (new
  // photo, model or mode) is remembered and run straight after.
  let pending = false, runs = 0;
  async function run() {
    if (!current || stream) return;
    if (busy) { pending = true; return; }
    busy = true;
    try {
      const src = current;
      setStatus(`Running ${PPE.MODELS[opt("model")].label} in your browser…`);
      await new Promise((r) => setTimeout(r, 20));
      const r = await detect(src);
      showSummary(draw(out, src, r.dets, true));
      out.style.display = "block"; empty.style.display = "none"; camWrap.style.display = "none";
      setStatus(`${r.m.label}, ${r.mode} mode: ${Math.round(r.ms)} ms on this device (in your browser).`);
    } catch (e) {
      console.error(e);
      setStatus("Something went wrong: " + (e && e.message ? e.message : e));
    } finally {
      busy = false;
      runs++;
      if (pending) { pending = false; run(); }
    }
  }

  async function setImage(src) {
    const W = src.width, H = src.height;
    const k = Math.min(1, MAX_SIDE / Math.max(W, H));
    const c = document.createElement("canvas");
    c.width = Math.round(W * k); c.height = Math.round(H * k);
    c.getContext("2d").drawImage(src, 0, 0, c.width, c.height);
    current = c;
    await run();
  }

  async function loadFile(f) {
    if (!f || !f.type.startsWith("image/")) { setStatus("Please choose an image file."); return; }
    stopCam();
    try {
      const bmp = await createImageBitmap(f, { imageOrientation: "from-image", colorSpaceConversion: "none" });
      await setImage(bmp);
    } catch (e) {
      setStatus("Could not read that image.");
    }
  }

  // ---- inputs
  const drop = $("drop"), file = $("file");
  drop.addEventListener("click", () => file.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") file.click(); });
  file.addEventListener("change", () => { const f = file.files[0]; file.value = ""; loadFile(f); });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => loadFile(e.dataTransfer.files[0]));
  window.addEventListener("paste", (e) => {
    const it = [...(e.clipboardData || {}).items || []].find((i) => i.type.startsWith("image/"));
    if (it) loadFile(it.getAsFile());
  });
  document.querySelectorAll("input[name=model], input[name=mode]").forEach((el) => el.addEventListener("change", run));

  // ---- webcam: live detection on a mirrored view, Capture freezes a frame
  let liveRuns = 0;
  function grabFrame() {
    const vw = video.videoWidth, vh = video.videoHeight;
    const k = Math.min(1, 960 / Math.max(vw, vh));
    const c = document.createElement("canvas");
    c.width = Math.round(vw * k); c.height = Math.round(vh * k);
    const g = c.getContext("2d");
    g.translate(c.width, 0); g.scale(-1, 1);          // mirror, like a selfie view
    g.drawImage(video, 0, 0, c.width, c.height);
    return c;
  }
  async function liveLoop() {
    let fps = 0, last = performance.now();
    while (stream) {
      if (!video.videoWidth || video.readyState < 2) { await new Promise((r) => setTimeout(r, 50)); continue; }
      try {
        const frame = grabFrame();
        const r = await detect(frame);
        if (!stream) break;
        overlay.width = frame.width; overlay.height = frame.height;
        showSummary(draw(overlay, frame, r.dets, false));
        liveRuns++;
        const now = performance.now(); fps = 0.7 * fps + 0.3 * (1000 / (now - last)); last = now;
        setStatus(`Live: ${r.m.label}, ${r.mode} mode, about ${fps.toFixed(1)} checks/s on this device. Press Capture to freeze a frame.`);
      } catch (e) {
        console.error(e);
        setStatus("Live detection stopped: " + (e && e.message ? e.message : e));
        break;
      }
      await new Promise((r) => requestAnimationFrame(r));
    }
  }
  function stopCam() {
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    camWrap.style.display = "none"; $("snapBtn").style.display = "none"; $("camBtn").textContent = "Use webcam";
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
  }
  $("camBtn").addEventListener("click", async () => {
    if (stream) { stopCam(); if (!current) { empty.style.display = "block"; setStatus("Webcam off."); } else { out.style.display = "block"; } return; }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 } }, audio: false });
      video.srcObject = stream; await video.play();
      camWrap.style.display = "inline-block"; out.style.display = "none"; empty.style.display = "none";
      $("snapBtn").style.display = "inline-block"; $("camBtn").textContent = "Stop webcam";
      if (opt("model") === "B") {           // the fast model keeps the live view responsive
        document.querySelector("input[name=model][value=A]").checked = true;
      }
      setStatus("Webcam on. Starting live detection (switched to the Fast model for a smoother view)…");
      liveLoop();
    } catch (e) {
      stream = null;
      setStatus("Webcam not available or permission denied.");
    }
  });
  $("snapBtn").addEventListener("click", async () => {
    if (!stream) return;
    const frame = grabFrame();
    stopCam();
    await setImage(frame);
  });
  Object.defineProperty(window, "__ppeState", { get: () => ({ busy, pending, runs, liveRuns, live: !!stream }) });

  // warm up the default model in the background so the first result is quicker
  getSession("B").then(() => { if (!current) setStatus("Model ready. Choose a photo to start."); })
    .catch(() => setStatus("Could not load the model. Check your connection and reload."));
})();
