/* PPE detection post-processing, ported line by line from demo.py
 * (github.com/esamjouda/PPE-Detection-System). Shared by the web page and the
 * Node test that checks it against the Python output.
 *
 * Model outputs (from the ONNX graph, decode already applied):
 *   boxes  (A, 4)  x1 y1 x2 y2 in letterbox pixels
 *   scores (A, 8)  sigmoid; 0-2 = person/head/hand, 3-7 = item attributes
 * The region is the argmax over channels 0-2 ONLY, and the items are read from
 * that same anchor ("THE CONTRACT" in demo.py).
 */
(function (root) {
  "use strict";

  const REGIONS = ["person", "head", "hand"];
  const ITEMS = ["helmet", "mask", "eye_protection", "gloves", "vest"];
  const REGION_ITEMS = { person: ["vest"], head: ["helmet", "mask", "eye_protection"], hand: ["gloves"] };
  const SHORT = { helmet: "helmet", mask: "mask", eye_protection: "goggles", gloves: "gloves", vest: "vest" };

  // configs/demo.yaml
  const MODELS = {
    A: { file: "model/ppe_A_640.onnx", imgsz: 640, label: "YOLO26n @640" },
    B: { file: "model/ppe_B_960.onnx", imgsz: 960, label: "YOLO26n @960" },
  };
  const REGION_TH = {
    A: { balanced: { person: 0.49, head: 0.23, hand: 0.44 }, safety: { person: 0.32, head: 0.4, hand: 0.63 } },
    B: { balanced: { person: 0.45, head: 0.32, hand: 0.4 }, safety: { person: 0.3, head: 0.28, hand: 0.63 } },
  };
  const ITEM_TH = {
    balanced: { helmet: 0.145, mask: 0.37, eye_protection: 0.095, gloves: 0.445, vest: 0.065 },
    safety: { helmet: 0.545, mask: 0.695, eye_protection: 0.445, gloves: 0.68, vest: 0.265 },
  };
  const CONTAIN_TH = 0.8;

  function suppressContained(boxes, ids, scores, th) {
    const n = boxes.length;
    if (n < 2) return [...Array(n).keys()];
    const order = [...Array(n).keys()].sort((i, j) => scores[j] - scores[i]);
    const keep = new Array(n).fill(true);
    for (let oi = 0; oi < n; oi++) {
      const i = order[oi];
      if (!keep[i]) continue;
      for (let oj = oi + 1; oj < n; oj++) {
        const j = order[oj];
        if (!keep[j] || ids[j] !== ids[i]) continue;
        const bx = boxes[j], by = boxes[i];
        const iw = Math.max(0, Math.min(bx[2], by[2]) - Math.max(bx[0], by[0]));
        const ih = Math.max(0, Math.min(bx[3], by[3]) - Math.max(bx[1], by[1]));
        const area = Math.max((bx[2] - bx[0]) * (bx[3] - bx[1]), 1e-9);
        if ((iw * ih) / area >= th) keep[j] = false;
      }
    }
    return [...Array(n).keys()].filter((i) => keep[i]);
  }

  /** boxes, scores: flat Float32Arrays. meta: {tag, mode, top, left, ratio, w0, h0}. */
  function postprocess(boxes, scores, meta) {
    const A = scores.length / 8;
    const regionTh = REGION_TH[meta.tag][meta.mode];
    const itemTh = ITEM_TH[meta.mode];
    const minTh = Math.min(...Object.values(regionTh));
    const cand = [];
    for (let a = 0; a < A; a++) {
      const s = a * 8;
      let rid = 0, conf = scores[s];
      for (let c = 1; c < 3; c++) if (scores[s + c] > conf) { conf = scores[s + c]; rid = c; }
      if (conf < minTh) continue;
      let x1 = (boxes[a * 4] - meta.left) / meta.ratio, y1 = (boxes[a * 4 + 1] - meta.top) / meta.ratio;
      let x2 = (boxes[a * 4 + 2] - meta.left) / meta.ratio, y2 = (boxes[a * 4 + 3] - meta.top) / meta.ratio;
      x1 = Math.min(Math.max(x1, 0), meta.w0); x2 = Math.min(Math.max(x2, 0), meta.w0);
      y1 = Math.min(Math.max(y1, 0), meta.h0); y2 = Math.min(Math.max(y2, 0), meta.h0);
      if (conf < regionTh[REGIONS[rid]]) continue;
      const items = [];
      for (let k = 0; k < 5; k++) items.push(scores[s + 3 + k]);
      cand.push({ box: [x1, y1, x2, y2], rid, conf, items });
    }
    const keep = suppressContained(cand.map((c) => c.box), cand.map((c) => c.rid), cand.map((c) => c.conf), CONTAIN_TH);
    return keep.map((i) => {
      const c = cand[i];
      const region = REGIONS[c.rid];
      const items = {};
      for (const it of REGION_ITEMS[region]) {
        const p = c.items[ITEMS.indexOf(it)];
        items[it] = { worn: p >= itemTh[it], p: Math.round(p * 1000) / 1000 };
      }
      return { region, conf: Math.round(c.conf * 1000) / 1000, box: c.box.map((v) => Math.round(v * 10) / 10), items };
    });
  }

  function contain(inner, outer) {
    const iw = Math.max(0, Math.min(inner[2], outer[2]) - Math.max(inner[0], outer[0]));
    const ih = Math.max(0, Math.min(inner[3], outer[3]) - Math.max(inner[1], outer[1]));
    const a = Math.max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9);
    return (iw * ih) / a;
  }

  function groupByPerson(dets, th = 0.55) {
    const people = dets.filter((d) => d.region === "person");
    const parts = dets.filter((d) => d.region !== "person");
    const groups = people.map((p) => ({ person: p, parts: [], box: p.box }));
    const loose = [];
    for (const q of parts) {
      let best = th, bi = -1;
      groups.forEach((g, k) => {
        const c = contain(q.box, g.person.box);
        if (c > best) { best = c; bi = k; }
      });
      if (bi < 0) loose.push(q); else groups[bi].parts.push(q);
    }
    for (const q of loose) groups.push({ person: null, parts: [q], box: q.box });
    return groups;
  }

  function verdict(group) {
    const members = (group.person ? [group.person] : []).concat(group.parts);
    const seen = new Set(members.map((d) => d.region));
    const status = {};
    for (const d of members) {
      for (const [k, v] of Object.entries(d.items)) status[k] = (k in status ? status[k] : true) && Boolean(v.worn);
    }
    const worn = Object.entries(status).filter(([, ok]) => ok).map(([k]) => SHORT[k]);
    const missing = Object.entries(status).filter(([, ok]) => !ok).map(([k]) => SHORT[k]);
    const unchecked = [];
    for (const [region, items] of Object.entries(REGION_ITEMS)) {
      if (!seen.has(region)) for (const i of items) if (!unchecked.includes(SHORT[i])) unchecked.push(SHORT[i]);
    }
    return { worn, missing, unchecked };
  }

  const api = { REGIONS, ITEMS, REGION_ITEMS, SHORT, MODELS, REGION_TH, ITEM_TH, CONTAIN_TH,
    postprocess, groupByPerson, verdict, contain, suppressContained };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.PPE = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
