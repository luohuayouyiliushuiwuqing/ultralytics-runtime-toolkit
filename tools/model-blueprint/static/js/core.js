
const DATA = __MODEL_JSON__;
const MODS = DATA.modules;
const $ = (s) => document.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
const W = 154, H = 40, XGAP = 186, YGAP = 50, LANE_GAP = 132;
const ARCH_GAP = 256, ARCH_VGAP = 88, ARCH_TOP = 72;

const ONLINE = !!DATA.online;
let nodes = DATA.nodes.map((n) => ({ ...n, from: n.from.slice(), args: n.args.slice() }));
let sel = -1;
let view = { x: 24, y: 24, k: 1 };
let hist = [], future = [];
let stale = false;
let ncVal = DATA.meta.nc == null ? null : Number(DATA.meta.nc);
let ncTouched = false;
let imgsz = Number(DATA.meta.imgsz) || 640;
let mode = 'arch';
try { mode = localStorage.getItem('bp.view') || 'arch'; } catch (e) { mode = 'arch'; }
let expansions = {};
let lastLayout = null;
const ACTS = ['nn.SiLU()', 'nn.ReLU()', 'nn.LeakyReLU(0.1)', 'nn.GELU()', 'nn.Mish()', 'nn.Hardswish()', 'nn.ReLU6()'];
let act = DATA.meta.activation || 'nn.SiLU()';

const PALETTE = [
  ['ConvTranspose', '#38bdf8'], ['DWConv', '#38bdf8'], ['Conv', '#38bdf8'],
  ['C3k2', '#f59e0b'], ['C2PSA', '#60a5fa'], ['C2f', '#f59e0b'], ['C3', '#f59e0b'], ['C2', '#f59e0b'], ['Bottleneck', '#f59e0b'],
  ['SPPF', '#60a5fa'], ['SPP', '#60a5fa'], ['Attention', '#60a5fa'],
  ['Concat', '#facc15'], ['Upsample', '#4ade80'], ['Resize', '#4ade80'],
  ['Detect', '#eab308'], ['Segment', '#eab308'], ['Pose', '#eab308'], ['OBB', '#eab308'], ['Classify', '#eab308'],
];
function colorOf(mod) {
  for (const [k, c] of PALETTE) if (mod === k || mod.includes(k)) return c;
  return '#64748b';
}
const inputs = (n, i) => n.from.map((f) => (f < 0 ? i + f : f));
function pinPositions(pos) {
  const last = nodes.length - 1;
  nodes.forEach((n, i) => {
    if (i !== last && n.pos && pos[i]) pos[i] = { x: n.pos.x, y: n.pos.y };
  });
  return pos;
}

function depthMap() {
  const depth = new Array(nodes.length).fill(0);
  for (let i = 0; i < nodes.length; i++) {
    for (const f of inputs(nodes[i], i)) if (f >= 0 && f < i) depth[i] = Math.max(depth[i], depth[f] + 1);
  }
  return depth;
}
function chainLayout() {
  const depth = depthMap();
  const pos = nodes.map((n, i) => ({ x: 40 + depth[i] * XGAP, y: 26 + i * YGAP }));
  return { pos: pinPositions(pos), lanes: null };
}
function laneMap() {
  const last = nodes.length - 1;
  let anchors = inputs(nodes[last], last).filter((f) => f >= 0 && f < last);
  anchors = anchors.length ? [...new Set(anchors)] : [last];
  const succ = Array.from({ length: nodes.length }, () => []);
  nodes.forEach((n, i) => inputs(n, i).forEach((f) => { if (f >= 0 && f < nodes.length) succ[f].push(i); }));
  const reach = nodes.map(() => new Set());
  anchors.forEach((a, k) => reach[a].add(k));
  for (let i = nodes.length - 1; i >= 0; i--) for (const s of succ[i]) for (const v of reach[s]) reach[i].add(v);
  const laneOf = nodes.map((n, i) => (i === last || !reach[i].size ? 0 : Math.min(...reach[i])));
  return { anchors, laneOf, last, count: anchors.length };
}
function lanesLayout() {
  const depth = depthMap();
  const { anchors, laneOf, count, last } = laneMap();
  const pos = new Array(nodes.length);
  const seen = {};
  nodes.forEach((n, i) => {
    if (i === last) return;
    const key = laneOf[i] + ':' + depth[i];
    const k = (seen[key] = (seen[key] === undefined ? -1 : seen[key]) + 1);
    pos[i] = { x: 40 + depth[i] * XGAP, y: 40 + laneOf[i] * LANE_GAP + k * (H + 14) };
  });
  pos[last] = { x: 40 + (Math.max(...depth) + 1) * XGAP, y: 40 + Math.floor((count - 1) / 2) * LANE_GAP };
  pinPositions(pos);
  const labels = anchors.map((a, k) => {
    const m = (nodes[a]?.comment || '').match(/\((P\d\/\d+)/i);
    return m ? m[1] : 'out-' + (k + 1);
  });
  const bands = labels.map((label, k) => ({ label, y: 40 + k * LANE_GAP - 22, h: LANE_GAP - 26 }));
  const headStart = nodes.findIndex((n) => n.section === 'head');
  return {
    pos,
    lanes: {
      labels, bands, laneOf, last, count,
      x1: Math.max(...pos.map((q) => q.x)) + W + 60,
      dividerX: headStart > 0 ? pos[headStart].x - 16 : null,
      bottom: bands[bands.length - 1].y + bands[bands.length - 1].h,
    },
  };
}
function archLayout() {
  const depth = depthMap();
  const last = nodes.length - 1;
  let anchors = inputs(nodes[last], last).filter((f) => f >= 0 && f < last);
  anchors = anchors.length ? [...new Set(anchors)] : [last];
  const isBackbone = (i) => nodes[i].section === 'backbone';
  const fpn = new Set();
  const a0 = anchors[0];
  if (a0 !== last) {
    const stack = [a0], seen = new Set([a0]);
    while (stack.length) {
      const i = stack.pop();
      if (!isBackbone(i)) fpn.add(i);
      for (const f of inputs(nodes[i], i)) {
        if (f < 0 || f >= i || f === last || seen.has(f) || isBackbone(f)) continue;
        seen.add(f); stack.push(f);
      }
    }
  }
  const backbone = nodes.map((n, i) => i).filter((i) => i !== last && isBackbone(i));
  const headAll = nodes.map((n, i) => i).filter((i) => i !== last && !isBackbone(i));
  const fpnSorted = [...fpn].sort((x, y) => depth[y] - depth[x] || y - x);
  const panSorted = headAll.filter((i) => !fpn.has(i)).sort((x, y) => depth[x] - depth[y] || x - y);
  const bbX = 48;
  const pos = new Array(nodes.length);
  backbone.forEach((i, k) => { pos[i] = { x: bbX, y: ARCH_TOP + k * ARCH_VGAP }; });
  const cols = [fpnSorted, panSorted].filter((c) => c.length);
  // 右列整体下移一行：P3 检测线从 FPN 顶行直接进 Detect，不再穿 PAN 首层
  cols.forEach((col, c) => {
    const x = bbX + (backbone.length ? 1 : 0) * ARCH_GAP + c * ARCH_GAP;
    col.forEach((i, k) => { pos[i] = { x, y: ARCH_TOP + (k + c) * ARCH_VGAP }; });
  });
  const detectX = (cols.length ? pos[cols[cols.length - 1][0]].x : bbX) + ARCH_GAP;
  pinPositions(pos);
  const anchorY = (a) => (a !== last && pos[a] ? pos[a].y : ARCH_TOP);
  const midAnchor = anchors[Math.floor((anchors.length - 1) / 2)];
  pos[last] = { x: detectX, y: anchorY(midAnchor) };
  const labels = anchors.map((a, k) => stageOf(nodes[a]) || 'out-' + (k + 1));
  const colOf = (x) => Math.round((x - bbX) / ARCH_GAP);
  const blockedAt = (a, b, y) => nodes.some((n, i) => {
    if (i === a || i === b || i === last) return false;
    const q = pos[i];
    return q && q.x + W > pos[a].x + W && q.x < pos[b].x && y >= q.y - 1 && y <= q.y + H + 1;
  });
  // 相邻列用三次曲线直连；隔列跳跃先试源行水平，再试目标行水平，最后走底部通道
  const edgeD = {};
  let corridor = 0, extraBottom = 0;
  nodes.forEach((n, i) => {
    if (i === last) return;
    inputs(n, i).forEach((f) => {
      if (f < 0 || f >= i || f === last) return;
      const A = pos[f], B = pos[i];
      if (!A || !B || Math.abs(A.x - B.x) < 1) return;
      if (colOf(B.x) - colOf(A.x) < 2) return;
      const y1 = A.y + H / 2 + 6, y2 = B.y + H / 2, x1 = A.x + W, x2 = B.x;
      let pts;
      if (!blockedAt(f, i, y1)) pts = [[x1, y1], [x2 - 40, y1], [x2 - 40, y2], [x2, y2]];
      else if (!blockedAt(f, i, y2)) pts = [[x1, y1], [x1 + 40, y1], [x1 + 40, y2], [x2, y2]];
      else {
        const yc = Math.max(...pos.filter(Boolean).map((q) => q.y)) + H + 14 + corridor * 12;
        corridor += 1;
        extraBottom = Math.max(extraBottom, corridor * 12 + 6);
        pts = [[x1, y1], [x1 + 40, y1], [x1 + 40, yc], [x2 - 40, yc], [x2 - 40, y2], [x2, y2]];
      }
      edgeD[f + '-' + i] = pts;
    });
  });
  const groups = [];
  if (backbone.length) {
    const pts = backbone.map((i) => pos[i]);
    const y0 = Math.min(...pts.map((q) => q.y)) - 46;
    const y1 = Math.max(...pts.map((q) => q.y)) + H + 18;
    groups.push({ label: 'Backbone', x: bbX - 16, y: y0, w: W + 32, h: y1 - y0 });
  }
  const headPts = headAll.map((i) => pos[i]).concat(anchors.filter((a) => a !== last).map((a) => ({ x: detectX, y: anchorY(a) })));
  if (headPts.length) {
    const x0 = Math.min(...headPts.map((q) => q.x)) - 16;
    const y0 = Math.min(...headPts.map((q) => q.y)) - 46;
    const x1 = Math.max(...headPts.map((q) => q.x)) + W + 16;
    const y1 = Math.max(...headPts.map((q) => q.y)) + H + 18 + extraBottom;
    groups.push({ label: 'Head', x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
  }
  return { pos, arch: { last, anchors, labels, detectX, groups, backbone, fpn: fpnSorted, pan: panSorted, edgeD } };
}
function layout() {
  lastLayout = mode === 'chain' ? chainLayout() : mode === 'lanes' ? lanesLayout() : archLayout();
  const p = lastLayout.pos;
  lastLayout.inSide = nodes.map(() => new Set());
  lastLayout.outSide = nodes.map(() => new Set());
  const SIDES = ['top', 'bottom', 'left', 'right'];
  const votes = nodes.map(() => ({ top: [0, 0], bottom: [0, 0], left: [0, 0], right: [0, 0] }));
  const vote = (i, side, dir) => { const v = votes[i] && votes[i][side]; if (v) v[dir] += 1; };
  const last = nodes.length - 1;
  nodes.forEach((n, i) => inputs(n, i).forEach((f) => {
    if (f < 0 || f >= nodes.length || f === i || !p[f] || !p[i]) return;
    const multi = lastLayout.arch && lastLayout.arch.edgeD[f + '-' + i];
    if (i === last || multi) { vote(f, 'right', 1); vote(i, 'left', 0); return; }
    const best = bestPorts(p[f], p[i], null, null);
    vote(f, best.o.side, 1);
    vote(i, best.i.side, 0);
  }));
  votes.forEach((v, i) => {
    SIDES.forEach((side) => {
      const ins = v[side][0], outs = v[side][1];
      if (!ins && !outs) return;
      const keepIn = ins > outs || (ins === outs && (side === 'top' || side === 'left'));
      if (keepIn) lastLayout.inSide[i].add(side);
      else lastLayout.outSide[i].add(side);
    });
  });
  return p;
}
function edges() {
  const out = [];
  nodes.forEach((n, i) => inputs(n, i).forEach((f) => { if (f >= 0 && f < nodes.length) out.push([f, i]); }));
  return out;
}
