
const DATA = __MODEL_JSON__;
const MODS = DATA.modules;
const HEAD_TYPES = ['Detect', 'Segment', 'Pose', 'OBB', 'Classify'];
const HEAD_ARGS = {
  Detect: ['nc'],
  Segment: ['nc'],
  Pose: ['nc'],
  OBB: ['nc'],
  Classify: ['nc'],
};
const MOD_DEFAULTS = {
  Conv: [64, 3, 1],
  DWConv: [64, 3, 1],
  C2f: [64, 1, true],
  C3: [64, 1, true],
  C3k2: [64, 1, false],
  SPPF: [64, 5],
  SPP: [64, 5],
  Concat: [1],
  Upsample: [null, 2],
  Resize: [null, 2],
  MaxPool: [2, 2],
  Add: [],
  Mul: [],
  Detect: ['nc'],
  Segment: ['nc'],
  Pose: ['nc'],
  OBB: ['nc'],
  Classify: ['nc'],
};
function isHeadModule(name) { return HEAD_TYPES.includes(name); }
function headDefaultArgs(name) { return (HEAD_ARGS[name] || ['nc']).slice(); }
const KIND = DATA.kind === 'onnx' ? 'onnx' : 'yaml';
const IS_ONNX = KIND === 'onnx';
const $ = (s) => document.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
const SCALES = {
  simple: { w: 154, h: 40, gap: 256, vgap: 88 },
  detail: { w: 480, h: 96, gap: 560, vgap: 132 },
};
let W = SCALES.simple.w, H = SCALES.simple.h;
let ARCH_GAP = SCALES.simple.gap, ARCH_VGAP = SCALES.simple.vgap;
const ARCH_TOP = 72;
let detailOn = false;
function applyScale(on) {
  detailOn = !!on;
  const s = SCALES[detailOn ? 'detail' : 'simple'];
  W = s.w; H = s.h; ARCH_GAP = s.gap; ARCH_VGAP = s.vgap;
}
try { applyScale(localStorage.getItem('bp.detail') === '1'); } catch (e) { applyScale(false); }

const ONLINE = !!DATA.online;
let nodes = DATA.nodes.map((n) => ({ ...n, from: n.from.slice(), args: n.args.slice(), origin: n.i }));
let sel = -1;
let view = { x: 24, y: 24, k: 1 };
let hist = [], future = [];
let stale = false;
let ncVal = DATA.meta.nc == null ? null : Number(DATA.meta.nc);
let ncTouched = false;
let imgsz = IS_ONNX ? 0 : (Number(DATA.meta.imgsz) || 640);
let expansions = {};
let lastLayout = null;
let linkDrag = null;
const ACTS = ['nn.SiLU()', 'nn.ReLU()', 'nn.LeakyReLU(0.1)', 'nn.GELU()', 'nn.Mish()', 'nn.Hardswish()', 'nn.ReLU6()'];
let act = DATA.meta.activation || 'nn.SiLU()';

const PALETTE = [
  ['ConvTranspose', '#38bdf8'], ['DWConv', '#38bdf8'], ['Conv', '#38bdf8'],
  ['C3k2', '#f59e0b'], ['C2PSA', '#60a5fa'], ['C2f', '#f59e0b'], ['C3', '#f59e0b'], ['C2', '#f59e0b'], ['Bottleneck', '#f59e0b'],
  ['SPPF', '#60a5fa'], ['SPP', '#60a5fa'], ['Attention', '#60a5fa'],
  ['Concat', '#facc15'], ['Upsample', '#4ade80'], ['Resize', '#4ade80'],
  ['Detect', '#eab308'], ['Segment', '#eab308'], ['Pose', '#eab308'], ['OBB', '#eab308'], ['Classify', '#eab308'],
  ['MaxPool', '#38bdf8'], ['Sigmoid', '#a78bfa'], ['Softmax', '#a78bfa'], ['MatMul', '#f472b6'],
  ['Add', '#94a3b8'], ['Mul', '#94a3b8'], ['Split', '#94a3b8'], ['Slice', '#94a3b8'], ['Transpose', '#94a3b8'],
];
function colorOf(mod) {
  for (const [k, c] of PALETTE) if (mod === k || mod.includes(k)) return c;
  return '#64748b';
}
const inputs = (n, i) => n.from.map((f) => (f < 0 ? i + f : f));
const EXP_CAP = 18;
function expRows(i) {
  const ex = expansions[i];
  return ex && ex.graph ? ex.graph.nodes.slice(0, EXP_CAP) : [];
}
function expTrunc(i) {
  const ex = expansions[i];
  if (!ex || !ex.graph) return false;
  return ex.graph.truncated || ex.graph.nodes.length > EXP_CAP;
}
function expHeight(i) {
  if (i === nodes.length - 1 || !expansions[i]) return 0;
  return 44 + expRows(i).length * 30 + (expTrunc(i) ? 14 : 0) + 32;
}
function nodeH(i) { return Math.max(H, expHeight(i)); }
function pinPositions(pos) {
  const last = nodes.length - 1;
  nodes.forEach((n, i) => {
    if ((IS_ONNX || i !== last) && n.pos && pos[i]) pos[i] = { ...pos[i], x: n.pos.x, y: n.pos.y };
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
  const hs = nodes.map((n, i) => nodeH(i));
  const place = (i, x, y) => { pos[i] = { x, y, h: hs[i] }; };
  let by = ARCH_TOP;
  backbone.forEach((i) => { place(i, bbX, by); by += hs[i] + ARCH_VGAP; });
  const cols = [fpnSorted, panSorted].filter((c) => c.length);
  // 右列整体下移一行：P3 检测线从 FPN 顶行直接进 Detect，不再穿 PAN 首层
  cols.forEach((col, c) => {
    const x = bbX + (backbone.length ? 1 : 0) * ARCH_GAP + c * ARCH_GAP;
    let y = ARCH_TOP + c * ARCH_VGAP;
    col.forEach((i) => { place(i, x, y); y += hs[i] + ARCH_VGAP; });
  });
  const detectX = (cols.length ? pos[cols[cols.length - 1][0]].x : bbX) + ARCH_GAP;
  pinPositions(pos);
  const anchorY = (a) => (a !== last && pos[a] ? pos[a].y : ARCH_TOP);
  const midAnchor = anchors[Math.floor((anchors.length - 1) / 2)];
  pos[last] = { x: detectX, y: anchorY(midAnchor), h: hs[last] };
  const labels = anchors.map((a, k) => stageOf(nodes[a]) || 'out-' + (k + 1));
  const colOf = (x) => Math.round((x - bbX) / ARCH_GAP);
  const blockedAt = (a, b, y) => nodes.some((n, i) => {
    if (i === a || i === b || i === last) return false;
    const q = pos[i];
    return q && q.x + W > pos[a].x + W && q.x < pos[b].x && y >= q.y - 1 && y <= q.y + q.h + 1;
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
      const y1 = A.y + A.h / 2 + 6, y2 = B.y + B.h / 2, x1 = A.x + W, x2 = B.x;
      let pts;
      if (!blockedAt(f, i, y1)) pts = [[x1, y1], [x2 - 40, y1], [x2 - 40, y2], [x2, y2]];
      else if (!blockedAt(f, i, y2)) pts = [[x1, y1], [x1 + 40, y1], [x1 + 40, y2], [x2, y2]];
      else {
        const yc = Math.max(...pos.filter(Boolean).map((q) => q.y + q.h)) + 14 + corridor * 12;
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
    const y1 = Math.max(...pts.map((q) => q.y + q.h)) + 18;
    groups.push({ label: 'Backbone', x: bbX - 16, y: y0, w: W + 32, h: y1 - y0 });
  }
  const headPts = headAll.map((i) => pos[i]).concat(anchors.filter((a) => a !== last).map((a) => ({ x: detectX, y: anchorY(a), h: H })));
  if (headPts.length) {
    const x0 = Math.min(...headPts.map((q) => q.x)) - 16;
    const y0 = Math.min(...headPts.map((q) => q.y)) - 46;
    const x1 = Math.max(...headPts.map((q) => q.x)) + W + 16;
    const y1 = Math.max(...headPts.map((q) => q.y + q.h)) + 18 + extraBottom;
    groups.push({ label: 'Head', x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
  }
  return { pos, arch: { last, anchors, labels, detectX, groups, backbone, fpn: fpnSorted, pan: panSorted, edgeD } };
}
function onnxLayout() {
  const n = nodes.length;
  const depth = new Array(n).fill(0);
  for (let pass = 0; pass < n; pass++) {
    let changed = false;
    nodes.forEach((node, i) => {
      inputs(node, i).forEach((f) => {
        if (f >= 0 && f < n && depth[i] < depth[f] + 1) {
          depth[i] = depth[f] + 1;
          changed = true;
        }
      });
    });
    if (!changed) break;
  }
  const cols = new Map();
  nodes.forEach((_, i) => {
    const d = depth[i];
    if (!cols.has(d)) cols.set(d, []);
    cols.get(d).push(i);
  });
  const pos = new Array(n);
  [...cols.keys()].sort((a, b) => a - b).forEach((d) => {
    let y = ARCH_TOP;
    cols.get(d).forEach((i) => {
      pos[i] = { x: 48 + d * (W + 110), y, h: H };
      y += H + ARCH_VGAP;
    });
  });
  pinPositions(pos);
  return { pos, arch: { last: -1, anchors: [], labels: [], detectX: 0, groups: [], backbone: [], fpn: [], pan: [], edgeD: {} } };
}
function layout() {
  lastLayout = IS_ONNX ? onnxLayout() : archLayout();
  const p = lastLayout.pos;
  lastLayout.inSide = nodes.map(() => new Set());
  lastLayout.outSide = nodes.map(() => new Set());
  const SIDES = ['top', 'bottom', 'left', 'right'];
  const votes = nodes.map(() => ({ top: [0, 0], bottom: [0, 0], left: [0, 0], right: [0, 0] }));
  const vote = (i, side, dir) => { const v = votes[i] && votes[i][side]; if (v) v[dir] += 1; };
  const last = IS_ONNX ? -1 : nodes.length - 1;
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
