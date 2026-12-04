/** Layout algorithms (port of static/js/core.js archLayout / onnxLayout / layout). */
import { ARCH_TOP, bp, inputs, isOnnx, nodeH, scale, stageOf, type BPNode } from "./state";

export interface Port {
  side: string;
  x: number;
  y: number;
  nx: number;
  ny: number;
  out: boolean;
}

function pinPositions(pos: ({ x: number; y: number; h?: number } | undefined)[]) {
  const last = bp.nodes.length - 1;
  bp.nodes.forEach((n, i) => {
    if ((isOnnx() || i !== last) && n.pos && pos[i]) pos[i] = { ...pos[i]!, x: n.pos.x, y: n.pos.y };
  });
  return pos;
}

function depthMap(): number[] {
  const depth = new Array(bp.nodes.length).fill(0);
  for (let i = 0; i < bp.nodes.length; i++) {
    for (const f of inputs(bp.nodes[i], i)) if (f >= 0 && f < i) depth[i] = Math.max(depth[i], depth[f] + 1);
  }
  return depth;
}

function archLayout() {
  const W = scale.W;
  const depth = depthMap();
  const last = bp.nodes.length - 1;
  let anchors = inputs(bp.nodes[last], last).filter((f) => f >= 0 && f < last);
  anchors = anchors.length ? [...new Set(anchors)] : [last];
  const isBackbone = (i: number) => bp.nodes[i].section === "backbone";
  const fpn = new Set<number>();
  const a0 = anchors[0];
  if (a0 !== last) {
    const stack = [a0];
    const seen = new Set([a0]);
    while (stack.length) {
      const i = stack.pop()!;
      if (!isBackbone(i)) fpn.add(i);
      for (const f of inputs(bp.nodes[i], i)) {
        if (f < 0 || f >= i || f === last || seen.has(f) || isBackbone(f)) continue;
        seen.add(f);
        stack.push(f);
      }
    }
  }
  const backbone = bp.nodes.map((_, i) => i).filter((i) => i !== last && isBackbone(i));
  const headAll = bp.nodes.map((_, i) => i).filter((i) => i !== last && !isBackbone(i));
  const fpnSorted = [...fpn].sort((x, y) => depth[y] - depth[x] || y - x);
  const panSorted = headAll.filter((i) => !fpn.has(i)).sort((x, y) => depth[x] - depth[y] || x - y);
  const bbX = 48;
  const pos: ({ x: number; y: number; h?: number } | undefined)[] = new Array(bp.nodes.length);
  const hs = bp.nodes.map((_, i) => nodeH(i));
  const place = (i: number, x: number, y: number) => {
    pos[i] = { x, y, h: hs[i] };
  };
  let by = ARCH_TOP;
  backbone.forEach((i) => {
    place(i, bbX, by);
    by += hs[i] + scale.VGAP;
  });
  const cols = [fpnSorted, panSorted].filter((c) => c.length);
  // right column offset down one row: P3 detect line goes straight from FPN top row into Detect
  cols.forEach((col, c) => {
    const x = bbX + (backbone.length ? 1 : 0) * scale.GAP + c * scale.GAP;
    let y = ARCH_TOP + c * scale.VGAP;
    col.forEach((i) => {
      place(i, x, y);
      y += hs[i] + scale.VGAP;
    });
  });
  const detectX = (cols.length ? pos[cols[cols.length - 1][0]]!.x : bbX) + scale.GAP;
  pinPositions(pos);
  const anchorY = (a: number) => (a !== last && pos[a] ? pos[a]!.y : ARCH_TOP);
  const midAnchor = anchors[Math.floor((anchors.length - 1) / 2)];
  pos[last] = { x: detectX, y: anchorY(midAnchor), h: hs[last] };
  const labels = anchors.map((a, k) => stageOf(bp.nodes[a]) || "out-" + (k + 1));
  const colOf = (x: number) => Math.round((x - bbX) / scale.GAP);
  const blockedAt = (a: number, b: number, y: number) =>
    bp.nodes.some((n, i) => {
      if (i === a || i === b || i === last) return false;
      const q = pos[i];
      return q && q.x + W > pos[a]!.x + W && q.x < pos[b]!.x && y >= q.y - 1 && y <= q.y + q.h! + 1;
    });
  // adjacent columns cubic; column jumps try source row, target row, then bottom corridor
  const edgeD: Record<string, [number, number][]> = {};
  let corridor = 0;
  let extraBottom = 0;
  bp.nodes.forEach((n, i) => {
    if (i === last) return;
    inputs(n, i).forEach((f) => {
      if (f < 0 || f >= i || f === last) return;
      const A = pos[f];
      const B = pos[i];
      if (!A || !B || Math.abs(A.x - B.x) < 1) return;
      if (colOf(B.x) - colOf(A.x) < 2) return;
      const y1 = A.y + A.h! / 2 + 6;
      const y2 = B.y + B.h! / 2;
      const x1 = A.x + W;
      const x2 = B.x;
      let pts: [number, number][];
      if (!blockedAt(f, i, y1)) pts = [[x1, y1], [x2 - 40, y1], [x2 - 40, y2], [x2, y2]];
      else if (!blockedAt(f, i, y2)) pts = [[x1, y1], [x1 + 40, y1], [x1 + 40, y2], [x2, y2]];
      else {
        const yc = Math.max(...pos.filter(Boolean).map((q) => q!.y + q!.h!)) + 14 + corridor * 12;
        corridor += 1;
        extraBottom = Math.max(extraBottom, corridor * 12 + 6);
        pts = [[x1, y1], [x1 + 40, y1], [x1 + 40, yc], [x2 - 40, yc], [x2 - 40, y2], [x2, y2]];
      }
      edgeD[f + "-" + i] = pts;
    });
  });
  const groups: { label: string; x: number; y: number; w: number; h: number }[] = [];
  if (backbone.length) {
    const pts = backbone.map((i) => pos[i]!);
    const y0 = Math.min(...pts.map((q) => q.y)) - 46;
    const y1 = Math.max(...pts.map((q) => q.y + q.h!)) + 18;
    groups.push({ label: "Backbone", x: bbX - 16, y: y0, w: W + 32, h: y1 - y0 });
  }
  const headPts = headAll.map((i) => pos[i]!).concat(
    anchors.filter((a) => a !== last).map((a) => ({ x: detectX, y: anchorY(a), h: scale.H })),
  );
  if (headPts.length) {
    const x0 = Math.min(...headPts.map((q) => q.x)) - 16;
    const y0 = Math.min(...headPts.map((q) => q.y)) - 46;
    const x1 = Math.max(...headPts.map((q) => q.x)) + W + 16;
    const y1 = Math.max(...headPts.map((q) => q.y + q.h!)) + 18 + extraBottom;
    groups.push({ label: "Head", x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
  }
  return {
    pos,
    arch: { last, anchors, labels, detectX, groups, backbone, fpn: fpnSorted, pan: panSorted, edgeD },
  };
}

function onnxLayout() {
  const n = bp.nodes.length;
  const W = scale.W;
  const depth = new Array(n).fill(0);
  for (let pass = 0; pass < n; pass++) {
    let changed = false;
    bp.nodes.forEach((node, i) => {
      inputs(node, i).forEach((f) => {
        if (f >= 0 && f < n && depth[i] < depth[f] + 1) {
          depth[i] = depth[f] + 1;
          changed = true;
        }
      });
    });
    if (!changed) break;
  }
  const cols = new Map<number, number[]>();
  bp.nodes.forEach((_, i) => {
    const d = depth[i];
    if (!cols.has(d)) cols.set(d, []);
    cols.get(d)!.push(i);
  });
  const pos: ({ x: number; y: number; h?: number } | undefined)[] = new Array(n);
  [...cols.keys()].sort((a, b) => a - b).forEach((d) => {
    let y = ARCH_TOP;
    cols.get(d)!.forEach((i) => {
      pos[i] = { x: 48 + d * (W + 110), y, h: scale.H };
      y += scale.H + scale.VGAP;
    });
  });
  pinPositions(pos);
  return {
    pos,
    arch: {
      last: -1, anchors: [], labels: [], detectX: 0, groups: [],
      backbone: [], fpn: [], pan: [], edgeD: {} as Record<string, any>,
    },
  };
}

function bestPorts(PA: any, PB: any, inSet: Set<string> | null, outSet: Set<string> | null) {
  const W = scale.W;
  const H = scale.H;
  const nodeSides = (P: any): Port[] => {
    const h = P.h || H;
    return [
      { side: "right", x: P.x + W, y: P.y + h / 2, nx: 1, ny: 0, out: true },
      { side: "bottom", x: P.x + W / 2, y: P.y + h, nx: 0, ny: 1, out: true },
      { side: "left", x: P.x, y: P.y + h / 2, nx: -1, ny: 0, out: false },
      { side: "top", x: P.x + W / 2, y: P.y, nx: 0, ny: -1, out: false },
    ];
  };
  let best: { o: Port; i: Port; d: number; score: number } | null = null;
  for (const o of nodeSides(PA)) {
    for (const i of nodeSides(PB)) {
      const dx = i.x - o.x;
      const dy = i.y - o.y;
      const d = Math.hypot(dx, dy) || 1;
      const okOut = o.nx * dx + o.ny * dy >= -1;
      const okIn = i.nx * (o.x - i.x) + i.ny * (o.y - i.y) >= -1;
      const facing = o.nx === 0 && i.nx === 0 && o.ny === -i.ny;
      const clash = (inSet && inSet.has(o.side) ? 2000 : 0) + (outSet && outSet.has(i.side) ? 2000 : 0);
      const score =
        d + (o.out ? 0 : 15) + (i.out ? 15 : 0) - (facing ? 30 : 0) + clash + (okOut ? 0 : 500) + (okIn ? 0 : 500);
      if (!best || score < best.score) best = { o, i, d, score };
    }
  }
  return best!;
}

function shiftPort(port: Port, P: any, Q: any): Port {
  const H = scale.H;
  const W = scale.W;
  if (port.side === "right" || port.side === "left") {
    const dy = Q.y + (Q.h || H) / 2 - (P.y + (P.h || H) / 2);
    return { ...port, y: port.y + Math.max(-12, Math.min(12, dy * 0.18)) };
  }
  const dx = Q.x + W / 2 - (P.x + W / 2);
  return { ...port, x: port.x + Math.max(-30, Math.min(30, dx * 0.18)) };
}

function portCubic(o: Port, i: Port): string {
  const d = Math.hypot(i.x - o.x, i.y - o.y) || 1;
  const k = Math.max(12, Math.min(70, d / 2));
  return `M ${o.x} ${o.y} C ${o.x + o.nx * k} ${o.y + o.ny * k}, ${i.x + i.nx * k} ${i.y + i.ny * k}, ${i.x} ${i.y}`;
}

function portPath(PA: any, PB: any, inSet: Set<string> | null, outSet: Set<string> | null): string {
  const { o, i } = bestPorts(PA, PB, inSet, outSet);
  return portCubic(shiftPort(o, PA, PB), shiftPort(i, PB, PA));
}

export function layout() {
  bp.lastLayout = isOnnx() ? onnxLayout() : archLayout();
  const p = bp.lastLayout.pos;
  bp.lastLayout.inSide = bp.nodes.map(() => new Set<string>());
  bp.lastLayout.outSide = bp.nodes.map(() => new Set<string>());
  const SIDES = ["top", "bottom", "left", "right"];
  const votes = bp.nodes.map(() => ({ top: [0, 0], bottom: [0, 0], left: [0, 0], right: [0, 0] }));
  const vote = (i: number, side: string, dir: number) => {
    const v = votes[i] && (votes[i] as any)[side];
    if (v) v[dir] += 1;
  };
  const last = isOnnx() ? -1 : bp.nodes.length - 1;
  bp.nodes.forEach((n, i) =>
    inputs(n, i).forEach((f) => {
      if (f < 0 || f >= bp.nodes.length || f === i || !p[f] || !p[i]) return;
      const multi = bp.lastLayout.arch && bp.lastLayout.arch.edgeD[f + "-" + i];
      if (i === last || multi) {
        vote(f, "right", 1);
        vote(i, "left", 0);
        return;
      }
      const best = bestPorts(p[f], p[i], null, null);
      vote(f, best.o.side, 1);
      vote(i, best.i.side, 0);
    }),
  );
  votes.forEach((v, i) => {
    SIDES.forEach((side) => {
      const ins = (v as any)[side][0];
      const outs = (v as any)[side][1];
      if (!ins && !outs) return;
      const keepIn = ins > outs || (ins === outs && (side === "top" || side === "left"));
      if (keepIn) bp.lastLayout.inSide[i].add(side);
      else bp.lastLayout.outSide[i].add(side);
    });
  });
  return p;
}

export function edges(): [number, number][] {
  const out: [number, number][] = [];
  bp.nodes.forEach((n, i) =>
    inputs(n, i).forEach((f) => {
      if (f >= 0 && f < bp.nodes.length) out.push([f, i]);
    }),
  );
  return out;
}

export function archEdgePath(a: number, b: number, p: any[]): string {
  const W = scale.W;
  const A = bp.lastLayout.arch;
  const PA = p[a];
  const PB = p[b];
  if (!isOnnx() && b === A.last) {
    const y = PA.y + (PA.h || scale.H) / 2;
    const x1 = PA.x + W;
    const dx = A.detectX;
    const blocked = bp.nodes.some((n, i) => {
      if (i === a || i === A.last) return false;
      const q = p[i];
      return q && q.x >= x1 && q.x + W <= dx + 1 && Math.abs(q.y - PA.y) < (PA.h || scale.H);
    });
    if (!blocked) {
      if (x1 <= dx) return `M ${x1} ${y} L ${dx} ${y}`;
      return portPath(PA, { x: dx, y: PA.y }, null, null);
    }
    const ch = ARCH_TOP - 20;
    const xx = dx - 16;
    return roundedPath([[x1, y], [x1 + 12, y], [x1 + 12, ch], [xx, ch], [xx, y], [dx, y]]);
  }
  const special = A.edgeD[a + "-" + b];
  if (special) return roundedPath(special);
  return portPath(PA, PB, bp.lastLayout.inSide[a], bp.lastLayout.outSide[b]);
}

export function roundedPath(points: [number, number][], radius = 22): string {
  const [x0, y0] = points[0];
  let d = `M ${x0} ${y0}`;
  for (let i = 1; i < points.length - 1; i++) {
    const [px, py] = points[i - 1];
    const [cx, cy] = points[i];
    const [nx, ny] = points[i + 1];
    const inLen = Math.hypot(cx - px, cy - py);
    const outLen = Math.hypot(nx - cx, ny - cy);
    if (!inLen || !outLen) continue;
    const r = Math.min(radius, inLen / 2, outLen / 2);
    d += ` L ${cx - ((cx - px) / inLen) * r} ${cy - ((cy - py) / inLen) * r}`;
    d += ` Q ${cx} ${cy} ${cx + ((nx - cx) / outLen) * r} ${cy + ((ny - cy) / outLen) * r}`;
  }
  const [xn, yn] = points[points.length - 1];
  return `${d} L ${xn} ${yn}`;
}

export function archLabelPos(a: number, b: number, p: any[]) {
  const W = scale.W;
  const A = bp.lastLayout.arch;
  const PA = p[a];
  const PB = p[b];
  if (!isOnnx() && b === A.last) {
    const y = PA.y + (PA.h || scale.H) / 2;
    const x1 = PA.x + W;
    const dx = A.detectX;
    const blocked = bp.nodes.some((n, i) => {
      if (i === a || i === A.last) return false;
      const q = p[i];
      return q && q.x >= x1 && q.x + W <= dx + 1 && Math.abs(q.y - PA.y) < (PA.h || scale.H);
    });
    if (!blocked) return { x: (x1 + dx) / 2, y: y - 6, anchor: "middle" };
    return { x: (x1 + 12 + dx - 16) / 2, y: ARCH_TOP - 24, anchor: "middle" };
  }
  const midY = (PA.y + (PA.h || scale.H) / 2 + PB.y + (PB.h || scale.H) / 2) / 2;
  if (Math.abs(PA.x - PB.x) < 1) return { x: PA.x + W / 2 + 8, y: midY + 6, anchor: "start" };
  return { x: (PA.x + W + PB.x) / 2, y: midY - 6, anchor: "middle" };
}
