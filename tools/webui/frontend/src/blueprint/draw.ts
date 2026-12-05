/** SVG renderer (port of static/js/draw.js) — imperative draw into a <g> element. */
import { archEdgePath, archLabelPos, edges, layout, roundedPath } from "./layout";
import {
  ARCH_TOP,
  argsBrief,
  bp,
  colorOf,
  expHeight,
  expRows,
  expTrunc,
  fmtParams,
  fmtShape,
  fmtShapeHWC,
  inputs,
  isOnnx,
  ncVal,
  nodeH,
  scale,
  sel,
  stageOf,
  trunc,
  version,
} from "./state";

const NS = "http://www.w3.org/2000/svg";

function el(tag: string, attrs: Record<string, any>, parent?: Element): SVGElement {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) {
    const v = attrs[k];
    if ((k === "fill" || k === "stroke") && typeof v === "string" && v.startsWith("var(")) (e.style as any)[k] = v;
    else e.setAttribute(k, v);
  }
  if (parent) parent.appendChild(e);
  return e;
}

function editable(n: any): string {
  return JSON.stringify({ from: n.from, repeat: n.repeat, module: n.module, args: n.args, comment: n.comment });
}

function isEdited(n: any, i: number): boolean {
  const o = n.origin == null ? null : bp.original[n.origin];
  return !o || editable(n) !== editable(o);
}

export function dirtyCount(): number {
  return bp.nodes.filter((n, i) => isEdited(n, i)).length;
}

type Handlers = {
  select: (i: number) => void;
  openNodeMenu: (ev: MouseEvent, i: number) => void;
  openDetectMenu: (ev: MouseEvent, anchor: number, label: string) => void;
  startNodeDrag: (ev: PointerEvent, i: number) => void;
  startLinkDrag: (ev: PointerEvent, i: number) => void;
  resetNodePos: (i: number) => void;
  showTip: (i: number) => void;
  hideTip: () => void;
};

let handlers: Handlers;

export function setHandlers(h: Handlers) {
  handlers = h;
}

function nodeInputRows(n: any, i: number) {
  const froms = n.from.map((f: number) => (f < 0 ? i + f : f));
  const shapes = n.inputs || [];
  const rows: { id: any; shape: string }[] = [];
  const count = Math.min(3, Math.max(froms.length, shapes.length));
  for (let k = 0; k < count; k++) {
    const f = froms[k];
    rows.push({ id: f == null ? "?" : f >= 0 ? f : f === -1 ? "img" : "?", shape: fmtShapeHWC(shapes[k]) || "—" });
  }
  return rows;
}

function drawDetailBody(node: Element, info: any, id: number) {
  const W = scale.W;
  const H = scale.H;
  const leftW = 100;
  const rightX = W - 100;
  el("line", { x1: leftW, y1: 6, x2: leftW, y2: H - 6, stroke: "var(--bp-bd)", "stroke-width": 1 }, node);
  el("line", { x1: rightX, y1: 6, x2: rightX, y2: H - 6, stroke: "var(--bp-bd)", "stroke-width": 1 }, node);
  el("text", { x: 8, y: 15, "font-size": 9, fill: "var(--bp-mut)" }, node).textContent = "输入";
  info.inputs.forEach((r: any, k: number) => {
    el("text", { x: 8, y: 34 + k * 17, "font-size": 9, fill: "var(--bp-fg)" }, node).textContent = `${r.id} · ${r.shape}`;
  });
  el("text", { x: leftW + 10, y: 30, "font-size": 11, fill: "var(--bp-fg)" }, node).textContent = `#${id}`;
  el(
    "text",
    { x: leftW + 36, y: 30, "font-size": info.name.length > 14 ? 11 : 12, fill: "var(--bp-fg)" },
    node,
  ).textContent = info.name;
  const args = info.args || "—";
  el(
    "text",
    { x: rightX - 10, y: 30, "font-size": args.length > 22 ? 8 : 9, fill: "var(--bp-mut)", "text-anchor": "end" },
    node,
  ).textContent = args;
  el(
    "text",
    { x: leftW + 10, y: 66, "font-size": 9.5, fill: "var(--bp-mut)" },
    node,
  ).textContent = info.params == null ? "—" : `${info.params.toLocaleString()} params`;
  el(
    "text",
    { x: rightX - 10, y: 66, "font-size": 9.5, fill: "var(--bp-mut)", "text-anchor": "end" },
    node,
  ).textContent = info.stage || "—";
  el("text", { x: rightX + 10, y: 15, "font-size": 9, fill: "var(--bp-mut)" }, node).textContent = "输出";
  el("text", { x: rightX + 10, y: 34, "font-size": 10, fill: "var(--bp-fg)" }, node).textContent = info.output || "—";
  const cons = info.consumers || [];
  if (cons.length) {
    const lines: string[] = [];
    let cur = "→";
    cons.forEach((c: number) => {
      const add = (cur === "→" ? " " : ", ") + c;
      if (cur !== "→" && (cur + add).length > 12) {
        lines.push(cur);
        cur = String(c);
      } else cur += add;
    });
    if (cur) lines.push(cur);
    const t = el("text", { x: rightX + 10, y: 52, "font-size": 8.5, fill: "var(--bp-mut)" }, node);
    lines.slice(0, 4).forEach((line, k) => {
      el("tspan", { x: rightX + 10, dy: k ? 13 : 0 }, t).textContent = line;
    });
  }
}

function drawExpandedBody(node: Element, i: number) {
  const W = scale.W;
  const ex = bp.expansions[i];
  const rows = expRows(i);
  const hTot = nodeH(i);
  const top = 44;
  const rowH = 30;
  const cut = expTrunc(i);
  el("text", { x: 8, y: 15, "font-size": 11, fill: "var(--bp-fg)" }, node).textContent = `#${i} ${trunc(bp.nodes[i].module, 12)}`;
  el(
    "text",
    { x: W - 8, y: 15, "font-size": 8.5, fill: "var(--bp-mut)", "text-anchor": "end" },
    node,
  ).textContent = `⊟ ${ex.graph.total || ex.graph.nodes.length} 步`;
  const inShapes = (bp.nodes[i].inputs || []).map((s: any) => fmtShapeHWC(s) || fmtShape(s)).filter(Boolean);
  const inText = inShapes.length
    ? `输入 ${inShapes[0]}${inShapes.length > 1 ? " +" + (inShapes.length - 1) : ""}`
    : "输入";
  el(
    "rect",
    { x: 6, y: 22, width: W - 12, height: 16, rx: 4, fill: "var(--bp-bg)", stroke: "var(--bp-bd)", "stroke-width": 1 },
    node,
  );
  el("text", { x: 11, y: 33, "font-size": 8.5, fill: "var(--bp-fg)" }, node).textContent = trunc(inText, 22);
  rows.forEach((g) => {
    (g.from || []).forEach((f: number) => {
      let y0: number;
      if (f < 0) y0 = 38;
      else if (rows[f]) y0 = top + f * rowH + 26;
      else return;
      const y1 = top + g.i * rowH;
      const cx = W / 2;
      const d =
        f >= 0 && g.i - f > 1
          ? roundedPath([[cx + 18, y0], [W - 5, y0 + 4], [W - 5, y1 - 4], [cx + 18, y1]], 5)
          : `M ${cx} ${y0} C ${cx} ${y0 + 10}, ${cx} ${y1 - 10}, ${cx} ${y1}`;
      el(
        "path",
        { d, fill: "none", stroke: "var(--bp-bd)", "stroke-width": 1.1, "marker-end": "url(#arrow)", opacity: 0.8 },
        node,
      );
    });
  });
  rows.forEach((g, k) => {
    const y = top + k * rowH;
    const col = colorOf(g.type);
    el(
      "rect",
      { x: 6, y, width: W - 12, height: 26, rx: 5, fill: col, "fill-opacity": 0.14, stroke: col, "stroke-width": 1 },
      node,
    );
    el("text", { x: 11, y: y + 10, "font-size": 9, fill: "var(--bp-fg)" }, node).textContent = trunc(
      g.call > 1 ? `${g.type} ×${g.call}` : g.type,
      16,
    );
    el(
      "text",
      { x: W - 11, y: y + 10, "font-size": 8, fill: "var(--bp-mut)", "text-anchor": "end" },
      node,
    ).textContent = fmtParams(g.params);
    el("text", { x: 11, y: y + 21, "font-size": 7.5, fill: "var(--bp-mut)" }, node).textContent = trunc(g.name, 10);
    el(
      "text",
      { x: W - 11, y: y + 21, "font-size": 7.5, fill: "var(--bp-mut)", "text-anchor": "end" },
      node,
    ).textContent = fmtShapeHWC(g.shape) || "—";
  });
  if (cut) {
    el(
      "text",
      { x: W / 2, y: top + rows.length * rowH + 10, "font-size": 7.5, fill: "var(--bp-mut)", "text-anchor": "middle" },
      node,
    ).textContent = `… 共 ${ex.graph.total || ex.graph.nodes.length} 个`;
  }
  const oy = hTot - 30;
  el(
    "rect",
    { x: 6, y: oy, width: W - 12, height: 18, rx: 4, fill: "var(--bp-bg)", stroke: "var(--bp-bd)", "stroke-width": 1 },
    node,
  );
  el("text", { x: 11, y: oy + 12, "font-size": 8.5, fill: "var(--bp-fg)" }, node).textContent = trunc(
    `输出 ${fmtShapeHWC(bp.nodes[i].shape) || fmtShape(bp.nodes[i].shape)}`,
    22,
  );
}

function drawNode(g: Element, i: number, p: any[]) {
  const W = scale.W;
  const H = scale.H;
  const n = bp.nodes[i];
  const col = colorOf(n.op_kind || n.module);
  const node = el("g", { transform: `translate(${p[i].x},${p[i].y})`, style: "cursor:grab" }, g);
  node.dataset.node = String(i);
  const edited = isEdited(n, i);
  const h = nodeH(i);
  el(
    "rect",
    {
      width: W,
      height: h,
      rx: 7,
      fill: col,
      "fill-opacity": i === sel.value ? 0.3 : 0.16,
      stroke: i === sel.value ? "var(--bp-acc)" : col,
      "stroke-width": i === sel.value ? 2.4 : 1.3,
    },
    node,
  );
  if (expHeight(i)) {
    drawExpandedBody(node, i);
  } else if (bp.detailOn) {
    drawDetailBody(
      node,
      {
        name: n.module,
        args: argsBrief(n) || n.args.map(String).join(","),
        params: n.params,
        stage: stageOf(n),
        inputs: nodeInputRows(n, i),
        output: fmtShapeHWC(n.shape) || fmtShape(n.shape),
        consumers: edges().filter((e) => e[0] === i).map((e) => e[1]),
      },
      i,
    );
  } else {
    const divX = W - 36;
    el("line", { x1: divX, y1: 6, x2: divX, y2: H - 6, stroke: "var(--bp-bd)", "stroke-width": 1 }, node);
    el("text", { x: 8, y: 17, "font-size": 12, fill: "var(--bp-fg)" }, node).textContent = trunc(n.module, 14);
    el("text", { x: 8, y: 32, "font-size": 10.5, fill: "var(--bp-mut)" }, node).textContent = trunc(argsBrief(n), 16);
    el(
      "text",
      { x: divX + 18, y: 17, "font-size": 11, fill: "var(--bp-fg)", "text-anchor": "middle" },
      node,
    ).textContent = String(i);
    const st = isOnnx() ? (n.op_count ? `${n.op_count} op` : "") : stageOf(n);
    if (st) {
      el(
        "text",
        { x: divX + 18, y: 32, "font-size": 9.5, fill: "var(--bp-mut)", "text-anchor": "middle" },
        node,
      ).textContent = st;
    }
  }
  if (edited) el("circle", { cx: W - 8, cy: 9, r: 3, fill: "#f59e0b" }, node);
  if (bp.expansions[i] && !expHeight(i)) {
    el("text", { x: W + 7, y: 13, "font-size": 11, fill: "var(--bp-acc)", "text-anchor": "start" }, node).textContent = "⊟";
  }
  if (!isOnnx()) {
    const outPort = el("circle", { cx: W, cy: h / 2, r: 4.5, class: "bp-port out" }, node);
    outPort.addEventListener("pointerdown", (ev) => handlers.startLinkDrag(ev as PointerEvent, i));
    el("circle", { cx: 0, cy: h / 2, r: 4.5, class: "bp-port in" }, node);
  }
  node.addEventListener("click", (ev) => {
    ev.stopPropagation();
    handlers.select(i);
  });
  node.addEventListener("contextmenu", (ev) => handlers.openNodeMenu(ev as MouseEvent, i));
  node.addEventListener("pointerdown", (ev) => handlers.startNodeDrag(ev as PointerEvent, i));
  node.addEventListener("dblclick", (ev) => {
    ev.stopPropagation();
    handlers.resetNodePos(i);
  });
  node.addEventListener("mouseenter", () => {
    if (i !== sel.value) node.setAttribute("opacity", "0.82");
    handlers.showTip(i);
  });
  node.addEventListener("mouseleave", () => {
    node.removeAttribute("opacity");
    handlers.hideTip();
  });
}

function drawArchGroups(g: Element) {
  const W = scale.W;
  const A = bp.lastLayout.arch;
  const p = bp.lastLayout.pos;
  A.groups.forEach((grp: any) => {
    el(
      "rect",
      {
        class: "arch-group",
        x: grp.x,
        y: grp.y,
        width: grp.w,
        height: grp.h,
        rx: 12,
        fill: "var(--bp-card)",
        "fill-opacity": 0.3,
        stroke: "var(--bp-bd)",
        "stroke-dasharray": "6 5",
      },
      g,
    );
    el(
      "text",
      { x: grp.x + 12, y: grp.y + 17, "font-size": 12, "font-weight": 600, fill: "var(--bp-fg)" },
      g,
    ).textContent = grp.label;
  });
  const head = A.groups.find((grp: any) => grp.label === "Head");
  if (!head) return;
  const colXs = [...new Set<number>((A.fpn as number[]).concat(A.pan as number[]).map((i) => p[i].x))].sort(
    (x, y) => x - y,
  );
  colXs.slice(1).concat(A.detectX as number).forEach((x) => {
    el(
      "line",
      {
        x1: x - 16,
        y1: head.y + 6,
        x2: x - 16,
        y2: head.y + head.h - 8,
        stroke: "var(--bp-bd)",
        "stroke-dasharray": "3 5",
        opacity: 0.9,
      },
      g,
    );
  });
  void W;
}

function drawArchEdge(g: Element, a: number, b: number, p: any[], hot: boolean) {
  el(
    "path",
    {
      d: archEdgePath(a, b, p),
      fill: "none",
      stroke: hot ? "var(--bp-acc)" : "var(--bp-bd)",
      "stroke-width": hot ? 2.2 : 1.3,
      "marker-end": "url(#arrow)",
      opacity: hot ? 1 : 0.75,
    },
    g,
  );
}

function drawArchLabels(g: Element, p: any[]) {
  const A = bp.lastLayout.arch;
  for (const [a, b] of edges()) {
    if (b !== A.last && b !== a + 1) continue;
    const label = fmtShapeHWC(bp.nodes[a].shape);
    if (!label) continue;
    const pos = archLabelPos(a, b, p);
    el(
      "text",
      {
        x: pos.x,
        y: pos.y,
        "font-size": 9,
        fill: "var(--bp-mut)",
        "text-anchor": pos.anchor,
        "paint-order": "stroke",
        stroke: "var(--bp-bg)",
        "stroke-width": 3,
        "stroke-linejoin": "round",
      },
      g,
    ).textContent = label;
  }
}

function drawArchDetects(g: Element, p: any[]) {
  const W = scale.W;
  const H = scale.H;
  const A = bp.lastLayout.arch;
  A.anchors.forEach((a: number, k: number) => {
    const y = a === A.last ? p[A.last].y : p[a].y + ((p[a].h || H) - H) / 2;
    const box = el("g", { transform: `translate(${A.detectX},${y})`, style: "cursor:pointer" }, g);
    box.dataset.node = String(A.last);
    const hot = sel.value === A.last;
    el(
      "rect",
      {
        width: W,
        height: H,
        rx: 7,
        fill: "#eab308",
        "fill-opacity": hot ? 0.3 : 0.16,
        stroke: hot ? "var(--bp-acc)" : "#eab308",
        "stroke-width": hot ? 2.4 : 1.3,
      },
      box,
    );
    if (bp.detailOn) {
      const last = bp.nodes[A.last];
      drawDetailBody(
        box,
        {
          name: bp.nodes[A.last].module || "Detect",
          args: argsBrief(last),
          params: last.params,
          stage: A.labels[k],
          inputs: [{ id: a, shape: fmtShapeHWC(bp.nodes[a].shape) || "—" }],
          output: fmtShapeHWC(last.shape) || fmtShape(last.shape),
          consumers: [],
        },
        A.last,
      );
    } else {
      el("text", { x: 8, y: 17, "font-size": 12, fill: "var(--bp-fg)" }, box).textContent = bp.nodes[A.last].module || "Detect";
      const ncv = ncVal.value == null ? bp.nodes[A.last].args[0] : ncVal.value;
      el("text", { x: 8, y: 32, "font-size": 10.5, fill: "var(--bp-mut)" }, box).textContent =
        `${A.labels[k]} · nc=${ncv === undefined ? "?" : ncv}`;
    }
    box.addEventListener("click", (ev) => {
      ev.stopPropagation();
      handlers.select(A.last);
    });
    box.addEventListener("contextmenu", (ev) => handlers.openDetectMenu(ev as MouseEvent, a, A.labels[k]));
    box.addEventListener("mouseenter", () => handlers.showTip(A.last));
    box.addEventListener("mouseleave", handlers.hideTip);
  });
}

/** Full redraw: layout + rebuild SVG contents of `viewG`. */
export function draw(viewG: SVGGElement) {
  handlers?.hideTip();
  const p = layout();
  viewG.innerHTML = "";
  viewG.setAttribute("transform", `translate(${bp.view.x},${bp.view.y}) scale(${bp.view.k})`);
  const A = bp.lastLayout.arch;
  if (isOnnx()) {
    for (const [a, b] of edges()) drawArchEdge(viewG, a, b, p, sel.value >= 0 && (a === sel.value || b === sel.value));
    bp.nodes.forEach((_, i) => drawNode(viewG, i, p));
  } else {
    drawArchGroups(viewG);
    if (bp.linkDrag && bp.lastLayout.pos[bp.linkDrag.from]) {
      const P = bp.lastLayout.pos[bp.linkDrag.from];
      el(
        "path",
        {
          d: "M " + (P.x + scale.W) + " " + (P.y + (P.h || scale.H) / 2) + " L " + bp.linkDrag.x + " " + bp.linkDrag.y,
          class: "bp-link-temp",
        },
        viewG,
      );
    }
    for (const [a, b] of edges()) {
      const hot = sel.value >= 0 && (b === sel.value || a === sel.value);
      drawArchEdge(viewG, a, b, p, hot);
    }
    bp.nodes.forEach((_, i) => {
      if (i !== A.last) drawNode(viewG, i, p);
    });
    drawArchDetects(viewG, p);
    if (!bp.detailOn) drawArchLabels(viewG, p);
    Object.keys(bp.expansions).forEach((key) => {
      const i = Number(key);
      if (i === A.last && p[i] && bp.expansions[i].rows) drawExpansionCard(viewG, i, p[i]);
    });
  }
}

function drawExpansionCard(g: Element, i: number, p: any) {
  const ex = bp.expansions[i];
  const rows = ex.rows.slice(0, 22);
  const rowH = 13;
  const pad = 8;
  const wCard = 300;
  const hidden = ex.rows.length - rows.length;
  const hCard = pad * 2 + 16 + rows.length * rowH + (hidden > 0 || ex.truncated ? 11 : 0);
  const x = p.x;
  const y = p.y + scale.H + 6;
  el(
    "rect",
    {
      class: "expand-card",
      x,
      y,
      width: wCard,
      height: hCard,
      rx: 7,
      fill: "var(--bp-card)",
      stroke: "var(--bp-acc)",
      "fill-opacity": 0.98,
    },
    g,
  );
  const title = el("text", { x: x + pad, y: y + 13, "font-size": 10.5, fill: "var(--bp-fg)" }, g);
  title.textContent = `#${i} ${ex.type} · ${ex.params.toLocaleString()} params · ${ex.rows.length} 子模块`;
  rows.forEach((r: any, k: number) => {
    const yy = y + pad + 20 + k * rowH;
    el("text", { x: x + pad + r.depth * 10, y: yy, "font-size": 10, fill: "var(--bp-fg)" }, g).textContent = trunc(
      r.act ? `${r.type} · ${r.act}` : r.type,
      20,
    );
    el("text", { x: x + pad + 170, y: yy, "font-size": 9.5, fill: "var(--bp-mut)" }, g).textContent = trunc(r.name, 14);
    el(
      "text",
      { x: x + wCard - pad, y: yy, "font-size": 9.5, fill: "var(--bp-mut)", "text-anchor": "end" },
      g,
    ).textContent = r.shape ? fmtShape(r.shape) : "—";
  });
  if (hidden > 0 || ex.truncated) {
    el("text", { x: x + pad, y: y + hCard - 5, "font-size": 9.5, fill: "var(--bp-mut)" }, g).textContent =
      `… 共 ${ex.rows.length} 项，完整列表见右侧面板`;
  }
}

/** Expose for dirty badge updates (called by component after draw). */
export function readDirty(): number {
  void version;
  return dirtyCount();
}
