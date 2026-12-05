<script setup lang="ts">
/** Native Vue port of the blueprint canvas editor (toolbar + SVG canvas + inspector + context menu). */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import "./blueprint.css";
import { draw, dirtyCount, setHandlers } from "./draw";
import {
  addHeadScale,
  absFrom,
  applyFields,
  appendOutputHead,
  connectLayers,
  copyYAML,
  downloadYAML,
  editedPath,
  insertAfter,
  insertModule,
  invalidate,
  online,
  parseArgs,
  push,
  redo,
  removeHeadScale,
  removeNode,
  removeOutputHead,
  resetAll,
  resetNodePos,
  revertNode,
  saveAs,
  saveDefault,
  select,
  setHeadType,
  toYAML,
  toggleExpand,
  undo,
} from "./editor";
import { edges } from "./layout";
import {
  ACTS,
  act,
  HEAD_TYPES,
  MOD_DEFAULTS,
  applyScale,
  bp,
  bump,
  busy,
  fmtShape,
  fmtShapeHWC,
  headDefaultArgs,
  inputs,
  isOnnx,
  isHeadModule,
  ncTouched,
  ncVal,
  sel,
  scale,
  setStatus,
  stageOf,
  statusErr,
  statusMsg,
  stale,
  imgsz,
  version,
  type BPData,
} from "./state";

const props = defineProps<{ data: BPData | null }>();

const svgRef = ref<SVGSVGElement | null>(null);
const viewRef = ref<SVGGElement | null>(null);
const canvasRef = ref<HTMLDivElement | null>(null);
const tipRef = ref<HTMLDivElement | null>(null);

// ---- inspector form ----
const form = ref({ from: "", rep: 1, mod: "", args: "", cmt: "" });
const showExpandTree = ref(false);

function syncForm() {
  const i = sel.value;
  if (i < 0 || !bp.nodes[i]) return;
  const n = bp.nodes[i];
  form.value = {
    from: n.from.join(", "),
    rep: n.repeat,
    mod: n.module,
    args: n.args.map((a: any) => (typeof a === "string" ? JSON.stringify(a) : String(a))).join(", "),
    cmt: n.comment || "",
  };
  showExpandTree.value = !!bp.expansions[i];
}

watch(sel, syncForm);
watch(
  () => [bp.nodes.length, bp.hist.length],
  () => syncForm(),
);
watch(
  () => {
    void version.value;
    const n = bp.nodes[sel.value];
    return n ? [sel.value, n.from.join(","), n.module, n.args.map(String).join(","), n.repeat] : [sel.value];
  },
  () => syncForm(),
);

const selectedNode = computed(() => {
  void version.value;
  return sel.value >= 0 ? bp.nodes[sel.value] : null;
});
const dirty = computed(() => {
  void version.value;
  return dirtyCount();
});
const versionTick = ref(0);
watch(
  () => [sel.value, act.value, ncVal.value],
  () => versionTick.value++,
);

const chips = computed(() => {
  void version.value;
  if (isOnnx()) return `ONNX · ${bp.nodes.length} 组 · ${(bp.data?.params_total || 0).toLocaleString()} params`;
  return `nc=${ncVal.value == null ? "?" : ncVal.value} · ${act.value} · ${bp.nodes.length} layers · ${(bp.data?.params_total || 0).toLocaleString()} params`;
});

const fname = computed(() => bp.data?.source.name || "");
const srcRel = computed(() => bp.data?.source.rel || bp.data?.source.path || "");
const actOptions = computed(() => (ACTS.includes(act.value) ? ACTS : [act.value, ...ACTS]));

// ---- extra structure editing controls ----
const isLast = computed(() => sel.value >= 0 && sel.value === bp.nodes.length - 1);
const fromChips = computed(() => {
  void version.value;
  const n = selectedNode.value;
  if (!n) return [];
  return n.from.map((f, k) => ({ k, abs: f < 0 ? sel.value + f : f }));
});
const fromCandidates = computed(() => {
  void version.value;
  const n = selectedNode.value;
  if (!n) return [];
  const abs = n.from.map((f) => (f < 0 ? sel.value + f : f));
  const lastHead = sel.value === bp.nodes.length - 1 && isHeadModule(n.module);
  const out: number[] = [];
  for (let k = -1; k < sel.value; k++) {
    if (abs.includes(k)) continue;
    if (lastHead && k === -1) continue;
    out.push(k);
  }
  return out;
});
const fromPick = ref(-1);
const headPick = ref(-1);
const headType = computed(() => {
  void version.value;
  const n = selectedNode.value;
  return n && isHeadModule(n.module) ? n.module : "custom";
});
watch(
  fromCandidates,
  (list) => {
    if (!list.includes(fromPick.value)) fromPick.value = list[0] ?? -1;
  },
  { immediate: true },
);
watch(
  fromCandidates,
  (list) => {
    if (!list.includes(headPick.value)) headPick.value = list[0] ?? -1;
  },
  { immediate: true },
);

function removeFrom(k: number) {
  if (sel.value < 0) return;
  const n = bp.nodes[sel.value];
  if (n.from.length <= 1) return setStatus("至少保留一个输入", true);
  push();
  n.from.splice(k, 1);
  invalidate();
  bump();
  syncForm();
}

function addFrom() {
  if (sel.value < 0 || !fromCandidates.value.length) return setStatus("没有可添加的层", true);
  push();
  bp.nodes[sel.value].from.push(fromPick.value);
  invalidate();
  bump();
  syncForm();
}

function setFromPrev() {
  if (sel.value < 0) return;
  push();
  bp.nodes[sel.value].from = sel.value > 0 ? [sel.value - 1] : [-1];
  invalidate();
  bump();
  syncForm();
}

function setFromImage() {
  if (sel.value < 0) return;
  if (isLast.value && isHeadModule(bp.nodes[sel.value].module)) return setStatus("输出头不能直接接图像", true);
  push();
  bp.nodes[sel.value].from = [-1];
  invalidate();
  bump();
  syncForm();
}

function onHeadTypeChange(ev: Event) {
  const value = (ev.target as HTMLSelectElement).value;
  if (value === "custom") return setStatus("直接修改 module/args 定义自定义输出头");
  if (sel.value >= 0) setHeadType(sel.value, value);
}

function addDetectScale() {
  if (sel.value < 0 || !fromCandidates.value.length) return setStatus("没有可添加的层", true);
  addHeadScale(sel.value, headPick.value);
}

function removeWholeHead() {
  if (sel.value < 0) return;
  if (!confirm("删除整个输出头？模型将暂时没有输出头，可之后重新追加。")) return;
  removeOutputHead(sel.value);
}

const showAdd = ref(false);
const addAnchor = ref(-1);
const addForm = ref({ module: "Conv", position: "after", section: "backbone", repeat: 1, from: "", args: "64, 3, 1" });
const addHint = ref("");

function defaultArgsText(module: string) {
  return (MOD_DEFAULTS[module] || ["nc"]).map((v) => (v === null ? "None" : v)).join(", ");
}

function openAdd(anchor: number, position = "after", section?: string, module = "Conv") {
  if (isOnnx()) return;
  addAnchor.value = Number.isInteger(anchor) ? anchor : -1;
  const op = position || "after";
  const sec =
    section || (op === "end_backbone" ? "backbone" : op === "before_head" ? "head" : bp.nodes[addAnchor.value]?.section || "backbone");
  addForm.value = { module, position: op, section: sec, repeat: 1, from: "", args: defaultArgsText(module) };
  updateAddDefaults();
  showAdd.value = true;
}

function updateAddDefaults() {
  const op = addForm.value.position;
  let sec = addForm.value.section;
  if (op === "end_backbone") sec = "backbone";
  if (op === "before_head") sec = "head";
  addForm.value.section = sec;
  const boundary = bp.nodes.findIndex((n) => n.section === "head");
  const bound = boundary < 0 ? bp.nodes.length : boundary;
  let idx: number;
  if (op === "after") idx = addAnchor.value + 1;
  else if (op === "before_head") idx = bp.nodes.length ? bp.nodes.length - 1 : 0;
  else if (op === "end_backbone") idx = bound;
  else idx = bp.nodes.length;
  idx = sec === "backbone" ? Math.min(idx, bound) : Math.max(idx, bound);
  idx = Math.max(0, Math.min(idx, bp.nodes.length));
  addForm.value.from = idx > 0 ? String(idx - 1) : "-1";
  addHint.value = "将插入到索引 " + idx + "，段 " + sec + "；from 默认指向上一层。";
}

function onAddModuleChange() {
  addForm.value.args = defaultArgsText(addForm.value.module);
}

function submitAdd() {
  const ok = insertModule({
    anchor: addAnchor.value,
    position: addForm.value.position,
    section: addForm.value.section,
    module: addForm.value.module,
    repeat: addForm.value.repeat,
    fromText: addForm.value.from,
    argsText: addForm.value.args,
  });
  if (ok) {
    showAdd.value = false;
    syncForm();
  }
}

// ---- context menu ----
const menu = ref<{ x: number; y: number; title: string; items: { label: string; run: () => void; disabled?: boolean }[] } | null>(null);

function showMenu(x: number, y: number, title: string, items: typeof menu.value extends null ? never : any[]) {
  menu.value = { x, y, title, items };
  void nextTick(() => {
    const el = document.getElementById("bp-ctxmenu");
    if (!el) return;
    const r = el.getBoundingClientRect();
    menu.value!.x = Math.max(6, Math.min(x, window.innerWidth - r.width - 8));
    menu.value!.y = Math.max(6, Math.min(y, window.innerHeight - r.height - 8));
  });
}

function hideMenu() {
  menu.value = null;
}

function openNodeMenu(ev: MouseEvent, i: number) {
  if (!bp.nodes[i]) return;
  ev.preventDefault();
  ev.stopPropagation();
  hideTip();
  select(i);
  if (isOnnx()) {
    showMenu(ev.clientX, ev.clientY, `#${i} · ${bp.nodes[i].module}`, [
      { label: "查看节点", run: () => select(i) },
      { label: "复位节点位置", disabled: !bp.nodes[i].pos, run: () => resetNodePos(i) },
    ]);
    return;
  }
  const last = i === bp.nodes.length - 1;
  const items: any[] = [
    { label: "编辑节点", run: () => select(i) },
    { label: last ? "输出头前插入模块…" : "插入模块…", run: () => openAdd(i, last ? "before_head" : "after") },
    { label: "快速插入 Conv", disabled: last, run: () => insertAfter(i) },
    { label: "删除该层", disabled: last, run: () => removeNode(i) },
    { label: "复位节点位置", disabled: !bp.nodes[i].pos, run: () => resetNodePos(i) },
  ];
  if (last) items.push({ label: "删除整个输出头…", run: () => removeWholeHead() });
  const lastIndex = bp.nodes.length - 1;
  if (last && !isHeadModule(bp.nodes[lastIndex].module)) {
    items.push({ label: "追加输出头…", run: () => openAdd(lastIndex, "end", "head", "Detect") });
  }
  if (online()) {
    items.push({ label: bp.expansions[i] ? "收起内部结构" : "展开内部结构", run: () => toggleExpand(i) });
  }
  showMenu(ev.clientX, ev.clientY, `#${i} · ${bp.nodes[i].module}`, items);
}

function openDetectMenu(ev: MouseEvent, anchor: number, label: string) {
  ev.preventDefault();
  ev.stopPropagation();
  hideTip();
  const last = bp.nodes.length - 1;
  select(last);
  const count = inputs(bp.nodes[last], last).length;
  const items: any[] = [
    { label: "编辑输出头", run: () => select(last) },
    {
      label: "添加检测尺度",
      run: () => {
        select(last);
        void nextTick(() => {
          const el = document.getElementById("bp-head-pick") as HTMLSelectElement | null;
          el?.focus();
        });
      },
    },
    { label: `删除 ${label} 头`, disabled: count <= 1, run: () => removeHeadScale(anchor, label) },
    { label: "删除整个输出头…", run: () => removeWholeHead() },
  ];
  if (online()) {
    items.push({ label: bp.expansions[last] ? "收起内部结构" : "展开内部结构", run: () => toggleExpand(last) });
  }
  showMenu(ev.clientX, ev.clientY, `${bp.nodes[last].module} · ${label}`, items);
}

function onCanvasContext(ev: MouseEvent) {
  if (menu.value) return;
  ev.preventDefault();
  hideTip();
  select(-1);
  showMenu(ev.clientX, ev.clientY, "画布", [
    { label: "插入模块…", disabled: isOnnx(), run: () => openAdd(sel.value >= 0 ? sel.value : bp.nodes.length - 1, sel.value >= 0 ? "after" : "before_head") },
    {
      label: "追加输出头…",
      disabled: isOnnx() || !bp.nodes.length || isHeadModule(bp.nodes[bp.nodes.length - 1].module),
      run: () => openAdd(bp.nodes.length - 1, "end", "head", "Detect"),
    },
    { label: "适应窗口", run: () => fit(true) },
    { label: "重置视图", run: () => fit(false) },
    { label: "取消选择", run: () => select(-1) },
  ]);
}

// ---- tooltip ----
function showTip(i: number) {
  const tip = tipRef.value;
  const canvas = canvasRef.value;
  if (!tip || !canvas || bp.detailOn || bp.expansions[i] || dragState.nodeDrag) return;
  const n = bp.nodes[i];
  const p = bp.lastLayout?.pos[i];
  if (!n || !p) return;
  const ins = (n.inputs || []).map((s: any) => fmtShapeHWC(s) || fmtShape(s)).filter(Boolean);
  const rows: [string, string][] = [
    ["输入", ins.length ? ins.join(" + ") : "—"],
    ["输出", fmtShapeHWC(n.shape) || fmtShape(n.shape)],
    ["参数量", n.params == null ? "—" : n.params.toLocaleString()],
  ];
  const st = stageOf(n);
  if (st) rows.push(["阶段", st]);
  rows.push(["from", `${n.from.join(", ")} → ${absFrom(n.from.join(", "), i)}`]);
  if (n.args && n.args.length) rows.push(["args", n.args.map(String).join(", ")]);
  tip.innerHTML =
    `<div class="tip-head">#${i} · ${n.module}${n.type && n.type !== n.module ? " · " + n.type : ""}</div>` +
    rows.map(([k, v]) => `<div class="tip-row"><span>${k}</span><b>${v}</b></div>`).join("");
  tip.style.display = "block";
  const rect = canvas.getBoundingClientRect();
  const x = bp.view.x + (p.x + scale.W) * bp.view.k + 10;
  const y = bp.view.y + p.y * bp.view.k;
  tip.style.left = Math.max(6, Math.min(x, rect.width - tip.offsetWidth - 6)) + "px";
  tip.style.top = Math.max(6, Math.min(y, rect.height - tip.offsetHeight - 6)) + "px";
}

function hideTip() {
  if (tipRef.value) tipRef.value.style.display = "none";
}

// ---- pan / zoom / node drag ----
const dragState = { pan: null as any, nodeDrag: null as any, lastTap: { i: -1, t: 0 } };

function onWheel(ev: WheelEvent) {
  ev.preventDefault();
  const svg = svgRef.value!;
  const r = svg.getBoundingClientRect();
  const mx = ev.clientX - r.left;
  const my = ev.clientY - r.top;
  const k2 = Math.min(2.2, Math.max(0.18, bp.view.k * (ev.deltaY < 0 ? 1.12 : 0.89)));
  bp.view.x = mx - ((mx - bp.view.x) * k2) / bp.view.k;
  bp.view.y = my - ((my - bp.view.y) * k2) / bp.view.k;
  bp.view.k = k2;
  redraw();
}

function onPointerDown(ev: PointerEvent) {
  if (ev.button !== 0) return;
  dragState.pan = { x: ev.clientX, y: ev.clientY, vx: bp.view.x, vy: bp.view.y };
  canvasRef.value?.classList.add("dragging");
}

function svgPoint(ev: PointerEvent) {
  const m = svgRef.value!.getScreenCTM();
  if (!m) return { x: 0, y: 0 };
  const q = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(m.inverse());
  return { x: (q.x - bp.view.x) / bp.view.k, y: (q.y - bp.view.y) / bp.view.k };
}

function startNodeDrag(ev: PointerEvent, i: number) {
  if (ev.button !== 0) return;
  ev.stopPropagation();
  hideTip();
  if (!isOnnx() && i === bp.nodes.length - 1) return;
  const now = performance.now();
  if (dragState.lastTap.i === i && now - dragState.lastTap.t < 350) {
    dragState.lastTap = { i: -1, t: 0 };
    resetNodePos(i);
    return;
  }
  dragState.lastTap = { i, t: now };
  const p = bp.lastLayout?.pos[i];
  if (!p) return;
  dragState.nodeDrag = { i, start: svgPoint(ev), origin: { x: p.x, y: p.y }, moved: false };
}

function startLinkDrag(ev: PointerEvent, i: number) {
  if (isOnnx() || ev.button !== 0) return;
  ev.preventDefault();
  ev.stopPropagation();
  hideTip();
  const pt = svgPoint(ev);
  bp.linkDrag = { from: i, x: pt.x, y: pt.y };
  redraw();
}

function onWindowMove(ev: PointerEvent) {
  if (bp.linkDrag) {
    const pt = svgPoint(ev);
    bp.linkDrag.x = pt.x;
    bp.linkDrag.y = pt.y;
    redraw();
    return;
  }
  if (dragState.pan) {
    bp.view.x = dragState.pan.vx + (ev.clientX - dragState.pan.x);
    bp.view.y = dragState.pan.vy + (ev.clientY - dragState.pan.y);
    redraw();
    return;
  }
  const nd = dragState.nodeDrag;
  if (!nd) return;
  const pt = svgPoint(ev);
  const dx = pt.x - nd.start.x;
  const dy = pt.y - nd.start.y;
  if (!nd.moved && Math.hypot(dx, dy) < 3) return;
  if (!nd.moved) {
    nd.moved = true;
    pushGuard();
    canvasRef.value?.classList.add("dragging");
  }
  bp.nodes[nd.i].pos = { x: Math.round(nd.origin.x + dx), y: Math.round(nd.origin.y + dy) };
  redraw();
}

function pushGuard() {
  // snapshot for undo before first move of a drag
  push();
}

function onWindowUp(ev: PointerEvent) {
  if (bp.linkDrag) {
    const hit = document.elementFromPoint(ev.clientX, ev.clientY);
    const targetEl = hit && (hit as Element).closest ? (hit as Element).closest("[data-node]") : null;
    const target = targetEl ? Number((targetEl as HTMLElement).dataset.node) : -1;
    const from = bp.linkDrag.from;
    bp.linkDrag = null;
    if (target >= 0) connectLayers(from, target);
    redraw();
    return;
  }
  if (dragState.nodeDrag?.moved) {
    setStatus(`已移动节点 #${dragState.nodeDrag.i}（双击复位）`);
    dragState.lastTap = { i: -1, t: 0 };
  }
  dragState.pan = null;
  dragState.nodeDrag = null;
  canvasRef.value?.classList.remove("dragging");
}

function onCanvasClick(ev: MouseEvent) {
  if (ev.target === svgRef.value) select(-1);
}

// ---- view controls ----
function fit(overview: boolean) {
  const p = drawToMeasure();
  const W = scale.W;
  const w = Math.max(...p.map((q) => q.x)) + W + 80;
  const h = Math.max(...p.map((q) => q.y + (q.h || scale.H))) + 40;
  const r = svgRef.value!.getBoundingClientRect();
  const rw = r.width || 900;
  const rh = r.height || 640;
  const k = Math.min(1.15, Math.min((rw - 20) / w, (rh - 20) / h));
  bp.view.k = overview ? Math.max(0.12, k) : Math.max(isOnnx() ? 0.65 : bp.detailOn ? 0.3 : 0.8, k);
  bp.view.x = 12;
  bp.view.y = 12;
  redraw();
}

function drawToMeasure(): any[] {
  // draw() runs layout and returns via bp.lastLayout
  redraw();
  return bp.lastLayout.pos;
}

function zoomBy(factor: number) {
  bp.view.k = Math.min(2.2, Math.max(0.18, bp.view.k * factor));
  redraw();
}

function redraw() {
  if (viewRef.value) draw(viewRef.value);
}

watch(
  () => [
    bp.nodes,
    version.value,
    sel.value,
    bp.detailOn,
    act.value,
    ncVal.value,
    stale.value,
    bp.hist.length,
    Object.keys(bp.expansions).length,
  ],
  () => redraw(),
  { deep: false },
);

// ---- toolbar actions ----
function onDetailChange(ev: Event) {
  const on = (ev.target as HTMLInputElement).checked;
  applyScale(on);
  try {
    localStorage.setItem("bp.detail", on ? "1" : "0");
  } catch {
    /* ignore */
  }
  bp.expansions = {};
  redraw();
  fit(true);
}

function onActChange() {
  invalidate();
}

function onNcChange(ev: Event) {
  const v = parseInt((ev.target as HTMLInputElement).value, 10);
  if (!Number.isFinite(v) || v < 1) {
    (ev.target as HTMLInputElement).value = ncVal.value == null ? "" : String(ncVal.value);
    setStatus("nc 必须是 >=1 的整数", true);
    return;
  }
  ncVal.value = v;
  ncTouched.value = true;
  bump();
  setStatus("nc=" + v + "，正在重算…");
  invalidate();
}

function onImgszChange(ev: Event) {
  let v = parseInt((ev.target as HTMLInputElement).value, 10);
  if (!Number.isFinite(v)) return;
  v = Math.min(2048, Math.max(32, Math.round(v / 32) * 32));
  (ev.target as HTMLInputElement).value = String(v);
  imgsz.value = v;
  invalidate();
  setStatus("imgsz=" + v + "，正在重算…");
}

function applyInspector() {
  applyFields(form.value);
}

const fromAbsHint = computed(() => absFrom(form.value.from, sel.value));

const consumerList = computed(() => {
  void version.value;
  if (sel.value < 0) return [];
  return edges().filter((e) => e[0] === sel.value).map((e) => e[1]);
});

const expandRows = computed(() => {
  void version.value;
  const ex = sel.value >= 0 ? bp.expansions[sel.value] : null;
  return ex?.rows || [];
});

// ---- save-as prompt ----
async function doSaveAs() {
  const name = prompt("另存为（相对仓库根目录或绝对路径，.yaml）", editedPath());
  if (!name || !name.trim()) return;
  await saveAs(name.trim());
}

// ---- lifecycle ----
function onKeyDown(ev: KeyboardEvent) {
  if (isOnnx()) return;
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") {
    ev.preventDefault();
    ev.shiftKey ? redo() : undo();
  }
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") {
    ev.preventDefault();
    downloadYAML();
  }
  if (ev.key === "Escape") hideMenu();
}

function onDocPointerDown(ev: PointerEvent) {
  if (menu.value) {
    const el = document.getElementById("bp-ctxmenu");
    if (!el || !el.contains(ev.target as Node)) hideMenu();
  }
}

function onWinBlur() {
  hideMenu();
}

function onWinResize() {
  hideMenu();
}

setHandlers({
  select,
  openNodeMenu,
  openDetectMenu,
  startNodeDrag,
  startLinkDrag,
  resetNodePos,
  showTip,
  hideTip,
});

function loadData(data: BPData) {
  bp.data = data;
  bp.nodes = data.nodes.map((n) => ({ ...n, from: n.from.slice(), args: n.args.slice(), origin: n.i }));
  bp.original = data.nodes.map((n) => ({ ...n, from: n.from.slice(), args: n.args.slice() }));
  bp.linkDrag = null;
  bp.hist = [];
  bp.future = [];
  bp.expansions = {};
  bp.view = { x: 24, y: 24, k: 1 };
  sel.value = -1;
  stale.value = false;
  ncVal.value = data.meta.nc == null ? null : Number(data.meta.nc);
  ncTouched.value = false;
  imgsz.value = Number(data.meta.imgsz) || 640;
  act.value = data.meta.activation || "nn.SiLU()";
  try {
    applyScale(localStorage.getItem("bp.detail") === "1");
  } catch {
    applyScale(false);
  }
  bump();
  nextTick(() => {
    redraw();
    fit(false);
  });
}

watch(
  () => props.data,
  (d) => {
    if (d) loadData(d);
  },
  { immediate: true },
);

onMounted(() => {
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("pointermove", onWindowMove);
  window.addEventListener("pointerup", onWindowUp);
  window.addEventListener("blur", onWinBlur);
  window.addEventListener("resize", onWinResize);
  document.addEventListener("pointerdown", onDocPointerDown, true);
});

onBeforeUnmount(() => {
  window.removeEventListener("keydown", onKeyDown);
  window.removeEventListener("pointermove", onWindowMove);
  window.removeEventListener("pointerup", onWindowUp);
  window.removeEventListener("blur", onWinBlur);
  window.removeEventListener("resize", onWinResize);
  document.removeEventListener("pointerdown", onDocPointerDown, true);
});

defineExpose({ downloadYAML, copyYAML, toYAML });
</script>

<template>
  <div class="bp-editor">
    <!-- toolbar -->
    <div class="bp-bar">
      <span class="bp-name" :title="srcRel">{{ fname }}</span>
      <span class="bp-chip">{{ chips }}</span>
      <label class="bp-chip" style="display: flex; align-items: center; gap: 5px">
        详情
        <input id="bp-detail" type="checkbox" :checked="bp.detailOn" @change="onDetailChange" />
      </label>
      <template v-if="!isOnnx()">
        <label class="bp-chip" style="display: flex; align-items: center; gap: 5px">
          激活
          <select
            id="bp-act"
            class="bp-select"
            :value="act"
            @change="act = ($event.target as HTMLSelectElement).value; onActChange()"
          >
            <option v-for="a in actOptions" :key="a" :value="a">{{ a }}</option>
          </select>
        </label>
        <label class="bp-chip" style="display: flex; align-items: center; gap: 5px">
          nc
          <input
            id="bp-nc"
            class="bp-num"
            type="number"
            min="1"
            max="10000"
            step="1"
            :value="ncVal ?? ''"
            @change="onNcChange"
          />
        </label>
        <label class="bp-chip" style="display: flex; align-items: center; gap: 5px">
          imgsz
          <input
            id="bp-imgsz"
            class="bp-num"
            type="number"
            min="32"
            max="2048"
            step="32"
            :value="imgsz"
            @change="onImgszChange"
          />
        </label>
      </template>
      <span v-if="busy" class="bp-chip">重算中…</span>
      <span class="bp-spacer"></span>
      <button v-if="!isOnnx()" class="bp-btn" :disabled="!bp.hist.length" title="Ctrl+Z" @click="undo()">撤销</button>
      <button v-if="!isOnnx()" class="bp-btn" @click="resetAll()">还原</button>
      <button v-if="!isOnnx()" class="bp-btn" @click="openAdd(sel >= 0 ? sel : bp.nodes.length - 1, sel >= 0 && sel < bp.nodes.length - 1 ? 'after' : 'before_head')">添加模块</button>
      <button class="bp-btn" @click="copyYAML()">复制 YAML</button>
      <button v-if="!isOnnx()" class="bp-btn" @click="saveDefault()">保存</button>
      <button v-if="!isOnnx()" class="bp-btn" @click="doSaveAs()">另存为</button>
      <button class="bp-btn bp-primary" @click="downloadYAML()">导出 YAML</button>
      <span class="bp-spacer"></span>
      <button class="bp-btn" @click="fit(true)">适应窗口</button>
      <button class="bp-btn" @click="zoomBy(1.2)">＋</button>
      <button class="bp-btn" @click="zoomBy(1 / 1.2)">－</button>
    </div>

    <!-- canvas + inspector -->
    <div class="bp-main">
      <div ref="canvasRef" class="bp-canvas" @contextmenu="onCanvasContext">
        <svg
          ref="svgRef"
          class="bp-svg"
          @wheel.prevent="onWheel"
          @pointerdown="onPointerDown"
          @click="onCanvasClick"
        >
          <defs>
            <marker id="bp-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 0 L 10 5 L 0 10 z" style="fill: var(--bp-bd)"></path>
            </marker>
          </defs>
          <g ref="viewRef"></g>
        </svg>
        <div ref="tipRef" class="bp-tip" style="display: none"></div>
        <div class="bp-hint">
          滚轮缩放 · 拖动空白平移 · 拖拽节点移动（双击复位） · 右键节点/空白弹出菜单 · 悬停节点看详情 · 点击节点编辑
        </div>
      </div>

      <div class="bp-side">
        <!-- empty -->
        <div v-if="sel < 0" class="bp-empty">点击左侧节点</div>

        <!-- onnx inspector -->
        <template v-else-if="isOnnx() && selectedNode">
          <h4 class="bp-insp-title">#{{ sel }} · {{ selectedNode.module }}</h4>
          <div class="bp-kv"><span>算子数</span><b>{{ selectedNode.op_count || 0 }}</b></div>
          <div class="bp-kv">
            <span>输入形状</span>
            <b>{{ (selectedNode.inputs || []).map((s: any) => fmtShapeHWC(s) || fmtShape(s)).filter(Boolean).join("<br>") || "—" }}</b>
          </div>
          <div class="bp-kv"><span>输出形状</span><b>{{ fmtShapeHWC(selectedNode.shape) || fmtShape(selectedNode.shape) }}</b></div>
          <div class="bp-kv"><span>参数量</span><b>{{ selectedNode.params == null ? "—" : selectedNode.params.toLocaleString() }}</b></div>
          <div class="bp-kv"><span>from</span><b>{{ selectedNode.from.length ? selectedNode.from.join(", ") : "—" }}</b></div>
          <div class="bp-hint-text">ONNX 只读视图：按 /model.N 作用域聚合，形状来自 ONNX 形状推断（动态维显示 ?）。</div>
          <div class="bp-tree">
            <div v-for="(o, k) in (selectedNode.ops || []).slice(0, 60)" :key="k" class="bp-tnode">
              <span>{{ o.type }}</span>
              <i>{{ (o.params || 0).toLocaleString() }} · {{ o.shape ? fmtShape(o.shape) : "—" }}</i>
            </div>
          </div>
          <div v-if="(selectedNode.ops || []).length > 60" class="bp-hint-text">
            … 其余 {{ selectedNode.ops!.length - 60 }} 个算子未列出
          </div>
        </template>

        <!-- yaml inspector -->
        <template v-else-if="selectedNode">
          <h4 class="bp-insp-title">#{{ sel }} · {{ selectedNode.type || selectedNode.module }}</h4>
          <div class="bp-kv">
            <span>输入形状</span>
            <b>{{ stale ? "需重新解析" : (selectedNode.inputs || []).map((s: any) => fmtShapeHWC(s) || fmtShape(s)).filter(Boolean).join(", ") || "—" }}</b>
          </div>
          <div class="bp-kv">
            <span>输出形状</span>
            <b>{{ stale ? "需重新解析" : fmtShapeHWC(selectedNode.shape) || fmtShape(selectedNode.shape) }}</b>
          </div>
          <div class="bp-kv"><span>参数量</span><b>{{ selectedNode.params == null ? "—" : selectedNode.params.toLocaleString() }}</b></div>
          <div class="bp-kv"><span>阶段</span><b>{{ stageOf(selectedNode) || "—" }}</b></div>
          <div class="bp-kv"><span>所属段</span><b>{{ selectedNode.section }}</b></div>
          <div class="bp-kv"><span>被引用</span><b>{{ consumerList.length ? consumerList.join(", ") : "—" }}</b></div>

          <div class="bp-row">
            <label>from（输入层，逗号分隔；负数=相对）</label>
            <input v-model="form.from" class="bp-input" />
            <div class="bp-hint-text">绝对层号：{{ fromAbsHint }}</div>
          </div>
          <div class="bp-row">
            <label>输入来源（点击 × 移除）</label>
            <div class="bp-fchips">
              <span v-for="chip in fromChips" :key="chip.k" class="bp-fchip">
                {{ chip.abs === -1 ? "img" : "#" + chip.abs }}
                <button type="button" @click="removeFrom(chip.k)">×</button>
              </span>
            </div>
            <div class="bp-two">
              <select v-model.number="fromPick" class="bp-input">
                <option v-for="k in fromCandidates" :key="k" :value="k">{{ k === -1 ? "img（-1）" : "#" + k }}</option>
              </select>
              <button class="bp-btn" type="button" @click="addFrom">连接</button>
            </div>
            <div class="bp-btnrow">
              <button class="bp-btn" type="button" @click="setFromPrev">上一层</button>
              <button class="bp-btn" type="button" @click="setFromImage">图像</button>
            </div>
          </div>
          <div class="bp-two">
            <div class="bp-row"><label>repeat</label><input v-model.number="form.rep" class="bp-input" type="number" min="1" /></div>
            <div class="bp-row">
              <label>module</label>
              <input v-model="form.mod" class="bp-input" list="bp-mods" />
              <datalist id="bp-mods">
                <option v-for="m in bp.data?.modules || []" :key="m" :value="m"></option>
              </datalist>
            </div>
          </div>
          <div class="bp-row">
            <label>args（逗号分隔）</label>
            <input v-model="form.args" class="bp-input" />
          </div>
          <div class="bp-row"><label>行尾注释</label><input v-model="form.cmt" class="bp-input" /></div>

          <div v-if="isLast && selectedNode" class="bp-headbox">
            <h5>输出头</h5>
            <div class="bp-row">
              <label>类型</label>
              <select class="bp-input" :value="headType" @change="onHeadTypeChange">
                <option v-for="t in HEAD_TYPES" :key="t" :value="t">{{ t }}</option>
                <option value="custom">custom</option>
              </select>
            </div>
            <div class="bp-row">
              <label>添加检测尺度</label>
              <div class="bp-two">
                <select id="bp-head-pick" v-model.number="headPick" class="bp-input">
                  <option v-for="k in fromCandidates" :key="k" :value="k">{{ k === -1 ? "img" : "#" + k }}</option>
                </select>
                <button class="bp-btn" type="button" @click="addDetectScale">添加</button>
              </div>
            </div>
            <div class="bp-hint-text">自定义头：直接修改下方 module/args；已有尺度可在输入来源里删除。</div>
            <div class="bp-btnrow">
              <button class="bp-btn" type="button" @click="removeWholeHead">删除整个输出头</button>
            </div>
          </div>

          <div v-if="isLast && selectedNode && !isHeadModule(selectedNode.module)" class="bp-btnrow">
            <button class="bp-btn" type="button" @click="appendOutputHead('Detect')">追加 Detect 输出头</button>
            <button class="bp-btn" type="button" @click="openAdd(sel, 'end', 'head', 'Detect')">自定义输出头…</button>
          </div>

          <div class="bp-row" v-if="online()">
            <label>内部结构</label>
            <button class="bp-btn" @click="toggleExpand(sel)">{{ showExpandTree && bp.expansions[sel] ? "收起" : "展开" }}</button>
            <div v-if="bp.expansions[sel]" class="bp-tree">
              <div v-for="(r, k) in expandRows" :key="k" class="bp-tnode" :style="{ paddingLeft: r.depth * 9 + 'px' }">
                <span>{{ r.act ? r.type + " · " + r.act : r.type }}</span>
                <i>{{ r.params.toLocaleString() }} · {{ r.shape ? fmtShape(r.shape) : "—" }}</i>
              </div>
            </div>
          </div>

          <div class="bp-btnrow">
            <button class="bp-btn bp-primary" @click="applyInspector">应用</button>
            <button class="bp-btn" @click="openAdd(sel, 'after')">插入模块…</button>
            <button class="bp-btn" :disabled="sel === bp.nodes.length - 1" @click="removeNode(sel)">删除</button>
            <button class="bp-btn" @click="revertNode(sel)">本层还原</button>
          </div>
        </template>
      </div>
    </div>

    <!-- status bar -->
    <div class="bp-foot">
      <span :class="{ 'bp-err': statusErr }">{{ statusMsg }}</span>
      <span class="bp-spacer"></span>
      <span :class="{ 'bp-warn': dirty > 0 }">
        {{ isOnnx() ? "ONNX 只读" : dirty ? `已修改 ${dirty} 层` : "未修改" }}
      </span>
    </div>

    <!-- context menu -->
    <div v-if="menu" id="bp-ctxmenu" class="bp-ctxmenu" :style="{ left: menu.x + 'px', top: menu.y + 'px' }">
      <div class="bp-ctx-title">{{ menu.title }}</div>
      <button
        v-for="item in menu.items"
        :key="item.label"
        type="button"
        class="bp-ctx-item"
        :disabled="item.disabled"
        @click="item.run(); hideMenu()"
      >
        {{ item.label }}
      </button>
    </div>

    <div v-if="showAdd" class="bp-modal" @pointerdown.self="showAdd = false">
      <div class="bp-modal-card">
        <h3>插入模块</h3>
        <div class="bp-row">
          <label>模块</label>
          <input v-model="addForm.module" class="bp-input" list="bp-mods-all" @change="onAddModuleChange" />
          <datalist id="bp-mods-all">
            <option v-for="m in bp.data?.modules || []" :key="m" :value="m"></option>
          </datalist>
        </div>
        <div class="bp-two">
          <div class="bp-row">
            <label>位置</label>
            <select v-model="addForm.position" class="bp-input" @change="updateAddDefaults">
              <option value="after">选中层之后</option>
              <option value="before_head">输出头之前</option>
              <option value="end_backbone">Backbone 末尾</option>
              <option value="end">追加到末尾</option>
            </select>
          </div>
          <div class="bp-row">
            <label>所属段</label>
            <select v-model="addForm.section" class="bp-input" @change="updateAddDefaults">
              <option value="backbone">backbone</option>
              <option value="head">head</option>
            </select>
          </div>
        </div>
        <div class="bp-two">
          <div class="bp-row">
            <label>repeat</label>
            <input v-model.number="addForm.repeat" class="bp-input" type="number" min="1" step="1" />
          </div>
          <div class="bp-row">
            <label>输入来源（逗号分隔，-1=图像）</label>
            <input v-model="addForm.from" class="bp-input" />
          </div>
        </div>
        <div class="bp-row">
          <label>args（逗号分隔）</label>
          <input v-model="addForm.args" class="bp-input" />
        </div>
        <div class="bp-hint-text">{{ addHint }}</div>
        <div class="bp-btnrow">
          <button class="bp-btn bp-primary" type="button" @click="submitAdd">插入</button>
          <button class="bp-btn" type="button" @click="showAdd = false">取消</button>
        </div>
      </div>
    </div>
  </div>
</template>
