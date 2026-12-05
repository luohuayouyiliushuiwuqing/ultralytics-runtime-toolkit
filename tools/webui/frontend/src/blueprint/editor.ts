/** Editor operations (port of static/js/editor.js): mutations, undo, YAML, API calls. */
import { getJSON } from "../api";
import {
  act,
  bp,
  bump,
  busy,
  headDefaultArgs,
  imgsz,
  inputs,
  isHeadModule,
  isOnnx,
  ncTouched,
  ncVal,
  sel,
  setStatus,
  stale,
  type BPNode,
} from "./state";

export function select(i: number) {
  sel.value = i;
}

export function absFrom(text: string, i: number): string {
  const raw = String(text || "").match(/-?\d+/g);
  if (!raw) return "—";
  return raw
    .map((s) => {
      const f = parseInt(s, 10);
      const a = f < 0 ? i + f : f;
      return a >= 0 && a < bp.nodes.length ? a : a === -1 ? "img" : "?";
    })
    .join(", ");
}

export function parseArgs(text: string): any[] {
  if (!text.trim()) return [];
  return text.split(",").map((s) => {
    s = s.trim();
    if (s === "true" || s === "True") return true;
    if (s === "false" || s === "False") return false;
    if (s === "null" || s === "None") return null;
    if (/^-?\d+$/.test(s)) return parseInt(s, 10);
    if (/^-?\d*\.\d+$/.test(s)) return parseFloat(s);
    return s.replace(/^["']|["']$/g, "");
  });
}

function snapshot(): string {
  return JSON.stringify({ nodes: bp.nodes, sel: sel.value });
}

export function push() {
  bp.hist.push(snapshot());
  bp.future = [];
  if (bp.hist.length > 60) bp.hist.shift();
}

function restore(s: string) {
  const o = JSON.parse(s);
  bp.nodes = o.nodes;
  sel.value = o.sel;
  invalidate();
  bump();
}

export function undo() {
  if (!bp.hist.length) return;
  bp.future.push(snapshot());
  restore(bp.hist.pop()!);
}

export function redo() {
  if (!bp.future.length) return;
  bp.hist.push(snapshot());
  restore(bp.future.pop()!);
}

export function renumber() {
  bp.nodes.forEach((n, k) => {
    n.i = k;
  });
}

export function online(): boolean {
  return bp.data?.online !== false;
}

export function applyFields(form: { from: string; rep: number; mod: string; args: string; cmt: string }) {
  const from = form.from.match(/-?\d+/g);
  const rep = parseInt(String(form.rep), 10);
  const mod = form.mod.trim();
  if (!from || !from.length) return setStatus("from 至少一个整数", true);
  if (!rep || rep < 1) return setStatus("repeat 必须是 >=1 的整数", true);
  if (!mod) return setStatus("module 不能为空", true);
  push();
  let nextFrom = from.map(Number);
  if (sel.value === bp.nodes.length - 1 && isHeadModule(mod) && nextFrom.length === 1) {
    const abs = nextFrom[0] < 0 ? sel.value + nextFrom[0] : nextFrom[0];
    if (abs === -1 && sel.value > 0) nextFrom = [sel.value - 1];
  }
  const nextSection =
    sel.value === bp.nodes.length - 1 && isHeadModule(mod) ? "head" : bp.nodes[sel.value].section;
  bp.nodes[sel.value] = {
    ...bp.nodes[sel.value],
    section: nextSection,
    from: nextFrom,
    repeat: rep,
    module: mod,
    args: parseArgs(form.args),
    comment: form.cmt.trim(),
  };
  invalidate();
  setStatus(online() ? "已应用，正在重算形状…" : "已应用（结构需导出后用 check 重新解析形状）");
  bump();
}

export function insertAfter(i: number) {
  if (i === bp.nodes.length - 1) return setStatus("最后一层是输出头（Detect），不能在其后插入", true);
  push();
  const pos = i + 1;
  bp.nodes.forEach((n) => {
    n.from = n.from.map((f) => (f >= pos ? f + 1 : f));
  });
  bp.nodes.splice(pos, 0, {
    i: pos,
    section: bp.nodes[i].section,
    from: [-1],
    repeat: 1,
    module: "Conv",
    args: [64, 3, 1],
    comment: "",
    lead: [],
    type: "Conv",
    shape: null,
    params: null,
    origin: null,
  });
  renumber();
  invalidate();
  sel.value = pos;
  setStatus("已插入新层，请填写 module/args");
  bump();
}

export function removeNode(i: number) {
  if (i === bp.nodes.length - 1) return setStatus("不能删除输出头（Detect）；如要改头请直接编辑其 args", true);
  push();
  bp.nodes.splice(i, 1);
  bp.nodes.forEach((n) => {
    n.from = n.from
      .filter((f) => (f < 0 ? true : f !== i))
      .map((f) => (f > i ? f - 1 : f));
    if (!n.from.length) n.from = [-1];
  });
  renumber();
  invalidate();
  sel.value = -1;
  setStatus(`已删除节点 #${i}`);
  bump();
}

export function revertNode(i: number) {
  const node = bp.nodes[i];
  const source = node?.origin == null ? null : bp.original[node.origin];
  if (!source) return setStatus("这是新插入的层，无法还原到原模型", true);
  push();
  bp.nodes[i] = { ...source, from: source.from.slice(), args: source.args.slice(), origin: node.origin };
  invalidate();
  bump();
}

export function resetNodePos(i: number) {
  if (!bp.nodes[i] || !bp.nodes[i].pos) return;
  push();
  delete bp.nodes[i].pos;
  bump();
  setStatus("已复位节点 #" + i);
}

export function removeHeadScale(anchor: number, label: string) {
  const last = bp.nodes.length - 1;
  const head = bp.nodes[last];
  if (inputs(head, last).length <= 1) return setStatus("至少保留一个检测尺度", true);
  push();
  head.from = head.from.filter((f) => (f < 0 ? last + f : f) !== anchor);
  invalidate();
  sel.value = last;
  setStatus(`已删除 ${label} 头（输入节点 #${anchor}）`);
  bump();
}

export function addHeadScale(i: number, anchor: number) {
  const head = bp.nodes[i];
  if (!head || !Number.isFinite(anchor)) return;
  const abs = head.from.map((f) => (f < 0 ? i + f : f));
  if (abs.includes(anchor)) return setStatus("这个尺度已经存在", true);
  push();
  head.from.push(anchor);
  invalidate();
  sel.value = i;
  bump();
  setStatus("已添加检测尺度 #" + anchor);
}

export function setHeadType(i: number, module: string) {
  const head = bp.nodes[i];
  if (!head) return;
  push();
  head.module = module;
  head.args = headDefaultArgs(module);
  head.section = "head";
  if (i > 0 && head.from.length === 1) {
    const abs = head.from[0] < 0 ? i + head.from[0] : head.from[0];
    if (abs === -1) head.from = [i - 1];
  }
  invalidate();
  bump();
  setStatus("输出头已切换为 " + module);
}

export function appendOutputHead(module = "Detect") {
  const idx = bp.nodes.length;
  if (idx && isHeadModule(bp.nodes[idx - 1].module)) {
    return setStatus("已有输出头：请编辑现有头或先删除", true);
  }
  push();
  bp.nodes.push({
    i: idx,
    section: "head",
    from: idx ? [idx - 1] : [-1],
    repeat: 1,
    module,
    args: headDefaultArgs(module),
    comment: "",
    lead: [],
    type: module,
    shape: null,
    params: null,
    origin: null,
  });
  renumber();
  invalidate();
  sel.value = idx;
  bump();
  setStatus("已追加输出头 " + module);
}

export function removeOutputHead(i: number) {
  if (i !== bp.nodes.length - 1) return;
  if (bp.nodes.length <= 1) return setStatus("至少保留一层", true);
  push();
  bp.nodes.pop();
  renumber();
  invalidate();
  sel.value = -1;
  bump();
  setStatus("已删除输出头，可重新追加");
}

export function insertModule(opts: {
  anchor: number;
  position: string;
  section: string;
  module: string;
  repeat: number;
  fromText: string;
  argsText: string;
}): boolean {
  const module = opts.module.trim();
  if (!module) {
    setStatus("module 不能为空", true);
    return false;
  }
  if (!opts.repeat || opts.repeat < 1) {
    setStatus("repeat 必须是 >=1 的整数", true);
    return false;
  }
  let sec = opts.section;
  if (isHeadModule(module)) sec = "head";
  const boundary = bp.nodes.findIndex((n) => n.section === "head");
  const bound = boundary < 0 ? bp.nodes.length : boundary;
  let idx: number;
  if (opts.position === "after") idx = opts.anchor + 1;
  else if (opts.position === "before_head") idx = bp.nodes.length ? bp.nodes.length - 1 : 0;
  else if (opts.position === "end_backbone") idx = bound;
  else idx = bp.nodes.length;
  idx = sec === "backbone" ? Math.min(idx, bound) : Math.max(idx, bound);
  idx = Math.max(0, Math.min(idx, bp.nodes.length));
  if (idx === bp.nodes.length && bp.nodes.length && isHeadModule(bp.nodes[bp.nodes.length - 1].module)) {
    setStatus("已有输出头：普通层不能插到它后面；请用“输出头之前”，或先删除输出头", true);
    return false;
  }
  if (isHeadModule(module) && idx !== bp.nodes.length) {
    setStatus("Detect/Segment/Pose/OBB/Classify 只能作为最后一层输出头", true);
    return false;
  }
  const raw = (opts.fromText.match(/-?[0-9]+/g) || []).map(Number);
  let from = raw.filter((f) => f === -1 || (f >= 0 && f < idx));
  if (!from.length) from = idx > 0 ? [idx - 1] : [-1];
  push();
  bp.nodes.forEach((n) => {
    n.from = n.from.map((f) => (f >= idx ? f + 1 : f));
  });
  bp.nodes.splice(idx, 0, {
    i: idx,
    section: sec,
    from,
    repeat: opts.repeat,
    module,
    args: parseArgs(opts.argsText),
    comment: "",
    lead: [],
    type: module,
    shape: null,
    params: null,
    origin: null,
  });
  renumber();
  invalidate();
  sel.value = idx;
  bump();
  setStatus("已插入 #" + idx + " " + module);
  return true;
}

export function connectLayers(from: number, target: number) {
  if (from === target) return setStatus("不能连接到自身", true);
  if (from > target) return setStatus("只能连接到后面的层（YAML from 不能引用未来层）", true);
  const node = bp.nodes[target];
  if (!node) return;
  const abs = node.from.map((f) => (f < 0 ? target + f : f));
  if (abs.includes(from)) return setStatus("这两个层已经连接", true);
  push();
  if (node.from.length === 1 && abs[0] === -1 && target > 0) node.from = [];
  node.from.push(from);
  invalidate();
  sel.value = target;
  bump();
  setStatus("已连接 #" + from + " → #" + target);
}

export function resetAll() {
  push();
  bp.nodes = bp.data!.nodes.map((n) => ({ ...n, from: n.from.slice(), args: n.args.slice(), origin: n.i }));
  stale.value = false;
  sel.value = -1;
  setStatus("已还原");
  invalidate();
  bump();
}

// ---- YAML serialization ----

function serVal(v: any): string {
  if (typeof v === "number" || typeof v === "boolean" || v === null) {
    return String(v === true ? "True" : v === false ? "False" : v === null ? "None" : v);
  }
  if (v === "nc") return "nc";
  return '"' + String(v).replace(/"/g, '\\"') + '"';
}

function nodeLine(n: BPNode): string {
  const from = n.from.length === 1 ? String(n.from[0]) : `[${n.from.join(", ")}]`;
  const line = `  - [${from}, ${n.repeat}, ${n.module}, [${n.args.map(serVal).join(", ")}]]`;
  return line + (n.comment ? ` # ${n.comment}` : "");
}

function headerText(): string {
  const data = bp.data!;
  let h = data.header || "";
  const origAct = data.meta.activation || "nn.SiLU()";
  if (act.value !== origAct) {
    const line = (m: string) => {
      const c = m.includes("#") ? " " + m.slice(m.indexOf("#")) : "";
      return "activation: " + act.value + c;
    };
    const re = /^activation:.*$/m;
    h = re.test(h) ? h.replace(re, line) : h.replace(/^(scales:|backbone:)/m, "activation: " + act.value + "\n$1");
  }
  if (ncTouched.value && ncVal.value != null) {
    const line = (m: string) => "nc: " + ncVal.value + (m.includes("#") ? " " + m.slice(m.indexOf("#")) : "");
    const re = /^nc:.*$/m;
    h = re.test(h) ? h.replace(re, line) : h.replace(/^(activation:|scales:|backbone:)/m, "nc: " + ncVal.value + "\n$1");
  }
  return h;
}

export function toYAML(): string {
  const data = bp.data!;
  let out = headerText();
  if (!out.endsWith("\n")) out += "\n";
  for (const sec of ["backbone", "head"]) {
    (data.section_lead?.[sec] || []).forEach((l) => {
      out += l + "\n";
    });
    out += `${sec}:\n`;
    bp.nodes
      .filter((n) => n.section === sec)
      .forEach((n) => {
        (n.lead || []).forEach((l) => {
          out += l + "\n";
        });
        out += nodeLine(n) + "\n";
      });
  }
  return out.replace(/\n+$/, "\n") + (data.trailer || "");
}

export function downloadYAML() {
  const blob = new Blob([toYAML()], { type: "text/yaml" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = bp.data!.source.name.replace(/\.ya?ml$/i, "") + ".edited.yaml";
  a.click();
  URL.revokeObjectURL(a.href);
  setStatus("已导出 " + a.download);
}

export async function copyYAML() {
  const text = toYAML();
  try {
    await navigator.clipboard.writeText(text);
    setStatus("YAML 已复制");
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    setStatus("YAML 已复制");
  }
}

// ---- API: recompute / expand / save ----

let seq = 0;
let timer: ReturnType<typeof setTimeout> | null = null;

function shortErr(s: unknown): string {
  return String(s).split("\n").filter(Boolean).slice(-2).join(" ").slice(0, 280);
}

function fmtActsLocal(c?: Record<string, number> | null): string {
  return Object.entries(c || {}).map(([k, v]) => `${k}:${v}`).join("/");
}

export function invalidate() {
  stale.value = true;
  bp.expansions = {};
  if (!online() || isOnnx()) return;
  if (timer) clearTimeout(timer);
  timer = setTimeout(recompute, 120);
}

export async function recompute() {
  const my = ++seq;
  busy.value = true;
  try {
    const j = await getJSON<any>("/api/model/recompute", {
      method: "POST",
      body: JSON.stringify({ yaml: toYAML(), name: bp.data!.source.name, imgsz: imgsz.value }),
    });
    if (my !== seq) return;
    if (!j.ok) {
      stale.value = true;
      setStatus("重算失败：" + shortErr(j.error), true);
      bump();
      return;
    }
    j.layers.forEach((L: any, i: number) => {
      const n = bp.nodes[i];
      if (!n) return;
      n.shape = L.shape;
      n.params = L.params;
      n.type = L.type;
      n.inputs = L.inputs || [];
    });
    bp.data!.params_total = j.params_total;
    bp.data!.activation_counts = j.activation_counts;
    stale.value = j.layers.length !== bp.nodes.length;
    bump();
    setStatus(`形状已重算 · ${j.params_total.toLocaleString()} params · ${fmtActsLocal(j.activation_counts)}`);
  } catch (err) {
    if (my === seq) {
      stale.value = true;
      setStatus("重算失败：" + shortErr(err), true);
      bump();
    }
  } finally {
    if (my === seq) busy.value = false;
  }
}

export function editedPath(): string {
  const src = bp.data!.source;
  const dir = (src.rel || src.path || src.name).replace(/[^/]+$/, "");
  return dir + src.name.replace(/\.ya?ml$/i, "") + ".edited.yaml";
}

async function postSave(filename: string, overwrite: boolean) {
  return getJSON<any>("/api/model/save", {
    method: "POST",
    body: JSON.stringify({ yaml: toYAML(), filename, overwrite: !!overwrite }),
  });
}

export async function saveDefault() {
  try {
    const j = await postSave(editedPath(), true);
    if (!j.ok) return setStatus("保存失败：" + shortErr(j.error), true);
    setStatus(`已保存 ${j.path}${j.backup ? "（上一版备份为 " + j.backup + "）" : ""}`);
  } catch (err) {
    setStatus("保存失败：" + shortErr(err), true);
  }
}

export async function saveAs(name: string): Promise<boolean> {
  try {
    let j = await postSave(name, false);
    if (j.exists) j = await postSave(name, true);
    if (!j.ok) {
      setStatus(j.exists ? "未覆盖" : "保存失败：" + shortErr(j.error), true);
      return false;
    }
    setStatus(`已保存 ${j.path}${j.backup ? "（备份 " + j.backup + "）" : ""}`);
    return true;
  } catch (err) {
    setStatus("保存失败：" + shortErr(err), true);
    return false;
  }
}

export async function toggleExpand(i: number) {
  if (bp.expansions[i]) {
    delete bp.expansions[i];
    bump();
    return;
  }
  setStatus("正在读取内部结构…");
  try {
    const j = await getJSON<any>("/api/model/expand", {
      method: "POST",
      body: JSON.stringify({ yaml: toYAML(), name: bp.data!.source.name, imgsz: imgsz.value, index: i, depth: 3 }),
    });
    if (!j.ok) return setStatus("展开失败：" + shortErr(j.error), true);
    bp.expansions[i] = j;
    bump();
    setStatus(`#${i} ${j.type} · ${j.rows.length} 个子模块`);
  } catch (err) {
    setStatus("展开失败：" + shortErr(err), true);
  }
}
