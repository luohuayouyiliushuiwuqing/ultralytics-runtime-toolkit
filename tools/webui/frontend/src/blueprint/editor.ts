/** Editor operations (port of static/js/editor.js): mutations, undo, YAML, API calls. */
import { getJSON } from "../api";
import {
  act,
  bp,
  bump,
  busy,
  imgsz,
  inputs,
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
  bp.nodes[sel.value] = {
    ...bp.nodes[sel.value],
    from: from.map(Number),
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
    n.from = n.from.map((f) => (f > i ? f - 1 : f));
  });
  renumber();
  invalidate();
  sel.value = -1;
  setStatus(`已删除节点 #${i}`);
  bump();
}

export function revertNode(i: number) {
  push();
  const o = bp.original[i];
  bp.nodes[i] = { ...o, from: o.from.slice(), args: o.args.slice() };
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

export function resetAll() {
  push();
  bp.nodes = bp.data!.nodes.map((n) => ({ ...n, from: n.from.slice(), args: n.args.slice() }));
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
