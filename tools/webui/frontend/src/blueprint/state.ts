/** Shared blueprint editor state (port of static/js/core.js globals + editor helpers). */
import { reactive, ref } from "vue";

export interface BPNode {
  i: number;
  section: string;
  from: number[];
  repeat: number;
  module: string;
  args: any[];
  comment: string;
  lead?: string[];
  type?: string | null;
  inputs?: any[];
  shape?: number[] | null;
  params?: number | null;
  pos?: { x: number; y: number };
  origin?: number | null;
  // onnx extras
  op_kind?: string;
  summary?: string;
  ops?: { type: string; name: string; shape?: number[] | null; params: number }[];
  op_count?: number;
}

export interface BPData {
  kind?: string;
  online?: boolean;
  source: { path?: string; name: string; rel?: string; sha256?: string };
  meta: { nc: number | null; activation: string; imgsz: number; ch?: number; scales?: any };
  header?: string;
  section_lead?: Record<string, string[]>;
  trailer?: string;
  nodes: BPNode[];
  modules: string[];
  params_total: number;
  activation_counts?: Record<string, number>;
  graph_meta?: any;
}

export const SCALES = {
  simple: { w: 154, h: 40, gap: 256, vgap: 88 },
  detail: { w: 480, h: 96, gap: 560, vgap: 132 },
};

/** Plain (non-reactive) scale vars mutated by applyScale — read by layout/draw. */
export const scale = { W: SCALES.simple.w, H: SCALES.simple.h, GAP: SCALES.simple.gap, VGAP: SCALES.simple.vgap };
export const ARCH_TOP = 72;
export const EXP_CAP = 18;
export const ACTS = ["nn.SiLU()", "nn.ReLU()", "nn.LeakyReLU(0.1)", "nn.GELU()", "nn.Mish()", "nn.Hardswish()", "nn.ReLU6()"];
export const HEAD_TYPES = ["Detect", "Segment", "Pose", "OBB", "Classify"];
export const HEAD_ARGS: Record<string, any[]> = {
  Detect: ["nc"],
  Segment: ["nc"],
  Pose: ["nc"],
  OBB: ["nc"],
  Classify: ["nc"],
};
export const MOD_DEFAULTS: Record<string, any[]> = {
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
  Detect: ["nc"],
  Segment: ["nc"],
  Pose: ["nc"],
  OBB: ["nc"],
  Classify: ["nc"],
};

export function isHeadModule(name: string): boolean {
  return HEAD_TYPES.includes(name);
}

export function headDefaultArgs(name: string): any[] {
  return (HEAD_ARGS[name] || ["nc"]).slice();
}

export const PALETTE: [string, string][] = [
  ["ConvTranspose", "#38bdf8"], ["DWConv", "#38bdf8"], ["Conv", "#38bdf8"],
  ["C3k2", "#f59e0b"], ["C2PSA", "#60a5fa"], ["C2f", "#f59e0b"], ["C3", "#f59e0b"], ["C2", "#f59e0b"], ["Bottleneck", "#f59e0b"],
  ["SPPF", "#60a5fa"], ["SPP", "#60a5fa"], ["Attention", "#60a5fa"],
  ["Concat", "#facc15"], ["Upsample", "#4ade80"], ["Resize", "#4ade80"],
  ["Detect", "#eab308"], ["Segment", "#eab308"], ["Pose", "#eab308"], ["OBB", "#eab308"], ["Classify", "#eab308"],
  ["MaxPool", "#38bdf8"], ["Sigmoid", "#a78bfa"], ["Softmax", "#a78bfa"], ["MatMul", "#f472b6"],
  ["Add", "#94a3b8"], ["Mul", "#94a3b8"], ["Split", "#94a3b8"], ["Slice", "#94a3b8"], ["Transpose", "#94a3b8"],
];

// ---- plain engine state (mutations trigger draw() imperatively) ----
export const bp = {
  data: null as BPData | null,
  nodes: [] as BPNode[],
  original: [] as BPNode[],
  view: { x: 24, y: 24, k: 1 },
  hist: [] as string[],
  future: [] as string[],
  expansions: {} as Record<number, any>,
  lastLayout: null as any,
  detailOn: false,
  linkDrag: null as { from: number; x: number; y: number } | null,
};

// ---- reactive refs consumed by the Vue toolbar/inspector/status ----
export const sel = ref(-1);
export const version = ref(0); // bump after any mutation so computeds refresh
export const statusMsg = ref("就绪");
export const statusErr = ref(false);
export const stale = ref(false);
export const busy = ref(false);
export const ncVal = ref<number | null>(null);
export const ncTouched = ref(false);
export const imgsz = ref(640);
export const act = ref("nn.SiLU()");

export const isOnnx = () => bp.data?.kind === "onnx";
export const online = () => bp.data?.online !== false;

export function bump() {
  version.value++;
}

export function applyScale(on: boolean) {
  const s = on ? SCALES.detail : SCALES.simple;
  bp.detailOn = !!on;
  scale.W = s.w;
  scale.H = s.h;
  scale.GAP = s.gap;
  scale.VGAP = s.vgap;
}

export function colorOf(mod: string): string {
  for (const [k, c] of PALETTE) if (mod === k || mod.includes(k)) return c;
  return "#64748b";
}

export function inputs(n: BPNode, i: number): number[] {
  return n.from.map((f) => (f < 0 ? i + f : f));
}

export function fmtShape(s?: number[] | null): string {
  return s ? s.slice(1).join("×") : "—";
}

export function fmtShapeHWC(s?: number[] | null): string {
  return s && s.length >= 4 ? `${s[2]}×${s[3]}×${s[1]}` : "";
}

export function fmtActs(c?: Record<string, number> | null): string {
  return Object.entries(c || {}).map(([k, v]) => `${k}:${v}`).join("/");
}

export function shortErr(s: unknown): string {
  return String(s).split("\n").filter(Boolean).slice(-2).join(" ").slice(0, 280);
}

export function trunc(s: unknown, n: number): string {
  const str = String(s);
  return str.length > n ? str.slice(0, n - 1) + "…" : str;
}

export function stageOf(n: BPNode): string {
  const m = (n.comment || "").match(/(P\d)\/(\d+)/i);
  if (m) return `${m[1]}/${m[2]}`;
  const s = n.shape;
  if (!s || s.length < 4 || !imgsz.value) return "";
  const stride = imgsz.value / s[2];
  const level = Math.log2(stride);
  if (stride < 2 || Math.abs(level - Math.round(level)) > 0.02) return "";
  return `P${Math.round(level)}/${Math.round(stride)}`;
}

export function argsBrief(n: BPNode): string {
  const a = n.args || [];
  const m = n.module;
  if (m.includes("Conv")) return `k=${a[1] == null ? 3 : a[1]}, s=${a[2] == null ? 1 : a[2]}`;
  if (m === "Concat") return `dim=${a[0] == null ? 1 : a[0]}`;
  if (m.includes("Upsample") || m.includes("Resize")) return `×${a[1] == null ? 2 : a[1]}`;
  if (m === "SPPF" || m === "SPP") return `k=${a[1] == null ? 5 : a[1]}`;
  if (m === "C2f" || m === "C3" || m === "C3k2" || m === "C2" || m === "Bottleneck") {
    return `n=${n.repeat}, shortcut=${a[1] === false ? "False" : "True"}`;
  }
  if (m === "Detect" || m === "Segment" || m === "Pose" || m === "OBB") {
    const v = ncVal.value == null ? a[0] : ncVal.value;
    return `nc=${v == null ? "?" : v}`;
  }
  return a.map(String).join(",");
}

export function fmtParams(v?: number | null): string {
  if (v == null) return "—";
  if (v >= 1e6) return (v / 1e6).toFixed(2).replace(/\.?0+$/, "") + "M";
  if (v >= 1e3) return (v / 1e3).toFixed(1).replace(/\.?0+$/, "") + "k";
  return String(v);
}

export function expRows(i: number): any[] {
  const ex = bp.expansions[i];
  return ex && ex.graph ? ex.graph.nodes.slice(0, EXP_CAP) : [];
}

export function expTrunc(i: number): boolean {
  const ex = bp.expansions[i];
  if (!ex || !ex.graph) return false;
  return ex.graph.truncated || ex.graph.nodes.length > EXP_CAP;
}

export function expHeight(i: number): number {
  if (i === bp.nodes.length - 1 || !bp.expansions[i]) return 0;
  return 44 + expRows(i).length * 30 + (expTrunc(i) ? 14 : 0) + 32;
}

export function nodeH(i: number): number {
  return Math.max(scale.H, expHeight(i));
}

export function setStatus(msg: string, isErr = false) {
  statusMsg.value = msg;
  statusErr.value = isErr;
}
