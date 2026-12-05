<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from "vue";
import type { EChartsOption } from "echarts";
import { getJSON } from "../api";
import type { RunGroup, RunInfo, ValGroup, ValJob, ValModel, ValPreflight, ValResult } from "../types";
import Chart from "../components/Chart.vue";

// ---- tabs ----
const tab = ref<"runs" | "new" | "results">("runs");

// ---- runs selection ----
const groups = ref<RunGroup[]>([]);
const selected = ref<Set<string>>(new Set());
const search = ref("");
const onlyReady = ref(false);
const runsError = ref("");
const detailRun = ref<RunInfo | null>(null);
const showDetail = ref(false);
const roots = ref<string[]>([]);
const root = ref<string | null>(null);

async function loadConfig() {
  try {
    const cfg = await getJSON<{ roots: string[]; root?: string }>("/api/config");
    roots.value = cfg.roots;
    if (cfg.root && !form.value.out.trim()) {
      const stamp = new Date().toISOString().slice(0, 19).replaceAll(/[-:T]/g, "").slice(0, 14);
      form.value.out = cfg.root + "/val/ui-" + stamp;
    }
  } catch {
    /* config is optional for run listing */
  }
}

async function loadRuns() {
  runsError.value = "";
  try {
    const query = root.value ? `?root=${encodeURIComponent(root.value)}` : "";
    const data = await getJSON<{ runs: RunInfo[]; groups: RunGroup[] }>(`/api/training${query}`);
    groups.value = data.groups;
    const valid = new Set(data.runs.map((run) => run.path));
    selected.value = new Set([...selected.value].filter((path) => valid.has(path)));
  } catch (e) {
    runsError.value = String(e);
  }
}

const visibleGroups = computed(() => {
  const query = search.value.trim().toLowerCase();
  return groups.value
    .map((group) => ({
      ...group,
      runs: group.runs.filter((run) => {
        if (onlyReady.value && !run.has_weights) return false;
        if (!query) return true;
        const haystack = [run.id, run.path, run.dataset_root, run.task]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        return haystack.includes(query);
      }),
    }))
    .filter((group) => group.runs.length);
});

const selectedRuns = computed(() => {
  const paths = selected.value;
  return groups.value.flatMap((group) => group.runs.filter((run) => paths.has(run.path)));
});

function toggleRun(run: RunInfo, checked: boolean) {
  const next = new Set(selected.value);
  if (checked) next.add(run.path);
  else next.delete(run.path);
  selected.value = next;
  if (selectedRuns.value.length && !form.value.out.trim()) form.value.out = defaultOut(selectedRuns.value[0]);
}

function defaultOut(run: RunInfo) {
  const parent = run.path.split("/").slice(0, -1).join("/") || ".";
  const stamp = new Date().toISOString().slice(0, 19).replaceAll(/[-:T]/g, "").slice(0, 14);
  return `${parent}/val-comparisons/ui-${stamp}`;
}

function trainMap(run: RunInfo): number | null {
  const m = run.train_metrics || {};
  const value = m["metrics/mAP50-95(B)"] ?? m["metrics/mAP50-95(M)"] ?? m["metrics/mAP50-95(P)"];
  return value === undefined ? null : value;
}

function fmt(value: number | null, digits = 4): string {
  return value === null || !Number.isFinite(value) ? "-" : value.toFixed(digits);
}

function openDetail(run: RunInfo) {
  detailRun.value = run;
  showDetail.value = true;
}

const detailJson = computed(() =>
  detailRun.value
    ? JSON.stringify(
        {
          path: detailRun.value.path,
          task: detailRun.value.task,
          status: detailRun.value.status,
          times: {
            started_at: detailRun.value.started_at,
            finished_at: detailRun.value.finished_at,
            duration_seconds: detailRun.value.duration_seconds,
          },
          dataset: {
            root: detailRun.value.dataset_root,
            yaml: detailRun.value.dataset_yaml,
            sha256: detailRun.value.dataset_sha,
            split_fingerprint: detailRun.value.split_fingerprint,
          },
          model: {
            params: detailRun.value.params,
            act: detailRun.value.act,
            best_sha256: detailRun.value.best_sha256,
            weights: detailRun.value.weights_path,
          },
          git: detailRun.value.git,
          packages: detailRun.value.packages,
          val_profiles: detailRun.value.val_profiles,
          export_files: detailRun.value.export_files,
          tags: detailRun.value.tags,
        },
        null,
        2,
      )
    : "",
);

// ---- new val form ----
const form = ref({
  mode: "dataset",
  valData: "",
  profile: "",
  out: "",
  split: "val",
  imgsz: "640",
  batch: 16,
  device: "0",
  workers: 8,
  conf: 0.001,
  iou: 0.7,
});

function parseImgsz(value: string): number | number[] {
  const text = value.trim();
  if (!text) return 640;
  if (text.includes(",")) return text.split(",").map((item) => Number(item.trim())).filter(Number.isFinite);
  const number = Number(text);
  return Number.isFinite(number) ? number : 640;
}

function valPayload() {
  const runs = selectedRuns.value.map((run) => run.path);
  if (!runs.length) throw new Error("请先在 Runs 中勾选模型");
  const payload: Record<string, unknown> = {
    runs,
    mode: form.value.mode,
    split: form.value.split,
    profile: form.value.profile.trim(),
    out: form.value.out.trim(),
    val: {
      imgsz: parseImgsz(form.value.imgsz),
      batch: Number(form.value.batch || 1),
      device: String(form.value.device).trim() || "0",
      workers: Number(form.value.workers || 0),
      conf: Number(form.value.conf || 0.001),
      iou: Number(form.value.iou || 0.7),
    },
  };
  if (form.value.mode === "custom") payload.val_data = form.value.valData.trim();
  return payload;
}

// ---- preflight / job ----
const preflighting = ref(false);
const starting = ref(false);
const preflightResult = ref<ValPreflight | null>(null);
const job = ref<ValJob | null>(null);
const jobLogText = ref("");
const jobError = ref("");
let jobTimer: number | null = null;

const jobRunning = computed(() => !!job.value && ["queued", "running"].includes(job.value.status));

function stopPolling() {
  if (jobTimer !== null) {
    clearInterval(jobTimer);
    jobTimer = null;
  }
}

async function preflight() {
  preflighting.value = true;
  preflightResult.value = null;
  jobError.value = "";
  try {
    preflightResult.value = await getJSON<ValPreflight>("/api/val/preflight", {
      method: "POST",
      body: JSON.stringify(valPayload()),
    });
    const result = preflightResult.value;
    jobLogText.value =
      [result.stdout, result.stderr].filter(Boolean).join("\n") || JSON.stringify(result.config, null, 2);
  } catch (e) {
    jobError.value = String(e);
    jobLogText.value = String(e);
  } finally {
    preflighting.value = false;
  }
}

async function startJob() {
  if (jobRunning.value) return;
  starting.value = true;
  jobError.value = "";
  try {
    const created = await getJSON<ValJob>("/api/val/jobs", {
      method: "POST",
      body: JSON.stringify(valPayload()),
    });
    job.value = created;
    jobLogText.value = `job ${created.id}\nconfig: ${created.config}\n`;
    pollJob(created.id);
  } catch (e) {
    jobError.value = String(e);
    jobLogText.value = String(e);
  } finally {
    starting.value = false;
  }
}

function pollJob(id: string) {
  stopPolling();
  jobTimer = window.setInterval(async () => {
    try {
      const current = await getJSON<ValJob>(`/api/val/jobs/${id}`);
      job.value = current;
      jobLogText.value = (current.log || []).join("\n") || jobLogText.value;
      if (current.status === "completed" || current.status === "failed") {
        stopPolling();
        if (current.status === "completed" && current.out) {
          form.value.out = current.out;
          await loadResults(current.out);
          tab.value = "results";
        }
      }
    } catch (e) {
      stopPolling();
      jobError.value = String(e);
    }
  }, 1500);
}

async function cancelJob() {
  if (!job.value) return;
  try {
    job.value = await getJSON<ValJob>(`/api/val/jobs/${job.value.id}/cancel`, { method: "POST", body: "{}" });
  } catch (e) {
    jobError.value = String(e);
  }
}

onUnmounted(stopPolling);

// ---- results ----
const result = ref<ValResult | null>(null);
const out = ref("");
const error = ref("");
const loading = ref(false);

async function loadResults(path?: string) {
  loading.value = true;
  error.value = "";
  try {
    const url = path ? `/api/validation?out=${encodeURIComponent(path)}` : "/api/validation";
    result.value = await getJSON<ValResult>(url);
  } catch (e) {
    error.value = String(e);
  } finally {
    loading.value = false;
  }
}

const chartOption = computed<EChartsOption>(() => {
  const models = result.value?.groups?.flatMap((group) => group.models) ?? [];
  return {
    title: { text: "mAP50-95 对比" },
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: models.map((m) => m.model) },
    yAxis: { type: "value", max: 1 },
    series: [{ type: "bar", data: models.map((m) => Number(m["mAP50-95"]) || 0), color: "#4da3ff" }],
  };
});

const resultColumns = [
  { title: "Run", key: "run" },
  { title: "模型", key: "model" },
  { title: "状态", key: "status", width: 110 },
  { title: "参数量", key: "params", width: 100 },
  { title: "mAP50-95", key: "mAP50-95", width: 110 },
  { title: "mAP50", key: "mAP50", width: 100 },
  { title: "精确率", key: "precision", width: 100 },
  { title: "召回率", key: "recall", width: 100 },
  { title: "推理 ms", key: "infer_ms", width: 100 },
  { title: "错误", key: "error", ellipsis: true },
];

function resultImages(model: ValModel) {
  return model.files?.filter((file) => file.is_image) ?? [];
}

function resultLinks(model: ValModel) {
  return model.files?.filter((file) => !file.is_image) ?? [];
}

function statusType(status: string): "success" | "error" | "warning" | "default" {
  if (status === "completed" || status === "done") return "success";
  if (status === "failed" || status === "error") return "error";
  if (status === "partial") return "warning";
  return "default";
}

onMounted(() => {
  loadConfig();
  loadRuns();
  loadResults();
});
</script>

<template>
  <n-space vertical size="large">
    <n-tabs v-model:value="tab" type="line" animated>
      <!-- ========== Runs ========== -->
      <n-tab-pane name="runs" tab="Runs">
        <n-space vertical size="medium">
          <n-space align="center">
            <n-select
              v-model:value="root"
              :options="roots.map((r) => ({ label: r, value: r }))"
              placeholder="全部根目录"
              clearable
              style="max-width: 360px"
              @update:value="loadRuns"
            />
            <n-input v-model:value="search" placeholder="搜索 model / dataset / run..." style="max-width: 320px" clearable />
            <n-checkbox v-model:checked="onlyReady">只看有 best.pt</n-checkbox>
            <n-button @click="loadRuns">刷新</n-button>
            <n-tag type="info">已选 {{ selected.size }}</n-tag>
            <n-text depth="3">{{ groups.length }} 个数据集分组</n-text>
          </n-space>
          <n-alert v-if="runsError" type="error" :title="runsError" />
          <n-empty v-else-if="!visibleGroups.length" description="没有找到训练 run" />
          <n-card v-for="group in visibleGroups" :key="group.id" size="small">
            <template #header>
              <n-space align="center" :size="8">
                <span style="font-weight: 600">{{ group.dataset_root }}</span>
                <n-tag :type="group.compatible ? 'success' : 'error'" size="small">
                  {{ group.compatible ? "可对比" : "不可比" }}
                </n-tag>
                <n-text v-if="group.issues?.length" depth="3" style="font-size: 12px">
                  {{ group.issues.join("；") }}
                </n-text>
              </n-space>
            </template>
            <template #header-extra>
              <n-text depth="3" style="font-size: 12px">
                {{ group.task || "" }} · {{ group.runs.length }} models · fingerprint
                {{ (group.split_fingerprint || "-").slice(0, 12) }}
              </n-text>
            </template>
            <n-space vertical size="small">
              <n-space
                v-for="run in group.runs"
                :key="run.path"
                align="center"
                :size="12"
                style="flex-wrap: nowrap"
              >
                <n-checkbox
                  :checked="selected.has(run.path)"
                  :disabled="!run.has_weights"
                  @update:checked="(checked: boolean) => toggleRun(run, checked)"
                />
                <div style="flex: 1; min-width: 0">
                  <div :title="run.id" style="font-weight: 600; overflow: hidden; text-overflow: ellipsis">{{ run.id }}</div>
                  <n-text depth="3" style="font-size: 12px">
                    {{ run.dataset_root || "no dataset" }} · {{ (run.git as any)?.short_commit || "no git" }}
                  </n-text>
                </div>
                <n-text depth="3" style="font-size: 12px; white-space: nowrap">
                  {{ run.task }} · params {{ run.params ?? "-" }}
                </n-text>
                <n-text style="font-size: 12px; white-space: nowrap">mAP50-95 {{ fmt(trainMap(run)) }}</n-text>
                <n-text depth="3" style="font-size: 12px; white-space: nowrap">
                  val: {{ run.val_profiles?.length ? run.val_profiles.join(", ") : "no" }} ·
                  {{ run.export_files?.length || 0 }} export
                </n-text>
                <n-button size="tiny" quaternary @click="openDetail(run)">详情</n-button>
              </n-space>
            </n-space>
          </n-card>
        </n-space>
      </n-tab-pane>

      <!-- ========== New Val ========== -->
      <n-tab-pane name="new" tab="新建验证">
        <n-grid cols="1 m:2" :x-gap="16" :y-gap="16">
          <n-grid-item>
            <n-card title="已选 Runs" size="small">
              <n-space vertical size="small">
                <n-text v-if="!selectedRuns.length" depth="3">在 Runs 页签中勾选模型</n-text>
                <n-space v-else>
                  <n-tag
                    v-for="run in selectedRuns"
                    :key="run.path"
                    closable
                    @close="toggleRun(run, false)"
                  >
                    {{ run.id }}
                  </n-tag>
                </n-space>
              </n-space>
            </n-card>
            <n-card title="验证参数" size="small" style="margin-top: 16px">
              <n-form label-placement="top" size="small">
                <n-grid cols="2" :x-gap="12">
                  <n-grid-item>
                    <n-form-item label="模式">
                      <n-select
                        v-model:value="form.mode"
                        :options="[
                          { label: '数据集自带 val split', value: 'dataset' },
                          { label: '用户提供验证集', value: 'custom' },
                        ]"
                      />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="split">
                      <n-select
                        v-model:value="form.split"
                        :options="['val', 'train', 'test'].map((v) => ({ label: v, value: v }))"
                      />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item v-if="form.mode === 'custom'" :span="2">
                    <n-form-item label="验证集路径">
                      <n-input v-model:value="form.valData" placeholder="用户目录/data.yaml" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="profile">
                      <n-input v-model:value="form.profile" placeholder="留空自动" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="输出 out">
                      <n-input v-model:value="form.out" placeholder="用户目录/val/xxx" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="imgsz">
                      <n-input v-model:value="form.imgsz" placeholder="640 或 480,640" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="batch">
                      <n-input-number v-model:value="form.batch" :min="1" style="width: 100%" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="device">
                      <n-input v-model:value="form.device" placeholder="0 / cpu" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="workers">
                      <n-input-number v-model:value="form.workers" :min="0" style="width: 100%" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="conf">
                      <n-input-number v-model:value="form.conf" :step="0.001" style="width: 100%" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="iou">
                      <n-input-number v-model:value="form.iou" :step="0.01" style="width: 100%" />
                    </n-form-item>
                  </n-grid-item>
                </n-grid>
                <n-space>
                  <n-button :loading="preflighting" @click="preflight">预检</n-button>
                  <n-button type="primary" :loading="starting" :disabled="jobRunning" @click="startJob">
                    开始验证
                  </n-button>
                </n-space>
              </n-form>
            </n-card>
          </n-grid-item>
          <n-grid-item>
            <n-card title="预检 / 任务" size="small">
              <n-space vertical size="small" style="width: 100%">
                <n-space align="center">
                  <n-tag
                    :type="
                      job?.status === 'completed'
                        ? 'success'
                        : job?.status === 'failed'
                          ? 'error'
                          : jobRunning
                            ? 'warning'
                            : preflightResult
                              ? preflightResult.ok
                                ? 'success'
                                : 'error'
                              : 'default'
                    "
                  >
                    {{
                      job?.status ||
                      (preflighting
                        ? "预检中"
                        : preflightResult
                          ? preflightResult.ok
                            ? "预检通过"
                            : "预检失败"
                          : "未启动")
                    }}
                  </n-tag>
                  <n-button v-if="jobRunning" size="small" @click="cancelJob">取消</n-button>
                </n-space>
                <n-alert v-if="jobError" type="error" :title="jobError" />
                <n-log
                  v-if="jobLogText"
                  :lines="jobLogText.split('\n')"
                  style="height: 420px"
                  :font-size="12"
                />
                <n-text v-else depth="3">等待预检或任务...</n-text>
              </n-space>
            </n-card>
          </n-grid-item>
        </n-grid>
      </n-tab-pane>

      <!-- ========== Results ========== -->
      <n-tab-pane name="results" tab="结果">
        <n-space vertical size="large">
          <n-space>
            <n-input v-model:value="out" placeholder="验证 out 目录；留空自动最新" style="max-width: 520px" />
            <n-button @click="loadResults(out || undefined)" :loading="loading">加载</n-button>
          </n-space>
          <n-alert v-if="error" type="error" :title="error" />
          <template v-else-if="result">
            <n-space align="center">
              <n-tag :type="statusType(result.status)">{{ result.status }}</n-tag>
              <n-text depth="3">
                models {{ result.models_ok ?? "-" }}/{{ result.models_total ?? "-" }} · mode {{ result.mode }} ·
                profile {{ result.profile }}
              </n-text>
            </n-space>
            <Chart :option="chartOption" />
            <n-card v-for="group in result.groups" :key="group.id" :title="group.dataset">
              <template #header-extra>
                <n-space align="center" :size="12">
                  <n-text depth="3">{{ group.data_config }}</n-text>
                  <n-space v-if="group.comparison_files?.length" :size="8">
                    <n-a
                      v-for="file in group.comparison_files"
                      :key="file.path"
                      :href="file.url"
                      target="_blank"
                      rel="noreferrer"
                    >
                      {{ file.name }}
                    </n-a>
                  </n-space>
                </n-space>
              </template>
              <n-data-table :columns="resultColumns" :data="group.models" :bordered="false" />
              <n-space vertical size="small" style="margin-top: 16px">
                <n-card v-for="model in group.models" :key="model.save_dir" size="small">
                  <template #header>
                    <n-space align="center" :size="8">
                      <span>{{ model.model }}</span>
                      <n-tag size="small" :type="statusType(model.status)">{{ model.status }}</n-tag>
                    </n-space>
                  </template>
                  <n-space align="center">
                    <n-image
                      v-for="file in resultImages(model)"
                      :key="file.path"
                      width="120"
                      height="84"
                      object-fit="cover"
                      :src="file.url"
                      :preview-src="file.url"
                    />
                    <n-a
                      v-for="file in resultLinks(model)"
                      :key="file.path"
                      :href="file.url"
                      target="_blank"
                      rel="noreferrer"
                      style="font-size: 12px"
                    >
                      {{ file.name }}
                    </n-a>
                  </n-space>
                </n-card>
              </n-space>
            </n-card>
          </template>
        </n-space>
      </n-tab-pane>
    </n-tabs>

    <!-- run detail dialog -->
    <n-modal v-model:show="showDetail" preset="card" style="width: min(860px, 92vw)" :title="detailRun?.id || 'Run'">
      <n-log :lines="detailJson.split('\n')" style="height: 480px" :font-size="12" />
    </n-modal>
  </n-space>
</template>
