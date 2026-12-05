<script setup lang="ts">
import { computed, h, onMounted, onUnmounted, ref } from "vue";
import { NButton } from "naive-ui";
import { getJSON } from "../api";
import type { FileInfo, RunGroup, RunInfo, TrainJob, TrainPreflight } from "../types";

// ---- tabs ----
const tab = ref<"runs" | "new">("runs");

// ---- runs list (existing) ----
const groups = ref<RunGroup[]>([]);
const search = ref("");
const error = ref("");
const detail = ref<any>(null);
const showDetail = ref(false);
const detailLoading = ref(false);

async function loadRuns() {
  try {
    groups.value = (await getJSON<{ groups: RunGroup[] }>("/api/training")).groups;
  } catch (e) {
    error.value = String(e);
  }
}

const filtered = computed(() =>
  groups.value.filter((group) =>
    group.runs.some((run) =>
      `${run.id} ${run.path} ${run.dataset_root}`.toLowerCase().includes(search.value.toLowerCase()),
    ),
  ),
);

const metric = (run: RunInfo) =>
  run.train_metrics?.["metrics/mAP50-95(B)"] ??
  run.train_metrics?.["metrics/mAP50-95(M)"] ??
  run.train_metrics?.["metrics/mAP50-95(P)"];

async function openDetail(run: RunInfo) {
  detailLoading.value = true;
  showDetail.value = true;
  try {
    detail.value = await getJSON<any>(`/api/training/run?path=${encodeURIComponent(run.path)}`);
  } catch (e) {
    detail.value = { error: String(e) };
  } finally {
    detailLoading.value = false;
  }
}

function runColumns(group: RunGroup) {
  return [
    { title: "Run", key: "id" },
    { title: "任务", key: "task", width: 100 },
    { title: "参数量", key: "params", width: 110 },
    {
      title: "训练 mAP50-95",
      key: "metric",
      width: 140,
      render: (row: RunInfo) => metric(row)?.toFixed(4) ?? "-",
    },
    {
      title: "Git",
      key: "git",
      width: 120,
      render: (row: RunInfo) => (row.git as any)?.short_commit ?? "-",
    },
    {
      title: "操作",
      key: "action",
      width: 100,
      render: (row: RunInfo) =>
        h(NButton, { size: "small", onClick: () => openDetail(row) }, { default: () => "详情" }),
    },
  ];
}

// ---- new training form ----
const form = ref({
  id: "",
  task: "detect",
  model: "",
  data: "",
  pretrained: "",
  pretrainedSource: "",
  allowNcRemap: false,
  notes: "",
  project: "",
  epochs: 100,
  imgsz: "640",
  batch: 16,
  device: "0",
  workers: 8,
  seed: 0,
  deterministic: true,
  amp: true,
  patience: 50,
  optimizer: "",
  lr0: null as number | null,
});

function parseImgsz(value: string): number | number[] {
  const text = value.trim();
  if (!text) return 640;
  if (text.includes(",")) return text.split(",").map((item) => Number(item.trim())).filter(Number.isFinite);
  const number = Number(text);
  return Number.isFinite(number) ? number : 640;
}

async function loadConfig() {
  try {
    const cfg = await getJSON<{ root?: string }>("/api/config");
    if (cfg.root && !form.value.project.trim()) form.value.project = cfg.root + "/runs";
  } catch {
    /* auth/config errors are surfaced elsewhere */
  }
}

function trainPayload() {
  const f = form.value;
  if (!f.id.trim()) throw new Error("id 必填");
  if (!f.model.trim()) throw new Error("model 必填");
  if (!f.data.trim()) throw new Error("data 必填");
  if (!f.project.trim()) throw new Error("train.project 必填");
  if (f.pretrained.trim() && !f.pretrainedSource.trim()) {
    throw new Error("填写 pretrained 时必须提供 pretrained_source");
  }
  const train: Record<string, unknown> = {
    project: f.project.trim(),
    epochs: f.epochs,
    imgsz: parseImgsz(f.imgsz),
    batch: f.batch,
    device: f.device.trim() || "0",
    workers: f.workers,
    seed: f.seed,
    deterministic: f.deterministic,
    amp: f.amp,
    patience: f.patience,
  };
  if (f.optimizer.trim()) train.optimizer = f.optimizer.trim();
  if (f.lr0 != null) train.lr0 = f.lr0;
  const payload: Record<string, unknown> = {
    id: f.id.trim(),
    task: f.task,
    model: f.model.trim(),
    data: f.data.trim(),
    allow_nc_remap: f.allowNcRemap,
    notes: f.notes,
    train,
  };
  if (f.pretrained.trim()) {
    payload.pretrained = f.pretrained.trim();
    payload.pretrained_source = f.pretrainedSource.trim();
  }
  return payload;
}

// ---- preflight / job ----
const preflighting = ref(false);
const starting = ref(false);
const preflightResult = ref<TrainPreflight | null>(null);
const job = ref<TrainJob | null>(null);
const jobError = ref("");
const logText = ref("");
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
    preflightResult.value = await getJSON<TrainPreflight>("/api/train/preflight", {
      method: "POST",
      body: JSON.stringify(trainPayload()),
    });
    const result = preflightResult.value;
    logText.value =
      [result.stdout, result.stderr].filter(Boolean).join("\n") ||
      JSON.stringify(result.config, null, 2);
  } catch (e) {
    jobError.value = String(e);
    logText.value = String(e);
  } finally {
    preflighting.value = false;
  }
}

async function startJob() {
  if (jobRunning.value) return;
  starting.value = true;
  jobError.value = "";
  try {
    const created = await getJSON<TrainJob>("/api/train/jobs", {
      method: "POST",
      body: JSON.stringify(trainPayload()),
    });
    job.value = created;
    logText.value = `job ${created.id}\nrun_dir: ${created.run_dir}\nconfig: ${created.config}\n`;
    pollJob(created.id);
  } catch (e) {
    jobError.value = String(e);
    logText.value = String(e);
  } finally {
    starting.value = false;
  }
}

function pollJob(id: string) {
  stopPolling();
  jobTimer = window.setInterval(async () => {
    try {
      const current = await getJSON<TrainJob>(`/api/train/jobs/${id}`);
      job.value = current;
      logText.value = (current.log || []).join("\n") || logText.value;
      if (["completed", "failed", "cancelled"].includes(current.status)) {
        stopPolling();
        if (current.status === "completed") await loadRuns();
      }
    } catch (e) {
      stopPolling();
      jobError.value = String(e);
    }
  }, 2000);
}

async function cancelJob() {
  if (!job.value) return;
  try {
    job.value = await getJSON<TrainJob>(`/api/train/jobs/${job.value.id}/cancel`, {
      method: "POST",
      body: "{}",
    });
  } catch (e) {
    jobError.value = String(e);
  }
}

async function adoptLatestJob() {
  // restore an in-flight job after page refresh
  try {
    const data = await getJSON<{ jobs: TrainJob[] }>("/api/train/jobs");
    const latest = data.jobs[0];
    if (latest && ["queued", "running"].includes(latest.status)) {
      job.value = latest;
      logText.value = (latest.log || []).join("\n");
      pollJob(latest.id);
    } else if (latest) {
      job.value = latest;
      logText.value = (latest.log || []).join("\n");
    }
  } catch {
    /* jobs are optional */
  }
}

function jobStatusType(status: string): "success" | "error" | "warning" | "info" | "default" {
  if (status === "completed") return "success";
  if (status === "failed") return "error";
  if (status === "cancelled") return "warning";
  if (["queued", "running"].includes(status)) return "info";
  return "default";
}

onMounted(() => {
  loadConfig();
  loadRuns();
  adoptLatestJob();
});

onUnmounted(stopPolling);
</script>

<template>
  <n-space vertical size="large">
    <n-alert v-if="error" type="error" :title="error" />
    <n-tabs v-model:value="tab" type="line" animated>
      <!-- ========== Runs ========== -->
      <n-tab-pane name="runs" tab="Runs">
        <n-space vertical size="large">
          <n-input v-model:value="search" placeholder="搜索 run / dataset" clearable />
          <n-card v-for="group in filtered" :key="group.id" :title="group.dataset_root">
            <template #header-extra>
              <n-tag :type="group.compatible ? 'success' : 'error'">
                {{ group.compatible ? "可比" : "冲突" }}
              </n-tag>
            </template>
            <n-data-table :columns="runColumns(group)" :data="group.runs" :bordered="false" />
          </n-card>
          <n-empty v-if="!filtered.length" description="没有找到训练 run" />
        </n-space>
      </n-tab-pane>

      <!-- ========== New Training ========== -->
      <n-tab-pane name="new" tab="新建训练">
        <n-grid cols="1 m:2" :x-gap="16" :y-gap="16">
          <n-grid-item>
            <n-card title="训练配置" size="small">
              <n-form label-placement="top" size="small">
                <n-grid cols="2" :x-gap="12">
                  <n-grid-item>
                    <n-form-item label="run id">
                      <n-input v-model:value="form.id" placeholder="model__dataset__var__YYYYMMDD-HHMM" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="task">
                      <n-select
                        v-model:value="form.task"
                        :options="['detect', 'segment', 'classify', 'pose', 'obb'].map((v) => ({ label: v, value: v }))"
                      />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item :span="2">
                    <n-form-item label="model（YAML 路径）">
                      <n-input v-model:value="form.model" placeholder="/abs/path/to/model.yaml" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item :span="2">
                    <n-form-item label="data（data.yaml 路径）">
                      <n-input v-model:value="form.data" placeholder="/abs/path/to/data.yaml" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item :span="2">
                    <n-form-item label="pretrained（可选，.pt 权重）">
                      <n-input v-model:value="form.pretrained" placeholder="/abs/path/to/weights.pt" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item v-if="form.pretrained.trim()" :span="2">
                    <n-form-item label="pretrained_source *">
                      <n-input
                        v-model:value="form.pretrainedSource"
                        placeholder="来源、是否改过、是否再训练"
                      />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="project（run 根目录）">
                      <n-input v-model:value="form.project" placeholder="用户目录/runs" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="epochs">
                      <n-input-number v-model:value="form.epochs" :min="1" style="width: 100%" />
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
                    <n-form-item label="seed">
                      <n-input-number v-model:value="form.seed" :min="0" style="width: 100%" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="patience（早停）">
                      <n-input-number v-model:value="form.patience" :min="0" style="width: 100%" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="optimizer（留空默认）">
                      <n-input v-model:value="form.optimizer" placeholder="auto / sgd / adam" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="lr0（留空默认）">
                      <n-input-number
                        v-model:value="form.lr0"
                        :step="0.001"
                        :min="0"
                        clearable
                        style="width: 100%"
                      />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="deterministic">
                      <n-switch v-model:value="form.deterministic" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="amp">
                      <n-switch v-model:value="form.amp" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item>
                    <n-form-item label="allow_nc_remap（变体标记）">
                      <n-switch v-model:value="form.allowNcRemap" />
                    </n-form-item>
                  </n-grid-item>
                  <n-grid-item :span="2">
                    <n-form-item label="notes">
                      <n-input v-model:value="form.notes" type="textarea" :rows="2" placeholder="续训、异常、已知限制等" />
                    </n-form-item>
                  </n-grid-item>
                </n-grid>
                <n-space>
                  <n-button :loading="preflighting" @click="preflight">预检</n-button>
                  <n-button type="primary" :loading="starting" :disabled="jobRunning" @click="startJob">
                    开始训练
                  </n-button>
                </n-space>
              </n-form>
            </n-card>
          </n-grid-item>
          <n-grid-item>
            <n-card title="预检 / 任务" size="small">
              <n-space vertical size="small" style="width: 100%">
                <n-space align="center">
                  <n-tag :type="jobStatusType(job?.status || '')">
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
                  <n-text v-if="job?.run_dir" depth="3" style="font-size: 12px">{{ job.run_dir }}</n-text>
                  <n-button v-if="jobRunning" size="small" @click="cancelJob">取消</n-button>
                </n-space>
                <n-alert v-if="jobError" type="error" :title="jobError" />
                <n-log v-if="logText" :lines="logText.split('\n')" style="height: 480px" :font-size="12" />
                <n-text v-else depth="3">等待预检或任务...</n-text>
              </n-space>
            </n-card>
          </n-grid-item>
        </n-grid>
      </n-tab-pane>
    </n-tabs>

    <!-- run detail dialog -->
    <n-modal v-model:show="showDetail" preset="card" style="width: min(960px, 92vw)" title="训练详情">
      <n-spin :show="detailLoading">
        <n-alert v-if="detail?.error" type="error" :title="detail.error" />
        <template v-else-if="detail">
          <n-descriptions bordered :column="2" size="small">
            <n-descriptions-item label="任务">{{ detail.run.task }}</n-descriptions-item>
            <n-descriptions-item label="状态">{{ detail.run.status }}</n-descriptions-item>
            <n-descriptions-item label="参数量">{{ detail.run.params }}</n-descriptions-item>
            <n-descriptions-item label="数据集">{{ detail.run.dataset_root }}</n-descriptions-item>
            <n-descriptions-item label="Git" :span="2">
              {{ detail.run.git?.short_commit }} / {{ detail.run.git?.branch }}
            </n-descriptions-item>
            <n-descriptions-item label="包版本" :span="2">
              {{ JSON.stringify(detail.run.packages) }}
            </n-descriptions-item>
          </n-descriptions>
          <n-space v-if="detail.files?.length" style="margin-top: 16px">
            <n-image
              v-for="file in detail.files.filter((f: FileInfo) => f.is_image)"
              :key="file.path"
              width="120"
              height="84"
              object-fit="cover"
              :src="file.url"
              :preview-src="file.url"
            />
          </n-space>
        </template>
      </n-spin>
    </n-modal>
  </n-space>
</template>
