<script setup lang="ts">
import { computed, h, onMounted, onUnmounted, ref } from "vue";
import { NButton } from "naive-ui";
import { getJSON } from "../api";
import type { BrowseEntry, DataItem, DataJob, DataField, DataOperation } from "../types";

const tab = ref<"browse" | "ops">("browse");

// ---- dataset listing (original webui feature) ----
const rows = ref<DataItem[]>([]);
const error = ref("");
const detail = ref<any>(null);
const showDetail = ref(false);

async function loadRows() {
  try {
    rows.value = (await getJSON<{ items: DataItem[] }>("/api/data")).items;
  } catch (e) {
    error.value = String(e);
  }
}

async function openDetail(row: DataItem) {
  detail.value = await getJSON<any>(`/api/data/detail?path=${encodeURIComponent(row.path)}`);
  showDetail.value = true;
}

const columns = [
  { title: "名称", key: "name", ellipsis: true },
  { title: "类型", key: "kind", width: 110 },
  { title: "大小", key: "size", width: 120, render: (row: DataItem) => `${(row.size / 1024).toFixed(1)} KB` },
  { title: "路径", key: "path", ellipsis: true },
  {
    title: "操作",
    key: "action",
    width: 100,
    render: (row: DataItem) =>
      h(NButton, { size: "small", onClick: () => openDetail(row) }, { default: () => "预览" }),
  },
];

// ---- operations ----
const operations = ref<DataOperation[]>([]);
const opError = ref("");
const currentOp = ref<DataOperation | null>(null);
const args = ref<Record<string, any>>({});

const opGroups = computed(() => {
  const map = new Map<string, DataOperation[]>();
  for (const op of operations.value) {
    if (!map.has(op.group)) map.set(op.group, []);
    map.get(op.group)!.push(op);
  }
  return [...map.entries()];
});

function selectOp(op: DataOperation) {
  currentOp.value = op;
  const initial: Record<string, any> = {};
  for (const field of op.fields) initial[field.name] = field.default;
  args.value = initial;
}

function missingRequired(): string[] {
  if (!currentOp.value) return [];
  return currentOp.value.fields
    .filter((field) => field.required && !String(args.value[field.name] ?? "").trim())
    .map((field) => field.label);
}

// ---- job ----
const job = ref<DataJob | null>(null);
const jobError = ref("");
const running = ref(false);
let jobTimer: number | null = null;

function stopPolling() {
  if (jobTimer !== null) {
    clearInterval(jobTimer);
    jobTimer = null;
  }
}

async function runOp() {
  if (!currentOp.value) return;
  const missing = missingRequired();
  if (missing.length) {
    jobError.value = `请填写：${missing.join("、")}`;
    return;
  }
  running.value = true;
  jobError.value = "";
  try {
    const data = await getJSON<{ job: DataJob }>("/api/data/run", {
      method: "POST",
      body: JSON.stringify({ op: currentOp.value.id, args: args.value }),
    });
    job.value = data.job;
    pollJob(data.job.id);
  } catch (e) {
    jobError.value = String(e);
  } finally {
    running.value = false;
  }
}

function pollJob(id: string) {
  stopPolling();
  jobTimer = window.setInterval(async () => {
    try {
      const data = await getJSON<{ job: DataJob }>(`/api/data/jobs/${id}`);
      job.value = data.job;
      if (["done", "error"].includes(data.job.status)) stopPolling();
    } catch (e) {
      stopPolling();
      jobError.value = String(e);
    }
  }, 1200);
}

onUnmounted(stopPolling);

const jobLogText = computed(() => (job.value?.log || []).join("\n"));

function classStats(): { id: string; name: string; count: number }[] {
  const stats = job.value?.result?.stats as any;
  return stats?.classes ?? [];
}

function statCards(): { value: number | string; label: string }[] {
  const stats = job.value?.result?.stats as any;
  if (!stats) return [];
  return [
    { value: stats.images ?? 0, label: "图片" },
    { value: stats.labels ?? 0, label: "标签文件" },
    { value: stats.boxes ?? 0, label: "目标框" },
    { value: stats.missing_labels ?? 0, label: "缺标签" },
    { value: stats.empty_labels ?? 0, label: "空标签" },
    { value: stats.malformed_lines ?? 0, label: "格式错误" },
  ];
}

const maxClassCount = computed(() => Math.max(1, ...classStats().map((c) => c.count)));

// ---- browse modal (directory picker for path fields) ----
const browseOpen = ref(false);
const browseTarget = ref("");
const browseEntry = ref<BrowseEntry | null>(null);
const browseError = ref("");
let browseField = "";

async function openBrowse(fieldName: string) {
  browseField = fieldName;
  browseTarget.value = String(args.value[fieldName] ?? "");
  browseOpen.value = true;
  await loadBrowse(browseTarget.value);
}

async function loadBrowse(path: string) {
  browseError.value = "";
  try {
    browseEntry.value = await getJSON<BrowseEntry>(
      `/api/data/browse?path=${encodeURIComponent(path)}`,
    );
    browseTarget.value = browseEntry.value.path;
  } catch (e) {
    browseError.value = String(e);
    browseEntry.value = null;
  }
}

function pickDir(path: string) {
  args.value[browseField] = path;
  browseOpen.value = false;
}

onMounted(() => {
  loadRows();
  getJSON<{ operations: DataOperation[] }>("/api/data/operations")
    .then((data) => {
      operations.value = data.operations;
      if (data.operations.length) selectOp(data.operations[0]);
    })
    .catch((e) => {
      opError.value = String(e);
    });
});
</script>

<template>
  <n-space vertical size="large">
    <n-alert v-if="error" type="error" :title="error" />
    <n-tabs v-model:value="tab" type="line" animated>
      <!-- ========== browse ========== -->
      <n-tab-pane name="browse" tab="数据浏览">
        <n-data-table :columns="columns" :data="rows" :pagination="{ pageSize: 15 }" />
        <n-modal v-model:show="showDetail" preset="card" style="width: min(980px, 92vw)" title="数据预览">
          <n-space style="flex-wrap: wrap">
            <n-image
              v-for="file in detail?.files?.filter((f: any) => f.is_image) ?? []"
              :key="file.path"
              width="120"
              height="84"
              object-fit="cover"
              :src="file.url"
              :preview-src="file.url"
            />
          </n-space>
        </n-modal>
      </n-tab-pane>

      <!-- ========== operations ========== -->
      <n-tab-pane name="ops" tab="处理操作">
        <n-alert v-if="opError" type="error" :title="opError" />
        <n-grid v-else cols="1 m:4" :x-gap="16" :y-gap="16">
          <!-- operation list -->
          <n-grid-item>
            <n-card title="处理操作" size="small" style="position: sticky; top: 0">
              <n-space vertical size="small">
                <div v-for="[group, ops] in opGroups" :key="group">
                  <n-text depth="3" style="font-size: 12px; font-weight: 600">{{ group }}</n-text>
                  <n-button
                    v-for="op in ops"
                    :key="op.id"
                    size="small"
                    quaternary
                    block
                    :type="currentOp?.id === op.id ? 'primary' : 'default'"
                    style="justify-content: flex-start; margin-top: 4px"
                    @click="selectOp(op)"
                  >
                    {{ op.label }}
                  </n-button>
                </div>
              </n-space>
            </n-card>
          </n-grid-item>

          <!-- form -->
          <n-grid-item :span="2">
            <n-card :title="currentOp?.label || '选择操作'" size="small">
              <template #header-extra>
                <n-text depth="3" style="font-size: 12px">{{ currentOp?.description }}</n-text>
              </template>
              <n-form v-if="currentOp" label-placement="top" size="small">
                <n-grid cols="2" :x-gap="12">
                  <n-grid-item
                    v-for="field in currentOp.fields"
                    :key="field.name"
                    :span="field.type === 'text' && field.name === 'mapping' ? 2 : 1"
                  >
                    <n-form-item :label="field.label + (field.required ? ' *' : '')">
                      <!-- bool -->
                      <n-checkbox v-if="field.type === 'bool'" :checked="!!args[field.name]"
                        @update:checked="(v: boolean) => (args[field.name] = v)">
                        启用
                      </n-checkbox>
                      <!-- select -->
                      <n-select
                        v-else-if="field.type === 'select'"
                        :value="args[field.name]"
                        :options="field.options || []"
                        @update:value="(v: any) => (args[field.name] = v)"
                      />
                      <!-- path with browse -->
                      <n-input-group v-else-if="field.type === 'path'">
                        <n-input
                          :value="String(args[field.name] ?? '')"
                          placeholder="/path/to/folder"
                          @update:value="(v: string) => (args[field.name] = v)"
                        />
                        <n-button @click="openBrowse(field.name)">浏览</n-button>
                      </n-input-group>
                      <!-- numbers -->
                      <n-input-number
                        v-else-if="field.type === 'int' || field.type === 'float'"
                        :value="args[field.name]"
                        :step="field.type === 'int' ? 1 : 'any'"
                        style="width: 100%"
                        @update:value="(v: any) => (args[field.name] = v)"
                      />
                      <!-- text -->
                      <n-input
                        v-else
                        :value="String(args[field.name] ?? '')"
                        @update:value="(v: string) => (args[field.name] = v)"
                      />
                      <div v-if="field.help" style="font-size: 12px; color: #999; margin-top: 2px">
                        {{ field.help }}
                      </div>
                    </n-form-item>
                  </n-grid-item>
                </n-grid>
                <n-space align="center">
                  <n-button type="primary" :loading="running" @click="runOp">运行</n-button>
                  <n-text v-if="jobError" type="error" style="font-size: 12px">{{ jobError }}</n-text>
                </n-space>
              </n-form>
            </n-card>
          </n-grid-item>

          <!-- job result -->
          <n-grid-item>
            <n-card title="任务" size="small">
              <n-space vertical size="small" style="width: 100%">
                <n-space align="center">
                  <n-tag
                    :type="
                      job?.status === 'done' ? 'success' : job?.status === 'error' ? 'error' : job ? 'warning' : 'default'
                    "
                  >
                    {{ job?.status || "等待" }}
                  </n-tag>
                  <n-text v-if="job?.label" depth="3" style="font-size: 12px">{{ job.label }}</n-text>
                </n-space>

                <template v-if="job?.result">
                  <n-text v-if="job.result.message" depth="3" style="font-size: 12px">
                    {{ job.result.message }}
                  </n-text>
                  <n-grid cols="3" :x-gap="8" :y-gap="8" v-if="statCards().length">
                    <n-grid-item v-for="card in statCards()" :key="card.label">
                      <n-card size="small" embedded>
                        <n-statistic :label="card.label" :value="card.value" />
                      </n-card>
                    </n-grid-item>
                  </n-grid>
                  <template v-if="classStats().length">
                    <n-text depth="3" style="font-size: 12px; font-weight: 600">类别分布</n-text>
                    <n-space vertical :size="6">
                      <n-space v-for="cls in classStats()" :key="cls.id" align="center" :size="8" style="width: 100%">
                        <n-text style="width: 90px; font-size: 12px" ellipsis>
                          {{ cls.name || cls.id }}
                        </n-text>
                        <div style="flex: 1; background: #eee; border-radius: 4px; height: 10px">
                          <div
                            style="background: #4da3ff; height: 10px; border-radius: 4px"
                            :style="{ width: `${(cls.count / maxClassCount) * 100}%` }"
                          />
                        </div>
                        <n-text style="width: 48px; font-size: 12px; text-align: right">{{ cls.count }}</n-text>
                      </n-space>
                    </n-space>
                  </template>
                  <n-space v-if="job.result.preview?.length" style="flex-wrap: wrap">
                    <n-image
                      v-for="item in job.result.preview"
                      :key="item.path"
                      width="72"
                      height="54"
                      object-fit="cover"
                      :src="item.url"
                      :preview-src="item.url"
                    />
                  </n-space>
                  <n-space v-if="job.result.outputs?.length" style="flex-wrap: wrap">
                    <n-image
                      v-for="item in job.result.outputs.filter((o) => o.image).slice(0, 24)"
                      :key="item.path"
                      width="72"
                      height="54"
                      object-fit="cover"
                      :src="item.url"
                      :preview-src="item.url"
                    />
                  </n-space>
                </template>

                <n-alert v-if="job?.error" type="error" :title="job.error" />
                <n-log v-if="jobLogText" :lines="jobLogText.split('\n')" style="height: 240px" :font-size="12" />
              </n-space>
            </n-card>
          </n-grid-item>
        </n-grid>

        <!-- directory picker -->
        <n-modal v-model:show="browseOpen" preset="card" style="width: min(720px, 92vw)" title="选择目录">
          <n-space vertical size="small">
            <n-input-group>
              <n-input v-model:value="browseTarget" placeholder="/path" @keyup.enter="loadBrowse(browseTarget)" />
              <n-button @click="loadBrowse(browseTarget)">跳转</n-button>
              <n-button v-if="browseEntry?.parent" @click="loadBrowse(browseEntry.parent)">上一级</n-button>
            </n-input-group>
            <n-alert v-if="browseError" type="error" :title="browseError" />
            <n-scrollbar style="max-height: 360px">
              <n-space vertical :size="6">
                <n-button
                  v-for="dir in browseEntry?.dirs ?? []"
                  :key="dir.path"
                  size="small"
                  quaternary
                  block
                  style="justify-content: flex-start"
                  @click="loadBrowse(dir.path)"
                >
                  📁 {{ dir.name }}
                </n-button>
                <n-text depth="3" style="font-size: 12px; padding: 4px">
                  当前目录：{{ browseEntry?.images ?? 0 }} 张图片，{{ browseEntry?.labels ?? 0 }} 个 txt
                </n-text>
              </n-space>
            </n-scrollbar>
            <n-space justify="end">
              <n-button type="primary" :disabled="!browseEntry" @click="pickDir(browseEntry!.path)">
                选择当前目录
              </n-button>
            </n-space>
          </n-space>
        </n-modal>
      </n-tab-pane>
    </n-tabs>
  </n-space>
</template>
