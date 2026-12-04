<script setup lang="ts">
import { computed, h, onMounted, ref } from "vue";
import { NButton } from "naive-ui";
import { getJSON } from "../api";
import type { FileInfo, RunGroup, RunInfo } from "../types";

const groups = ref<RunGroup[]>([]);
const search = ref("");
const error = ref("");
const detail = ref<any>(null);
const showDetail = ref(false);
const detailLoading = ref(false);

onMounted(async () => {
  try { groups.value = (await getJSON<{ groups: RunGroup[] }>("/api/training")).groups; }
  catch (e) { error.value = String(e); }
});

const filtered = computed(() => groups.value.filter((group) =>
  group.runs.some((run) => `${run.id} ${run.path} ${run.dataset_root}`.toLowerCase().includes(search.value.toLowerCase()))
));

const metric = (run: RunInfo) => run.train_metrics?.["metrics/mAP50-95(B)"]
  ?? run.train_metrics?.["metrics/mAP50-95(M)"]
  ?? run.train_metrics?.["metrics/mAP50-95(P)"];

async function openDetail(run: RunInfo) {
  detailLoading.value = true; showDetail.value = true;
  try { detail.value = await getJSON<any>(`/api/training/run?path=${encodeURIComponent(run.path)}`); }
  catch (e) { detail.value = { error: String(e) }; }
  finally { detailLoading.value = false; }
}

function runColumns(group: RunGroup) {
  return [
    { title: "Run", key: "id" },
    { title: "任务", key: "task", width: 100 },
    { title: "参数量", key: "params", width: 110 },
    { title: "训练 mAP50-95", key: "metric", width: 140, render: (row: RunInfo) => metric(row)?.toFixed(4) ?? "-" },
    { title: "Git", key: "git", width: 120, render: (row: RunInfo) => (row.git as any)?.short_commit ?? "-" },
    { title: "操作", key: "action", width: 100, render: (row: RunInfo) =>
      h(NButton, { size: "small", onClick: () => openDetail(row) }, { default: () => "详情" }) }
  ];
}
</script>

<template>
  <n-space vertical size="large">
    <n-input v-model:value="search" placeholder="搜索 run / dataset" clearable />
    <n-alert v-if="error" type="error" :title="error" />
    <n-card v-for="group in filtered" :key="group.id" :title="group.dataset_root">
      <template #header-extra>
        <n-tag :type="group.compatible ? 'success' : 'error'">{{ group.compatible ? "可比" : "冲突" }}</n-tag>
      </template>
      <n-data-table :columns="runColumns(group)" :data="group.runs" :bordered="false" />
    </n-card>
  </n-space>

  <n-modal v-model:show="showDetail" preset="card" style="width: min(960px, 92vw)" title="训练详情">
    <n-spin :show="detailLoading">
      <n-alert v-if="detail?.error" type="error" :title="detail.error" />
      <template v-else-if="detail">
        <n-descriptions bordered :column="2" size="small">
          <n-descriptions-item label="任务">{{ detail.run.task }}</n-descriptions-item>
          <n-descriptions-item label="状态">{{ detail.run.status }}</n-descriptions-item>
          <n-descriptions-item label="参数量">{{ detail.run.params }}</n-descriptions-item>
          <n-descriptions-item label="数据集">{{ detail.run.dataset_root }}</n-descriptions-item>
          <n-descriptions-item label="Git" :span="2">{{ detail.run.git?.short_commit }} / {{ detail.run.git?.branch }}</n-descriptions-item>
          <n-descriptions-item label="包版本" :span="2">{{ JSON.stringify(detail.run.packages) }}</n-descriptions-item>
        </n-descriptions>
        <n-space v-if="detail.files?.length" style="margin-top: 16px">
          <n-image
            v-for="file in detail.files.filter((f: FileInfo) => f.is_image)"
            :key="file.path"
            width="120" height="84" object-fit="cover" :src="file.url" :preview-src="file.url"
          />
        </n-space>
      </template>
    </n-spin>
  </n-modal>
</template>
