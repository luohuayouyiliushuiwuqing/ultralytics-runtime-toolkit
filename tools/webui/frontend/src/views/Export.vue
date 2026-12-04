<script setup lang="ts">
import { h, onMounted, ref } from "vue";
import { NButton } from "naive-ui";
import { getJSON } from "../api";
import type { ExportInfo } from "../types";

const rows = ref<ExportInfo[]>([]);
const error = ref("");
const detail = ref<any>(null);
const showDetail = ref(false);

onMounted(async () => {
  try { rows.value = (await getJSON<{ exports: ExportInfo[] }>("/api/exports")).exports; }
  catch (e) { error.value = String(e); }
});

async function openDetail(row: ExportInfo) {
  detail.value = await getJSON<any>(`/api/export/detail?meta=${encodeURIComponent(row.meta_path)}`);
  showDetail.value = true;
}

const columns = [
  { title: "Run", key: "run" },
  { title: "格式", key: "format", width: 100 },
  { title: "状态", key: "status", width: 110 },
  { title: "产物", key: "artifact_name", ellipsis: true },
  { title: "SHA256", key: "sha256", width: 120 },
  { title: "操作", key: "action", width: 100, render: (row: ExportInfo) =>
    h(NButton, { size: "small", onClick: () => openDetail(row) }, { default: () => "详情" }) }
];
</script>

<template>
  <n-alert v-if="error" type="error" :title="error" />
  <n-data-table v-else :columns="columns" :data="rows" :pagination="{ pageSize: 15 }" />
  <n-modal v-model:show="showDetail" preset="card" style="width: min(760px, 92vw)" title="导出详情">
    <pre style="white-space: pre-wrap">{{ JSON.stringify(detail, null, 2) }}</pre>
  </n-modal>
</template>
