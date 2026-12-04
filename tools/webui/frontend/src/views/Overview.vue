<script setup lang="ts">
import { onMounted, ref } from "vue";
import { getJSON } from "../api";
import type { Overview } from "../types";

const data = ref<Overview | null>(null);
const error = ref("");
onMounted(async () => {
  try { data.value = await getJSON<Overview>("/api/overview"); }
  catch (e) { error.value = String(e); }
});
</script>

<template>
  <n-alert v-if="error" type="error" :title="error" />
  <n-grid cols="2 s:3 m:6" :x-gap="16" :y-gap="16" v-else>
    <n-grid-item><n-card><n-statistic label="模型" :value="data?.models ?? 0" /></n-card></n-grid-item>
    <n-grid-item><n-card><n-statistic label="训练 Run" :value="data?.runs ?? 0" /></n-card></n-grid-item>
    <n-grid-item><n-card><n-statistic label="数据集" :value="data?.groups ?? 0" /></n-card></n-grid-item>
    <n-grid-item><n-card><n-statistic label="导出产物" :value="data?.exports ?? 0" /></n-card></n-grid-item>
    <n-grid-item><n-card><n-statistic label="验证结果" :value="data?.val_results ?? 0" /></n-card></n-grid-item>
    <n-grid-item><n-card><n-statistic label="数据项" :value="data?.data ?? 0" /></n-card></n-grid-item>
  </n-grid>
</template>
