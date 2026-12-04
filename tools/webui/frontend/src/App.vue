<script setup lang="ts">
import { ref } from "vue";
import Overview from "./views/Overview.vue";
import Model from "./views/Model.vue";
import Training from "./views/Training.vue";
import Validation from "./views/Validation.vue";
import Export from "./views/Export.vue";
import Data from "./views/Data.vue";

const tab = ref("overview");
</script>

<template>
  <n-config-provider :theme-overrides="{ common: { primaryColor: '#4da3ff' } }">
    <n-layout style="min-height: 100vh">
      <n-layout content-style="padding: 0 24px 24px">
        <n-tabs v-model:value="tab" type="line" animated>
          <template #prefix>
            <span style="font-size: 20px; font-weight: 800; margin-right: 16px; white-space: nowrap">
              Toolkit<span style="color: #4da3ff">UI</span>
            </span>
          </template>
          <n-tab-pane name="overview" tab="总览"><Overview /></n-tab-pane>
          <n-tab-pane name="model" tab="模型"><Model /></n-tab-pane>
          <n-tab-pane name="training" tab="训练"><Training /></n-tab-pane>
          <n-tab-pane name="validation" tab="验证"><Validation /></n-tab-pane>
          <n-tab-pane name="export" tab="导出"><Export /></n-tab-pane>
          <n-tab-pane name="data" tab="数据"><Data /></n-tab-pane>
        </n-tabs>
      </n-layout>
    </n-layout>
  </n-config-provider>
</template>
