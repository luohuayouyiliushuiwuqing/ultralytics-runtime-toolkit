<script setup lang="ts">
import { onMounted, ref } from "vue";
import { getJSON } from "../api";
import type { ModelInfo } from "../types";
import BlueprintEditor from "../blueprint/BlueprintEditor.vue";
import type { BPData } from "../blueprint/state";

const models = ref<ModelInfo[]>([]);
const error = ref("");
const loading = ref(false);
const current = ref<ModelInfo | null>(null);
const bpData = ref<BPData | null>(null);
const uploadError = ref("");
const fileInput = ref<HTMLInputElement | null>(null);

onMounted(async () => {
  try {
    models.value = (await getJSON<{ models: ModelInfo[] }>("/api/models")).models;
    const defaultModel = models.value.find((model) => model.source === "default");
    if (defaultModel) await open(defaultModel);
  } catch (e) {
    error.value = String(e);
  }
});

async function open(row: ModelInfo) {
  loading.value = true;
  error.value = "";
  bpData.value = null;
  current.value = row;
  try {
    const data = await getJSON<any>(
      `/api/model/collect?path=${encodeURIComponent(row.path)}&imgsz=640`,
    );
    if (!data.ok) throw new Error(data.error || "解析失败");
    // normalize: kind from file type, online mode on, source rel/path for save
    const payload: BPData = {
      ...data,
      kind: row.kind === "onnx" ? "onnx" : "yaml",
      online: true,
      source: { ...(data.source || {}), name: data.source?.name || row.name, rel: row.path, path: row.path },
      meta: { nc: null, activation: "", imgsz: 640, ...(data.meta || {}) },
    };
    bpData.value = payload;
  } catch (e) {
    error.value = String(e);
  } finally {
    loading.value = false;
  }
}

async function upload(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  try {
    const response = await fetch("/api/model/upload", {
      method: "POST",
      headers: { "X-Filename": encodeURIComponent(file.name) },
      body: file,
    });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.detail || "上传失败");
    models.value = (await getJSON<{ models: ModelInfo[] }>("/api/models")).models;
    uploadError.value = "";
    // open the uploaded model right away
    const uploaded = models.value.find((m) => m.path === data.path);
    if (uploaded) await open(uploaded);
  } catch (e) {
    uploadError.value = String(e);
  }
}

function closeEditor() {
  bpData.value = null;
  current.value = null;
}
</script>

<template>
  <n-space vertical size="large">
    <n-alert v-if="error" type="error" :title="error" />

    <!-- 编辑器模式：打开模型后隐藏文件列表，主体占满 -->
    <template v-if="bpData">
      <n-space align="center">
        <n-button quaternary @click="closeEditor">← 返回列表</n-button>
        <n-text depth="3">{{ current?.name }}</n-text>
        <n-button quaternary size="small" @click="fileInput?.click()">上传模型</n-button>
        <n-alert v-if="uploadError" type="error" :title="uploadError" style="margin: 0" />
      </n-space>
      <input ref="fileInput" type="file" accept=".yaml,.yml,.onnx" style="display: none" @change="upload" />
      <n-spin :show="loading">
        <BlueprintEditor :data="bpData" />
      </n-spin>
    </template>

    <!-- 列表模式 -->
    <n-grid v-else cols="1 m:4" :x-gap="16" :y-gap="16">
      <n-grid-item>
        <n-card title="默认 / 已导入" size="small">
          <n-space vertical size="small">
            <n-button @click="fileInput?.click()">上传模型</n-button>
            <input
              ref="fileInput"
              type="file"
              accept=".yaml,.yml,.onnx"
              style="display: none"
              @change="upload"
            />
            <n-alert v-if="uploadError" type="error" :title="uploadError" />
            <n-scrollbar style="max-height: 640px">
              <n-space vertical :size="6">
                <n-button
                  v-for="model in models"
                  :key="model.path"
                  quaternary
                  block
                  :type="current?.path === model.path ? 'primary' : 'default'"
                  style="justify-content: flex-start"
                  @click="open(model)"
                >
                  <n-space :size="6" align="center" style="flex-wrap: nowrap">
                    <span style="flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis">
                      {{ model.name }}
                    </span>
                    <n-tag v-if="model.source === 'default'" size="tiny" type="info">默认</n-tag>
                    <n-tag size="tiny">{{ model.kind }}</n-tag>
                  </n-space>
                </n-button>
              </n-space>
            </n-scrollbar>
          </n-space>
        </n-card>
      </n-grid-item>
      <n-grid-item :span="3">
        <n-spin :show="loading">
          <n-empty description="选择一个模型文件" />
        </n-spin>
      </n-grid-item>
    </n-grid>
  </n-space>
</template>
