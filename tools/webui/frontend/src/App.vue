<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from "vue";
import { getJSON } from "./api";
import Overview from "./views/Overview.vue";
import Model from "./views/Model.vue";
import Training from "./views/Training.vue";
import Validation from "./views/Validation.vue";
import Export from "./views/Export.vue";
import Data from "./views/Data.vue";
import Users from "./views/Users.vue";

interface SessionUser {
  username: string;
  role: string;
  root: string;
}

const tab = ref("overview");
const user = ref<SessionUser | null>(null);
const authReady = ref(false);
const loginName = ref("");
const loginPassword = ref("");
const loginError = ref("");
const loggingIn = ref(false);

async function checkAuth() {
  try {
    user.value = (await getJSON<{ user: SessionUser }>("/api/auth/me")).user;
  } catch {
    user.value = null;
  } finally {
    authReady.value = true;
  }
}

async function login() {
  loginError.value = "";
  loggingIn.value = true;
  try {
    const response = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username: loginName.value, password: loginPassword.value }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "登录失败");
    user.value = data.user;
    loginPassword.value = "";
    tab.value = "overview";
  } catch (err) {
    loginError.value = String(err);
  } finally {
    loggingIn.value = false;
  }
}

async function logout() {
  try {
    await fetch("/api/auth/logout", { method: "POST" });
  } catch {
    /* ignore */
  }
  user.value = null;
  tab.value = "overview";
}

function onUnauthorized() {
  user.value = null;
}

onMounted(() => {
  window.addEventListener("webui:unauthorized", onUnauthorized);
  void checkAuth();
});

onBeforeUnmount(() => {
  window.removeEventListener("webui:unauthorized", onUnauthorized);
});
</script>

<template>
  <n-config-provider :theme-overrides="{ common: { primaryColor: '#4da3ff' } }">
    <n-layout style="min-height: 100vh">
      <n-layout content-style="padding: 0 24px 24px">
        <div v-if="!authReady" style="display: grid; place-items: center; min-height: 70vh">
          <n-spin size="large" />
        </div>

        <div v-else-if="!user" style="display: grid; place-items: center; min-height: 80vh">
          <n-card title="Toolkit UI 登录" style="width: min(420px, 100%)">
            <n-space vertical size="large">
              <n-alert v-if="loginError" type="error" :title="loginError" />
              <n-form-item label="用户名" style="margin: 0">
                <n-input v-model:value="loginName" autocomplete="username" @keyup.enter="login" />
              </n-form-item>
              <n-form-item label="密码" style="margin: 0">
                <n-input
                  v-model:value="loginPassword"
                  type="password"
                  show-password-on="click"
                  autocomplete="current-password"
                  @keyup.enter="login"
                />
              </n-form-item>
              <n-button type="primary" block :loading="loggingIn" @click="login">登录</n-button>
              <n-text depth="3" style="font-size: 12px">
                账户由管理员创建；用户目录相互隔离。
              </n-text>
            </n-space>
          </n-card>
        </div>

        <template v-else>
          <div style="display: flex; align-items: center; gap: 12px; padding: 18px 0 10px">
            <span style="font-size: 20px; font-weight: 800; white-space: nowrap">
              Toolkit<span style="color: #4da3ff">UI</span>
            </span>
            <n-tag size="small" :type="user.role === 'admin' ? 'warning' : 'default'">{{ user.role }}</n-tag>
            <n-text depth="3" style="font-size: 12px; overflow: hidden; text-overflow: ellipsis">
              {{ user.username }} · {{ user.root }}
            </n-text>
            <span style="flex: 1"></span>
            <n-button quaternary size="small" @click="logout">退出登录</n-button>
          </div>
          <n-tabs v-model:value="tab" type="line" animated>
            <n-tab-pane name="overview" tab="总览"><Overview /></n-tab-pane>
            <n-tab-pane name="model" tab="模型"><Model /></n-tab-pane>
            <n-tab-pane name="training" tab="训练"><Training /></n-tab-pane>
            <n-tab-pane name="validation" tab="验证"><Validation /></n-tab-pane>
            <n-tab-pane name="export" tab="导出"><Export /></n-tab-pane>
            <n-tab-pane name="data" tab="数据"><Data /></n-tab-pane>
            <n-tab-pane v-if="user.role === 'admin'" name="users" tab="用户"><Users /></n-tab-pane>
          </n-tabs>
        </template>
      </n-layout>
    </n-layout>
  </n-config-provider>
</template>
