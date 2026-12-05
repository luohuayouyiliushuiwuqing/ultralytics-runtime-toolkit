<script setup lang="ts">
import { onMounted, ref } from "vue";
import { getJSON } from "../api";

interface UserRow {
  username: string;
  role: string;
  disabled: number;
  created_at: string;
  last_login: string | null;
}

const users = ref<UserRow[]>([]);
const error = ref("");
const message = ref("");
const form = ref({ username: "", password: "", role: "user" });

async function load() {
  error.value = "";
  try {
    users.value = (await getJSON<{ users: UserRow[] }>("/api/auth/users")).users;
  } catch (e) {
    error.value = String(e);
  }
}

async function createUser() {
  error.value = "";
  message.value = "";
  try {
    await getJSON("/api/auth/users", {
      method: "POST",
      body: JSON.stringify(form.value),
    });
    message.value = "用户已创建";
    form.value = { username: "", password: "", role: "user" };
    await load();
  } catch (e) {
    error.value = String(e);
  }
}

async function resetPassword(username: string) {
  const password = prompt("输入新密码（至少 8 位）");
  if (!password) return;
  try {
    await getJSON("/api/auth/users/" + encodeURIComponent(username) + "/password", {
      method: "POST",
      body: JSON.stringify({ password }),
    });
    message.value = "已重置 " + username + " 的密码";
  } catch (e) {
    error.value = String(e);
  }
}

async function toggleDisabled(user: UserRow) {
  const action = user.disabled ? "启用" : "禁用";
  if (!confirm(action + "用户 " + user.username + "？")) return;
  try {
    await getJSON("/api/auth/users/" + encodeURIComponent(user.username) + "/disabled", {
      method: "POST",
      body: JSON.stringify({ disabled: !user.disabled }),
    });
    await load();
  } catch (e) {
    error.value = String(e);
  }
}

onMounted(load);
</script>

<template>
  <n-space vertical size="large">
    <n-alert v-if="error" type="error" :title="error" />
    <n-alert v-if="message" type="success" :title="message" />
    <n-card title="创建用户" size="small">
      <n-space align="end" style="flex-wrap: wrap">
        <n-form-item label="用户名" style="margin: 0">
          <n-input v-model:value="form.username" placeholder="alice" />
        </n-form-item>
        <n-form-item label="初始密码" style="margin: 0">
          <n-input v-model:value="form.password" type="password" placeholder="至少 8 位" />
        </n-form-item>
        <n-form-item label="角色" style="margin: 0">
          <n-select
            v-model:value="form.role"
            style="width: 120px"
            :options="[{ label: 'user', value: 'user' }, { label: 'admin', value: 'admin' }]"
          />
        </n-form-item>
        <n-button type="primary" @click="createUser">创建</n-button>
      </n-space>
    </n-card>
    <n-card title="用户列表" size="small">
      <n-space vertical size="small">
        <n-card v-for="user in users" :key="user.username" size="small" embedded>
          <n-space align="center" justify="space-between">
            <n-space align="center">
              <n-text strong>{{ user.username }}</n-text>
              <n-tag size="small" :type="user.role === 'admin' ? 'warning' : 'default'">{{ user.role }}</n-tag>
              <n-tag v-if="user.disabled" size="small" type="error">已禁用</n-tag>
              <n-text depth="3" style="font-size: 12px">
                创建 {{ user.created_at }} · 最近登录 {{ user.last_login || "—" }}
              </n-text>
            </n-space>
            <n-space>
              <n-button size="small" @click="resetPassword(user.username)">重置密码</n-button>
              <n-button size="small" @click="toggleDisabled(user)">
                {{ user.disabled ? "启用" : "禁用" }}
              </n-button>
            </n-space>
          </n-space>
        </n-card>
      </n-space>
    </n-card>
  </n-space>
</template>
