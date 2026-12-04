const state = {
  config: null,
  runs: [],
  groups: [],
  selected: new Set(),
  job: null,
  jobTimer: null,
  results: null,
};

const $ = (id) => document.getElementById(id);

async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function toast(message) {
  const box = $("toast");
  box.textContent = message;
  box.classList.add("show");
  clearTimeout(box._timer);
  box._timer = setTimeout(() => box.classList.remove("show"), 2200);
}

function setView(name) {
  document.querySelectorAll(".nav-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.view === name));
  document.querySelectorAll(".view").forEach((view) => view.classList.toggle("active", view.id === `${name}-view`));
}

function badge(status) {
  const value = status || "unknown";
  return `<span class="badge ${esc(value)}">${esc(value)}</span>`;
}

function fmt(value, digits = 4) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "-";
}

function metricValue(metrics, key) {
  return metrics && metrics[key] !== undefined ? metrics[key] : null;
}

async function init() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.dataset.view));
  });
  $("refresh-btn").addEventListener("click", loadRuns);
  $("root-select").addEventListener("change", loadRuns);
  $("run-search").addEventListener("input", renderGroups);
  $("only-ready").addEventListener("change", renderGroups);
  $("mode").addEventListener("change", () => {
    $("val-data-row").classList.toggle("hidden", $("mode").value !== "custom");
  });
  $("preflight-btn").addEventListener("click", preflight);
  $("start-btn").addEventListener("click", startJob);
  $("cancel-btn").addEventListener("click", cancelJob);
  $("load-results").addEventListener("click", () => loadResults($("results-out").value));
  $("run-dialog-close").addEventListener("click", () => $("run-dialog").close());
  try {
    state.config = await api("/api/config");
    $("root-select").innerHTML = state.config.roots
      .map((root) => `<option value="${esc(root)}">${esc(root)}</option>`)
      .join("");
    $("roots-info").textContent = `${state.config.roots.length} 个根目录`;
    await loadRuns();
  } catch (error) {
    $("runs-message").textContent = error.message;
    $("runs-message").className = "message error";
  }
}

async function loadRuns() {
  const root = $("root-select").value;
  $("runs-message").textContent = "扫描中...";
  $("runs-message").className = "message";
  try {
    const data = await api(`/api/runs?root=${encodeURIComponent(root)}`);
    state.runs = data.runs || [];
    state.groups = data.groups || [];
    state.selected.clear();
    $("runs-message").textContent = `${state.runs.length} 个 run，${state.groups.length} 个数据集分组`;
    renderGroups();
    updateSelection();
  } catch (error) {
    $("runs-message").textContent = error.message;
    $("runs-message").className = "message error";
  }
}

function visibleRuns(runs) {
  const query = $("run-search").value.trim().toLowerCase();
  const onlyReady = $("only-ready").checked;
  return runs.filter((run) => {
    if (onlyReady && !run.has_weights) return false;
    const haystack = [run.id, run.path, run.dataset_root, run.task, run.git?.short_commit]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return !query || haystack.includes(query);
  });
}

function runRow(run) {
  const checked = state.selected.has(run.path);
  const mAP = metricValue(run.train_metrics, "metrics/mAP50-95(B)")
    ?? metricValue(run.train_metrics, "metrics/mAP50-95(M)")
    ?? metricValue(run.train_metrics, "metrics/mAP50-95(P)");
  const sub = `${run.dataset_root || "no dataset"} · ${run.git?.short_commit || "no git"}`;
  return `
    <div class="run-row" data-run="${esc(run.path)}">
      <input type="checkbox" class="run-check" ${checked ? "checked" : ""} ${run.has_weights ? "" : "disabled"}>
      <div>
        <div class="run-name" title="${esc(run.id)}">${esc(run.id)}</div>
        <div class="run-sub" title="${esc(sub)}">${esc(sub)}</div>
      </div>
      <div class="run-sub">${esc(run.task)} · params ${esc(run.params ?? "-")}</div>
      <div class="run-metric">train mAP50-95 ${mAP === null ? "-" : fmt(mAP)}</div>
      <div class="run-sub">${run.val_profiles?.length ? `val: ${esc(run.val_profiles.join(", "))}` : "no val"} · ${run.export_files?.length || 0} export</div>
      <div class="run-actions">
        <button class="link-btn" data-detail="${esc(run.path)}">详情</button>
      </div>
    </div>`;
}

function renderGroups() {
  const container = $("groups");
  if (!state.groups.length) {
    container.innerHTML = "";
    return;
  }
  container.innerHTML = state.groups
    .map((group) => {
      const runs = visibleRuns(group.runs);
      if (!runs.length) return "";
      const issue = group.issues?.length ? `<span class="issue">${esc(group.issues.join("；"))}</span>` : "";
      return `
        <article class="group">
          <div class="group-head">
            <div>
              <div class="group-title">${esc(group.dataset_root)}</div>
              <div class="group-meta">${esc(group.task)} · ${group.runs.length} models · fingerprint ${esc((group.split_fingerprint || "-").slice(0, 12))}</div>
            </div>
            <div>${group.compatible ? badge("ok") : badge("failed")} ${issue}</div>
          </div>
          ${runs.map(runRow).join("")}
        </article>`;
    })
    .join("");
  container.querySelectorAll(".run-check").forEach((checkbox) => {
    checkbox.addEventListener("change", () => {
      const path = checkbox.closest(".run-row").dataset.run;
      if (checkbox.checked) state.selected.add(path);
      else state.selected.delete(path);
      updateSelection();
    });
  });
  container.querySelectorAll("[data-detail]").forEach((button) => {
    button.addEventListener("click", () => showRunDetail(button.dataset.detail));
  });
}

function selectedRuns() {
  return state.runs.filter((run) => state.selected.has(run.path));
}

function updateSelection() {
  const runs = selectedRuns();
  $("selected-pill").textContent = `已选 ${runs.length}`;
  $("selection-list").innerHTML = runs.length
    ? runs.map((run) => `<div class="selection-item"><span>${esc(run.id)}</span><span class="muted">${esc(run.dataset_root || "")}</span></div>`).join("")
    : `<div class="muted">在上方 Runs 中勾选模型</div>`;
  if (runs.length && !$("out").value.trim()) $("out").value = defaultOut(runs[0]);
  renderGroups();
}

function defaultOut(run) {
  const parent = run.path.split("/").slice(0, -1).join("/") || ".";
  const stamp = new Date().toISOString().slice(0, 19).replaceAll(/[-:T]/g, "").slice(0, 14);
  return `${parent}/val-comparisons/ui-${stamp}`;
}

function showRunDetail(path) {
  const run = state.runs.find((item) => item.path === path);
  if (!run) return;
  $("run-dialog-title").textContent = run.id;
  $("run-dialog-body").textContent = JSON.stringify(
    {
      path: run.path,
      task: run.task,
      status: run.status,
      times: { started_at: run.started_at, finished_at: run.finished_at, duration_seconds: run.duration_seconds },
      dataset: { root: run.dataset_root, yaml: run.dataset_yaml, sha256: run.dataset_sha, split_fingerprint: run.split_fingerprint },
      model: { params: run.params, act: run.act, best_sha256: run.best_sha256, weights: run.weights_path },
      git: run.git,
      packages: run.packages,
      val_profiles: run.val_profiles,
      export_files: run.export_files,
      tags: run.tags,
    },
    null,
    2
  );
  $("run-dialog").showModal();
}

function parseImgsz(value) {
  const text = String(value || "").trim();
  if (!text) return 640;
  if (text.includes(",")) return text.split(",").map((item) => Number(item.trim())).filter(Number.isFinite);
  const number = Number(text);
  return Number.isFinite(number) ? number : text;
}

function valPayload() {
  const runs = selectedRuns().map((run) => run.path);
  if (!runs.length) throw new Error("请先选择 run");
  const mode = $("mode").value;
  const payload = {
    runs,
    mode,
    split: $("split").value,
    profile: $("profile").value.trim(),
    out: $("out").value.trim(),
    val: {
      imgsz: parseImgsz($("imgsz").value),
      batch: Number($("batch").value || 1),
      device: $("device").value.trim() || "0",
      workers: Number($("workers").value || 0),
      conf: Number($("conf").value || 0.001),
      iou: Number($("iou").value || 0.7),
    },
  };
  if (mode === "custom") payload.val_data = $("val-data").value.trim();
  return payload;
}

function showJobLog(text) {
  $("job-log").textContent = text;
  $("job-log").scrollTop = $("job-log").scrollHeight;
}

async function preflight() {
  const button = $("preflight-btn");
  button.disabled = true;
  $("job-status").textContent = "预检中";
  $("job-status").className = "badge running";
  $("job-log").textContent = "正在校验 run、数据分组、输出冲突...";
  try {
    const result = await api("/api/val/preflight", { method: "POST", body: JSON.stringify(valPayload()) });
    const text = [result.stdout, result.stderr].filter(Boolean).join("\n");
    showJobLog(text || JSON.stringify(result.config, null, 2));
    $("job-status").textContent = result.ok ? "预检通过" : "预检失败";
    $("job-status").className = `badge ${result.ok ? "ok" : "failed"}`;
  } catch (error) {
    showJobLog(error.message);
    $("job-status").textContent = "预检失败";
    $("job-status").className = "badge failed";
  } finally {
    button.disabled = false;
  }
}

async function startJob() {
  if (state.job && ["queued", "running"].includes(state.job.status)) {
    toast("已有验证任务在运行");
    return;
  }
  const button = $("start-btn");
  button.disabled = true;
  try {
    const job = await api("/api/val/jobs", { method: "POST", body: JSON.stringify(valPayload()) });
    state.job = job;
    $("job-panel").classList.remove("hidden");
    $("cancel-btn").classList.remove("hidden");
    $("job-status").textContent = job.status;
    $("job-status").className = `badge ${job.status}`;
    showJobLog(`job ${job.id}\nconfig: ${job.config}\n`);
    pollJob(job.id);
  } catch (error) {
    toast(error.message);
    showJobLog(error.message);
  } finally {
    button.disabled = false;
  }
}

async function pollJob(id) {
  clearInterval(state.jobTimer);
  state.jobTimer = setInterval(async () => {
    try {
      const job = await api(`/api/val/jobs/${id}`);
      state.job = job;
      $("job-status").textContent = job.status;
      $("job-status").className = `badge ${job.status}`;
      showJobLog((job.log || []).join("\n"));
      if (job.status === "completed" || job.status === "failed") {
        clearInterval(state.jobTimer);
        $("cancel-btn").classList.add("hidden");
        if (job.status === "completed") {
          toast("验证完成");
          $("results-out").value = job.out;
          await loadResults(job.out);
          setView("results");
        }
      }
    } catch (error) {
      clearInterval(state.jobTimer);
      showJobLog(error.message);
    }
  }, 1500);
}

async function cancelJob() {
  if (!state.job) return;
  try {
    await api(`/api/val/jobs/${state.job.id}/cancel`, { method: "POST", body: "{}" });
    toast("已请求取消");
  } catch (error) {
    toast(error.message);
  }
}

async function loadResults(out) {
  $("results-message").textContent = "加载中...";
  $("results-message").className = "message";
  try {
    const query = out ? `?out=${encodeURIComponent(out)}` : "";
    const data = await api(`/api/results${query}`);
    state.results = data;
    $("results-out").value = data.out || out || "";
    $("results-message").textContent = "";
    renderResults(data);
  } catch (error) {
    $("results-message").textContent = error.message;
    $("results-message").className = "message error";
    $("results-groups").innerHTML = "";
    $("results-status").innerHTML = "";
  }
}

function fileCards(files) {
  if (!files?.length) return "";
  return `<div class="files">${files
    .map((file) => {
      if (file.is_image) {
        return `<a class="file-thumb" href="${esc(file.url)}" target="_blank" rel="noreferrer">
          <img src="${esc(file.url)}" alt="${esc(file.name)}">
          <span title="${esc(file.name)}">${esc(file.name)}</span>
        </a>`;
      }
      return `<a class="file-link" href="${esc(file.url)}" target="_blank" rel="noreferrer">${esc(file.name)}</a>`;
    })
    .join("")}</div>`;
}

function renderResults(data) {
  $("results-status").innerHTML = `
    ${badge(data.status)}
    <span class="muted">models ${data.models_ok ?? "-"}/${data.models_total ?? "-"} · mode ${esc(data.mode)} · profile ${esc(data.profile)}</span>`;
  if (!data.groups?.length) {
    $("results-groups").innerHTML = `<div class="message">没有分组结果</div>`;
    return;
  }
  $("results-groups").innerHTML = data.groups
    .map((group) => {
      const rows = group.models || [];
      const values = rows.map((row) => Number(row["mAP50-95"])).filter(Number.isFinite);
      const max = Math.max(...values, 0.0001);
      const bars = rows
        .map((row) => {
          const value = Number(row["mAP50-95"]);
          const width = Number.isFinite(value) ? Math.max(2, (value / max) * 100) : 0;
          return `<div class="bar-row"><span class="run-sub">${esc(row.model)}</span><div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div><span>${Number.isFinite(value) ? fmt(value) : "-"}</span></div>`;
        })
        .join("");
      const comparison = (group.comparison_files || [])
        .map((file) => `<a class="file-link" href="${esc(file.url)}" target="_blank" rel="noreferrer">${esc(file.name)}</a>`)
        .join("");
      const tableRows = rows
        .map(
          (row) => `<tr>
            <td>${esc(row.run)}</td>
            <td><strong>${esc(row.model)}</strong></td>
            <td>${badge(row.status)}</td>
            <td>${esc(row.params ?? "-")}</td>
            <td>${esc(row["mAP50-95"] ?? "-")}</td>
            <td>${esc(row["mAP50"] ?? "-")}</td>
            <td>${esc(row.precision ?? "-")}</td>
            <td>${esc(row.recall ?? "-")}</td>
            <td>${esc(row.infer_ms ?? "-")}</td>
            <td class="run-sub">${esc(row.error || "")}</td>
          </tr>`
        )
        .join("");
      const modelCards = rows
        .map((row) => `<div class="panel" style="margin:12px 16px"><h3>${esc(row.model)} ${badge(row.status)}</h3>${fileCards(row.files)}</div>`)
        .join("");
      return `<article class="group">
        <div class="group-head">
          <div>
            <div class="group-title">${esc(group.dataset)}</div>
            <div class="group-meta">${esc(group.data_config || "")}</div>
          </div>
          <div>${comparison}</div>
        </div>
        <div class="bars">${bars}</div>
        <div style="overflow:auto"><table class="result-table">
          <thead><tr><th>run</th><th>model</th><th>status</th><th>params</th><th>mAP50-95</th><th>mAP50</th><th>P</th><th>R</th><th>infer</th><th>error</th></tr></thead>
          <tbody>${tableRows}</tbody>
        </table></div>
        ${modelCards}
      </article>`;
    })
    .join("");
}

window.addEventListener("DOMContentLoaded", init);
