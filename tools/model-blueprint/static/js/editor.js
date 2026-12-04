
function select(i) {
  if (IS_ONNX) return selectOnnx(i);
  sel = i;
  draw();
  const box = $('#insp');
  if (i < 0) { box.innerHTML = '<div id="empty">点击左侧节点</div>'; return; }
  const n = nodes[i];
  const opts = MODS.map((m) => `<option value="${m}">${m}</option>`).join('');
  const consumers = edges().filter((e) => e[0] === i).map((e) => e[1]);
  const ex = expansions[i];
  const exBlock = !ONLINE ? '' : `
    <div class="row" style="margin-top:10px"><label>内部结构</label>
      <button id="expand">${ex ? '收起' : '展开'}</button></div>
    ${ex ? `<div id="tree">${ex.rows.map((r) => `<div class="tnode" style="padding-left:${r.depth * 9}px"><span>${r.act ? r.type + ' · ' + r.act : r.type}</span><i>${r.params.toLocaleString()} · ${r.shape ? fmtShape(r.shape) : '—'}</i></div>`).join('')}</div>` : ''}`;
  const inShapes = (n.inputs || []).map((s) => fmtShapeHWC(s) || fmtShape(s)).filter(Boolean);
  box.innerHTML = `
    <h4>#${i} · ${n.type}</h4>
    <div class="kv"><span>输入形状</span><b>${stale ? '需重新解析' : (inShapes.length ? inShapes.join('<br>') : '—')}</b></div>
    <div class="kv"><span>输出形状</span><b>${stale ? '需重新解析' : (fmtShapeHWC(n.shape) || fmtShape(n.shape))}</b></div>
    <div class="kv"><span>参数量</span><b>${n.params == null ? '—' : n.params.toLocaleString()}</b></div>
    <div class="kv"><span>阶段</span><b>${stageOf(n) || '—'}</b></div>
    <div class="kv"><span>所属段</span><b>${n.section}</b></div>
    <div class="kv"><span>被引用</span><b>${consumers.length ? consumers.join(', ') : '—'}</b></div>
    <div class="row" style="margin-top:10px"><label>from（输入层，逗号分隔；负数=相对）</label>
      <input id="f_from" value="${n.from.join(', ')}">
      <div class="hint" id="f_from_abs">绝对层号：${absFrom(n.from.join(', '), i)}</div></div>
    <div class="two">
      <div class="row"><label>repeat</label><input id="f_rep" value="${n.repeat}"></div>
      <div class="row"><label>module</label><input id="f_mod" list="mods" value="${n.module}"><datalist id="mods">${opts}</datalist></div>
    </div>
    <div class="row"><label>args（逗号分隔）</label><input id="f_args" value="${n.args.map((a) => JSON.stringify(a)).join(', ')}"></div>
    <div class="row"><label>行尾注释</label><input id="f_cmt" value="${(n.comment || '').replace(/"/g, '&quot;')}"></div>
    ${exBlock}
    <div class="btnrow">
      <button class="primary" id="apply">应用</button>
      <button id="ins">下方插入</button>
      <button id="del">删除</button>
      <button id="revert">本层还原</button>
    </div>`;
  $('#apply').onclick = applyFields;
  $('#ins').onclick = () => insertAfter(i);
  $('#del').onclick = () => removeNode(i);
  $('#f_from').addEventListener('input', (e) => {
    $('#f_from_abs').textContent = '绝对层号：' + absFrom(e.target.value, i);
  });
  $('#revert').onclick = () => {
    push();
    nodes[i] = { ...DATA.nodes[i], from: DATA.nodes[i].from.slice(), args: DATA.nodes[i].args.slice() };
    invalidate(); select(i);
  };
  if (ONLINE) { const b = $('#expand'); if (b) b.onclick = () => toggleExpand(i); }
}

function escHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}
function selectOnnx(i) {
  sel = i;
  draw();
  const box = $('#insp');
  if (i < 0) { box.innerHTML = '<div id="empty">点击左侧节点</div>'; return; }
  const n = nodes[i];
  const ins = (n.inputs || []).map((s) => fmtShapeHWC(s) || fmtShape(s)).filter(Boolean);
  const ops = n.ops || [];
  const shown = ops.slice(0, 60);
  box.innerHTML = `
    <h4>#${i} · ${escHtml(n.module)}</h4>
    <div class="kv"><span>算子数</span><b>${n.op_count || 0}</b></div>
    <div class="kv"><span>输入形状</span><b>${ins.length ? ins.join('<br>') : '—'}</b></div>
    <div class="kv"><span>输出形状</span><b>${fmtShapeHWC(n.shape) || fmtShape(n.shape)}</b></div>
    <div class="kv"><span>参数量</span><b>${n.params == null ? '—' : n.params.toLocaleString()}</b></div>
    <div class="kv"><span>from</span><b>${n.from.length ? n.from.join(', ') : '—'}</b></div>
    <div class="hint">ONNX 只读视图：按 /model.N 作用域聚合，形状来自 ONNX 形状推断（动态维显示 ?）。</div>
    <div class="row" style="margin-top:10px"><label>内部算子</label></div>
    <div id="tree">${shown.map((o) => `<div class="tnode"><span>${escHtml(o.type)}</span><i>${(o.params || 0).toLocaleString()} · ${o.shape ? fmtShape(o.shape) : '—'}</i></div>`).join('')}</div>
    ${ops.length > shown.length ? `<div class="hint">… 其余 ${ops.length - shown.length} 个算子未列出</div>` : ''}`;
}

function absFrom(text, i) {
  const raw = String(text || '').match(/-?\d+/g);
  if (!raw) return '—';
  return raw.map((s) => {
    const f = parseInt(s, 10), a = f < 0 ? i + f : f;
    return a >= 0 && a < nodes.length ? a : a === -1 ? 'img' : '?';
  }).join(', ');
}
function parseArgs(text) {
  if (!text.trim()) return [];
  return text.split(',').map((s) => {
    s = s.trim();
    if (s === 'true' || s === 'True') return true;
    if (s === 'false' || s === 'False') return false;
    if (s === 'null' || s === 'None') return null;
    if (/^-?\d+$/.test(s)) return parseInt(s, 10);
    if (/^-?\d*\.\d+$/.test(s)) return parseFloat(s);
    return s.replace(/^["']|["']$/g, '');
  });
}
function applyFields() {
  const from = $('#f_from').value.match(/-?\d+/g);
  const rep = parseInt($('#f_rep').value, 10);
  const mod = $('#f_mod').value.trim();
  if (!from || !from.length) return status('from 至少一个整数', true);
  if (!rep || rep < 1) return status('repeat 必须是 >=1 的整数', true);
  if (!mod) return status('module 不能为空', true);
  push();
  nodes[sel] = { ...nodes[sel], from: from.map(Number), repeat: rep, module: mod, args: parseArgs($('#f_args').value), comment: $('#f_cmt').value.trim() };
  invalidate();
  status(ONLINE ? '已应用，正在重算形状…' : '已应用（结构需导出后用 check 重新解析形状）');
  select(sel);
}
function insertAfter(i) {
  if (i === nodes.length - 1) return status('最后一层是输出头（Detect），不能在其后插入', true);
  push();
  const pos = i + 1;
  nodes.forEach((n) => { n.from = n.from.map((f) => (f >= pos ? f + 1 : f)); });
  nodes.splice(pos, 0, { i: pos, section: nodes[i].section, from: [-1], repeat: 1, module: 'Conv', args: [64, 3, 1], comment: '', lead: [], type: 'Conv', shape: null, params: null });
  renumber(); invalidate(); select(pos); status('已插入新层，请填写 module/args');
}
function removeNode(i) {
  if (i === nodes.length - 1) return status('不能删除输出头（Detect）；如要改头请直接编辑其 args', true);
  push();
  nodes.splice(i, 1);
  nodes.forEach((n) => { n.from = n.from.map((f) => (f > i ? f - 1 : f)); });
  renumber(); invalidate(); select(-1);
  status(`已删除节点 #${i}`);
}
function renumber() { nodes.forEach((n, k) => { n.i = k; }); }
function snapshot() { return JSON.stringify({ nodes, sel }); }
function push() { hist.push(snapshot()); future = []; if (hist.length > 60) hist.shift(); }
function restore(s) { const o = JSON.parse(s); nodes = o.nodes; sel = o.sel; invalidate(); draw(); select(sel); }
function undo() { if (!hist.length) return; future.push(snapshot()); restore(hist.pop()); }
function redo() { if (!future.length) return; hist.push(snapshot()); restore(future.pop()); }

function serVal(v) {
  if (typeof v === 'number' || typeof v === 'boolean' || v === null) return String(v === true ? 'True' : v === false ? 'False' : v === null ? 'None' : v);
  if (v === 'nc') return 'nc';
  return '"' + String(v).replace(/"/g, '\\"') + '"';
}
function nodeLine(n) {
  const from = n.from.length === 1 ? String(n.from[0]) : `[${n.from.join(', ')}]`;
  const line = `  - [${from}, ${n.repeat}, ${n.module}, [${n.args.map(serVal).join(', ')}]]`;
  return line + (n.comment ? ` # ${n.comment}` : '');
}
function headerText() {
  let h = DATA.header;
  const origAct = DATA.meta.activation || 'nn.SiLU()';
  if (act !== origAct) {
    const line = (m) => {
      const c = m.includes('#') ? ' ' + m.slice(m.indexOf('#')) : '';
      return 'activation: ' + act + c;
    };
    const re = /^activation:.*$/m;
    h = re.test(h) ? h.replace(re, line) : h.replace(/^(scales:|backbone:)/m, 'activation: ' + act + '\n$1');
  }
  if (ncTouched && ncVal != null) {
    const line = (m) => 'nc: ' + ncVal + (m.includes('#') ? ' ' + m.slice(m.indexOf('#')) : '');
    const re = /^nc:.*$/m;
    h = re.test(h) ? h.replace(re, line) : h.replace(/^(activation:|scales:|backbone:)/m, 'nc: ' + ncVal + '\n$1');
  }
  return h;
}
function toYAML() {
  let out = headerText();
  if (!out.endsWith('\n')) out += '\n';
  for (const sec of ['backbone', 'head']) {
    (DATA.section_lead[sec] || []).forEach((l) => { out += l + '\n'; });
    out += `${sec}:\n`;
    nodes.filter((n) => n.section === sec).forEach((n) => { (n.lead || []).forEach((l) => { out += l + '\n'; }); out += nodeLine(n) + '\n'; });
  }
  return out.replace(/\n+$/, '\n') + (DATA.trailer || '');
}
function status(msg, isErr) { const s = $('#status'); s.textContent = msg; s.className = isErr ? 'err' : ''; }
function download() {
  const blob = new Blob([toYAML()], { type: 'text/yaml' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = DATA.source.name.replace(/\.ya?ml$/i, '') + '.edited.yaml';
  a.click(); URL.revokeObjectURL(a.href);
  status('已导出 ' + a.download);
}
async function copyYAML() {
  const text = toYAML();
  try { await navigator.clipboard.writeText(text); status('YAML 已复制'); }
  catch (e) {
    const ta = document.createElement('textarea'); ta.value = text; document.body.appendChild(ta); ta.select();
    document.execCommand('copy'); ta.remove(); status('YAML 已复制');
  }
}

let seq = 0, timer = null;
function invalidate() {
  stale = true;
  expansions = {};
  if (!ONLINE) return;
  clearTimeout(timer);
  timer = setTimeout(recompute, 120);
}
async function recompute() {
  const my = ++seq;
  const busy = $('#busy');
  busy.style.display = '';
  try {
    const res = await fetch('/api/recompute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ yaml: toYAML(), name: DATA.source.name, imgsz }),
    });
    const j = await res.json();
    if (my !== seq) return;
    if (!j.ok) { stale = true; status('重算失败：' + shortErr(j.error), true); draw(); return; }
    j.layers.forEach((L, i) => {
      const n = nodes[i];
      if (!n) return;
      n.shape = L.shape; n.params = L.params; n.type = L.type; n.inputs = L.inputs || [];
    });
    DATA.params_total = j.params_total;
    DATA.activation_counts = j.activation_counts;
    stale = j.layers.length !== nodes.length;
    chips(); draw();
    if (sel >= 0) select(sel);
    status(`形状已重算 · ${j.params_total.toLocaleString()} params · ${fmtActs(j.activation_counts)}`);
  } catch (err) {
    if (my === seq) { stale = true; status('重算失败：' + shortErr(err), true); draw(); }
  } finally {
    if (my === seq) busy.style.display = 'none';
  }
}

function editedPath() {
  const dir = DATA.source.rel.replace(/[^/]+$/, '');
  return dir + DATA.source.name.replace(/\.ya?ml$/i, '') + '.edited.yaml';
}
async function postSave(filename, overwrite) {
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source: DATA.source.rel, yaml: toYAML(), filename, overwrite: !!overwrite }),
  });
  return res.json();
}
async function saveDefault() {
  try {
    const j = await postSave(editedPath(), true);
    if (!j.ok) return status('保存失败：' + shortErr(j.error), true);
    status(`已保存 ${j.path}${j.backup ? '（上一版备份为 ' + j.backup + '）' : ''}`);
  } catch (err) { status('保存失败：' + shortErr(err), true); }
}
async function saveAs() {
  const name = prompt('另存为（相对仓库根目录，.yaml）', editedPath());
  if (!name || !name.trim()) return;
  try {
    let j = await postSave(name.trim(), false);
    if (j.exists && confirm(`${j.path} 已存在，覆盖？（会先备份 .bak）`)) j = await postSave(name.trim(), true);
    if (!j.ok) return status(j.exists ? '未覆盖' : '保存失败：' + shortErr(j.error), true);
    status(`已保存 ${j.path}${j.backup ? '（备份 ' + j.backup + '）' : ''}`);
  } catch (err) { status('保存失败：' + shortErr(err), true); }
}
async function toggleExpand(i) {
  if (expansions[i]) { delete expansions[i]; draw(); select(i); return; }
  status('正在读取内部结构…');
  try {
    const res = await fetch('/api/expand', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ yaml: toYAML(), name: DATA.source.name, imgsz, index: i, depth: 3 }),
    });
    const j = await res.json();
    if (!j.ok) return status('展开失败：' + shortErr(j.error), true);
    expansions[i] = j;
    draw(); select(i);
    status(`#${i} ${j.type} · ${j.rows.length} 个子模块`);
  } catch (err) { status('展开失败：' + shortErr(err), true); }
}
