
const svg = $('#svg');
const tip = document.createElement('div');
tip.id = 'nodetip';
$('#canvas').appendChild(tip);
function tipRow(label, value) {
  const row = document.createElement('div');
  row.className = 'tip-row';
  const k = document.createElement('span');
  k.textContent = label;
  const v = document.createElement('b');
  v.textContent = value;
  row.append(k, v);
  tip.appendChild(row);
}
function hideNodeTip() { tip.style.display = 'none'; }
function showNodeTip(i) {
  const n = nodes[i], p = lastLayout && lastLayout.pos[i];
  if (!n || !p || nodeDrag || detailOn || expHeight(i)) return;
  tip.textContent = '';
  const head = document.createElement('div');
  head.className = 'tip-head';
  head.textContent = `#${i} · ${n.module}${n.type && n.type !== n.module ? ' · ' + n.type : ''}`;
  tip.appendChild(head);
  const ins = (n.inputs || []).map((s) => fmtShapeHWC(s) || fmtShape(s)).filter(Boolean);
  tipRow('输入', ins.length ? ins.join(' + ') : '—');
  tipRow('输出', fmtShapeHWC(n.shape) || fmtShape(n.shape));
  tipRow('参数量', n.params == null ? '—' : n.params.toLocaleString());
  const st = stageOf(n);
  if (st) tipRow('阶段', st);
  tipRow('from', `${n.from.join(', ')} → ${absFrom(n.from.join(', '), i)}`);
  if (n.args && n.args.length) tipRow('args', n.args.map(String).join(', '));
  tip.style.display = 'block';
  const rect = $('#canvas').getBoundingClientRect();
  const x = view.x + (p.x + W) * view.k + 10;
  const y = view.y + p.y * view.k;
  tip.style.left = Math.max(6, Math.min(x, rect.width - tip.offsetWidth - 6)) + 'px';
  tip.style.top = Math.max(6, Math.min(y, rect.height - tip.offsetHeight - 6)) + 'px';
}
let drag = null;
svg.addEventListener('wheel', (e) => {
  e.preventDefault();
  const r = svg.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const k2 = Math.min(2.2, Math.max(0.18, view.k * (e.deltaY < 0 ? 1.12 : 0.89)));
  view.x = mx - ((mx - view.x) * k2) / view.k;
  view.y = my - ((my - view.y) * k2) / view.k;
  view.k = k2;
  draw();
}, { passive: false });
svg.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y };
  $('#canvas').classList.add('drag');
});
window.addEventListener('pointermove', (e) => {
  if (!drag) return;
  view.x = drag.vx + (e.clientX - drag.x);
  view.y = drag.vy + (e.clientY - drag.y);
  draw();
});
window.addEventListener('pointerup', () => { drag = null; $('#canvas').classList.remove('drag'); });
svg.addEventListener('click', (e) => { if (e.target === svg) select(-1); });

let nodeDrag = null;
function startLinkDrag(e, i) {
  if (IS_ONNX || e.button !== 0) return;
  e.preventDefault();
  e.stopPropagation();
  hideNodeTip();
  const pt = svgPoint(e);
  linkDrag = { from: i, x: pt.x, y: pt.y };
  draw();
}
function connectLayers(from, target) {
  if (from === target) return status('不能连接到自身', true);
  if (from > target) return status('只能连接到后面的层（YAML from 不能引用未来层）', true);
  if (!nodes[target]) return;
  const node = nodes[target];
  const abs = node.from.map((f) => (f < 0 ? target + f : f));
  if (abs.includes(from)) return status('这两个层已经连接', true);
  push();
  if (node.from.length === 1 && abs[0] === -1 && target > 0) node.from = [];
  node.from.push(from);
  invalidate();
  select(target);
  status('已连接 #' + from + ' → #' + target);
}
function svgPoint(e) {
  const m = svg.getScreenCTM();
  if (!m) return { x: 0, y: 0 };
  const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
  return { x: (q.x - view.x) / view.k, y: (q.y - view.y) / view.k };
}
let lastTap = { i: -1, t: 0 };
function startNodeDrag(e, i) {
  if (e.button !== 0) return;
  e.stopPropagation();
  hideNodeTip();
  if (!IS_ONNX && i === nodes.length - 1) return;
  const now = performance.now();
  if (lastTap.i === i && now - lastTap.t < 350) {
    lastTap = { i: -1, t: 0 };
    resetNodePos(i);
    return;
  }
  lastTap = { i, t: now };
  const p = lastLayout.pos[i];
  if (!p) return;
  nodeDrag = { i, start: svgPoint(e), origin: { x: p.x, y: p.y }, moved: false };
}
function resetNodePos(i) {
  if (!nodes[i] || !nodes[i].pos) return;
  push();
  delete nodes[i].pos;
  draw();
  status('已复位节点 #' + i);
}
window.addEventListener('pointermove', (e) => {
  if (linkDrag) {
    const pt = svgPoint(e);
    linkDrag.x = pt.x;
    linkDrag.y = pt.y;
    draw();
    return;
  }
  if (!nodeDrag) return;
  const pt = svgPoint(e);
  const dx = pt.x - nodeDrag.start.x, dy = pt.y - nodeDrag.start.y;
  if (!nodeDrag.moved && Math.hypot(dx, dy) < 3) return;
  if (!nodeDrag.moved) {
    nodeDrag.moved = true;
    push();
    $('#canvas').classList.add('drag');
  }
  nodes[nodeDrag.i].pos = { x: Math.round(nodeDrag.origin.x + dx), y: Math.round(nodeDrag.origin.y + dy) };
  draw();
});
window.addEventListener('pointerup', (e) => {
  if (linkDrag) {
    const hit = document.elementFromPoint(e.clientX, e.clientY);
    const targetEl = hit && hit.closest ? hit.closest('[data-node]') : null;
    const target = targetEl ? Number(targetEl.dataset.node) : -1;
    const from = linkDrag.from;
    linkDrag = null;
    if (target >= 0) connectLayers(from, target);
    else draw();
    return;
  }
  if (nodeDrag && nodeDrag.moved) {
    status('已移动节点 #' + nodeDrag.i + '（双击复位）');
    lastTap = { i: -1, t: 0 };
  }
  nodeDrag = null;
  $('#canvas').classList.remove('drag');
});
function fit(overview) {
  const p = layout();
  const w = Math.max(...p.map((q) => q.x)) + W + 80, h = Math.max(...p.map((q) => q.y + (q.h || H))) + 40;
  const r = svg.getBoundingClientRect();
  const rw = r.width || 900, rh = r.height || 640;
  const k = Math.min(1.15, Math.min((rw - 20) / w, (rh - 20) / h));
  view.k = overview ? Math.max(0.12, k) : Math.max(IS_ONNX ? 0.65 : (detailOn ? 0.3 : 0.8), k);
  view.x = 12; view.y = 12;
  draw();
}
$('#fit').onclick = () => fit(true);
$('#zoomin').onclick = () => { view.k = Math.min(2.2, view.k * 1.2); draw(); };
$('#zoomout').onclick = () => { view.k = Math.max(0.18, view.k / 1.2); draw(); };
$('#export').onclick = download;
$('#copy').onclick = copyYAML;
$('#undo').onclick = undo;
$('#reset').onclick = () => { push(); nodes = DATA.nodes.map((n) => ({ ...n, from: n.from.slice(), args: n.args.slice(), origin: n.i })); stale = false; select(-1); status('已还原'); if (ONLINE) invalidate(); };
window.addEventListener('keydown', (e) => {
  if (IS_ONNX) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); download(); }
});

function hintText() {
  if (IS_ONNX) {
    return 'ONNX 只读 · 滚轮缩放 · 拖动空白平移 · 拖拽节点移动（双击复位） · 点击节点查看算子 · 右键菜单 · 按 /model.N 作用域聚合，形状来自 ONNX 推断';
  }
  return '滚轮缩放 · 拖动空白平移 · 拖拽节点移动（双击复位） · 从节点右侧圆点拖到目标节点即可连线 · 右键节点可插入模块/删头 · ' + (detailOn ? '节点框内显示详情' : '悬停节点看详情') + ' · 点击节点编辑';
}
$('#fname').textContent = DATA.source.name;
$('#fname').title = DATA.source.rel || DATA.source.name;
if (ONLINE && DATA.source.rel) {
  const sp = $('#srcpath');
  sp.style.display = '';
  sp.textContent = DATA.source.rel;
  sp.title = DATA.source.rel;
}
$('#hint').textContent = hintText();
$('#detail').checked = detailOn;
$('#detail').addEventListener('change', (e) => {
  applyScale(e.target.checked);
  try { localStorage.setItem('bp.detail', e.target.checked ? '1' : '0'); } catch (err) {}
  $('#hint').textContent = hintText();
  expansions = {};
  draw();
  fit(true);
});
$('#act').innerHTML = (ACTS.includes(act) ? ACTS : [act, ...ACTS]).map((a) => `<option>${a}</option>`).join('');
$('#act').value = act;
$('#act').addEventListener('change', (e) => { act = e.target.value; chips(); invalidate(); });
function chips() { $('#chips').textContent = IS_ONNX ? `ONNX · ${nodes.length} 组 · ${DATA.params_total.toLocaleString()} params` : `nc=${ncVal == null ? '?' : ncVal} · ${act} · ${nodes.length} layers · ${DATA.params_total.toLocaleString()} params`; }
async function importFile(file) {
  const name = file.name.toLowerCase();
  const ok = name.endsWith('.yaml') || name.endsWith('.yml') || name.endsWith('.onnx');
  if (!ok) return status('目前仅支持 .yaml / .yml / .onnx 文件', true);
  if (file.size > 256 * 1024 * 1024) return status('文件超过 256 MB', true);
  status(`正在导入 ${file.name}…`);
  try {
    const res = await fetch('/api/upload', { method: 'POST', headers: { 'X-Filename': encodeURIComponent(file.name) }, body: file });
    const j = await res.json();
    if (!j.ok) return status('导入失败：' + shortErr(j.error), true);
    location.href = '/edit?path=' + encodeURIComponent(j.path);
  } catch (err) {
    status('导入失败：' + shortErr(err), true);
  }
}
if (ONLINE) {
  $('#load').onclick = () => $('#pick').click();
  $('#pick').addEventListener('change', (e) => {
    const f = e.target.files[0];
    if (f) importFile(f);
    e.target.value = '';
  });
  const mask = $('#dropmask');
  const hasFiles = (e) => Array.from((e.dataTransfer && e.dataTransfer.types) || []).includes('Files');
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth += 1;
    mask.classList.add('show');
  });
  window.addEventListener('dragover', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  });
  window.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) mask.classList.remove('show');
  });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    mask.classList.remove('show');
    const f = e.dataTransfer.files[0];
    if (f) importFile(f);
  });
  $('#nc').value = ncVal == null ? '' : ncVal;
  $('#imgsz').value = imgsz;
  $('#nc').addEventListener('change', (e) => {
    const v = parseInt(e.target.value, 10);
    if (!Number.isFinite(v) || v < 1) { e.target.value = ncVal == null ? '' : ncVal; return status('nc 必须是 >=1 的整数', true); }
    ncVal = v; ncTouched = true; chips(); invalidate();
    status('nc=' + v + '，正在重算…');
  });
  $('#imgsz').addEventListener('change', (e) => {
    let v = parseInt(e.target.value, 10);
    if (!Number.isFinite(v)) { e.target.value = imgsz; return; }
    v = Math.min(2048, Math.max(32, Math.round(v / 32) * 32));
    imgsz = v; e.target.value = v; invalidate();
    status('imgsz=' + v + '，正在重算…');
  });
  $('#save').className = 'primary';
  $('#export').className = '';
  $('#save').onclick = saveDefault;
  $('#saveas').onclick = saveAs;
} else {
  document.querySelectorAll('.online').forEach((el) => el.remove());
}
if (IS_ONNX) {
  ['#nc', '#imgsz', '#act'].forEach((sel) => {
    const el = $(sel);
    if (el && el.closest('label')) el.closest('label').style.display = 'none';
  });
  ['#save', '#saveas', '#export', '#copy', '#reset', '#undo', '#addmod'].forEach((sel) => {
    const el = $(sel);
    if (el) el.style.display = 'none';
  });
}
const modsAll = $('#mods-all');
if (modsAll) {
  MODS.forEach((name) => {
    const option = document.createElement('option');
    option.value = name;
    modsAll.appendChild(option);
  });
}
$('#addmod').addEventListener('click', () => {
  const anchor = sel >= 0 ? sel : nodes.length - 1;
  const pos = sel >= 0 && sel < nodes.length - 1 ? 'after' : 'before_head';
  openAddModule(anchor, pos);
});
$('#add-close').addEventListener('click', closeAddModule);
$('#add-cancel').addEventListener('click', closeAddModule);
$('#add-ok').addEventListener('click', insertModuleFromDialog);
$('#adddlg').addEventListener('pointerdown', (e) => { if (e.target === $('#adddlg')) closeAddModule(); });
$('#add-mod').addEventListener('change', () => {
  const args = $('#add-args');
  args.value = defaultArgsText($('#add-mod').value.trim());
});
$('#add-pos').addEventListener('change', updateAddDefaults);
$('#add-sec').addEventListener('change', updateAddDefaults);
chips();
draw();
select(-1);
fit(false);
