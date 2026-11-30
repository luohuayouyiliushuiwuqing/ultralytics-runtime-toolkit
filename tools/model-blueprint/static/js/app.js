
const svg = $('#svg');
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
  if (i === nodes.length - 1) return;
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
window.addEventListener('pointerup', () => {
  if (nodeDrag && nodeDrag.moved) {
    status('已移动节点 #' + nodeDrag.i + '（双击复位）');
    lastTap = { i: -1, t: 0 };
  }
  nodeDrag = null;
  $('#canvas').classList.remove('drag');
});
function fit(overview) {
  const p = layout();
  const w = Math.max(...p.map((q) => q.x)) + W + 80, h = Math.max(...p.map((q) => q.y)) + H + 40;
  const r = svg.getBoundingClientRect();
  const rw = r.width || 900, rh = r.height || 640;
  const k = Math.min(1.15, Math.min((rw - 20) / w, (rh - 20) / h));
  view.k = overview ? Math.max(0.12, k) : Math.max(0.8, k);
  view.x = 12; view.y = 12;
  draw();
}
$('#fit').onclick = () => fit(true);
$('#zoomin').onclick = () => { view.k = Math.min(2.2, view.k * 1.2); draw(); };
$('#zoomout').onclick = () => { view.k = Math.max(0.18, view.k / 1.2); draw(); };
$('#export').onclick = download;
$('#copy').onclick = copyYAML;
$('#undo').onclick = undo;
$('#reset').onclick = () => { push(); nodes = DATA.nodes.map((n) => ({ ...n, from: n.from.slice(), args: n.args.slice() })); stale = false; select(-1); status('已还原'); if (ONLINE) invalidate(); };
window.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); download(); }
});

$('#fname').textContent = DATA.source.name;
$('#mode').value = mode;
$('#mode').addEventListener('change', (e) => {
  mode = e.target.value;
  try { localStorage.setItem('bp.view', mode); } catch (err) {}
  expansions = {};
  if (sel >= 0) select(sel); else draw();
  fit(true);
});
$('#act').innerHTML = (ACTS.includes(act) ? ACTS : [act, ...ACTS]).map((a) => `<option>${a}</option>`).join('');
$('#act').value = act;
$('#act').addEventListener('change', (e) => { act = e.target.value; chips(); invalidate(); });
function chips() { $('#chips').textContent = `nc=${ncVal == null ? '?' : ncVal} · ${act} · ${nodes.length} layers · ${DATA.params_total.toLocaleString()} params`; }
if (ONLINE) {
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
chips();
draw();
select(-1);
fit(false);
