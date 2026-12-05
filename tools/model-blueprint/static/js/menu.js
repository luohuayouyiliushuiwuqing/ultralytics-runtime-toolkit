
const ctxmenu = document.createElement('div');
ctxmenu.id = 'ctxmenu';
document.body.appendChild(ctxmenu);
let ctxOpen = false;
function hideCtxMenu() {
  if (!ctxOpen) return;
  ctxOpen = false;
  ctxmenu.style.display = 'none';
  ctxmenu.textContent = '';
}
function ctxButton(label, hint, run, disabled) {
  const b = document.createElement('button');
  b.type = 'button';
  b.disabled = !!disabled;
  const s = document.createElement('span');
  s.textContent = label;
  b.appendChild(s);
  if (hint) {
    const k = document.createElement('span');
    k.className = 'k';
    k.textContent = hint;
    b.appendChild(k);
  }
  b.addEventListener('click', (e) => { e.stopPropagation(); hideCtxMenu(); run(); });
  return b;
}
function showCtxMenu(x, y, title, items) {
  ctxmenu.textContent = '';
  if (title) {
    const h = document.createElement('div');
    h.className = 'ctx-title';
    h.textContent = title;
    ctxmenu.appendChild(h);
  }
  items.forEach((it) => ctxmenu.appendChild(ctxButton(it.label, it.hint, it.run, it.disabled)));
  ctxmenu.style.display = 'block';
  ctxOpen = true;
  const r = ctxmenu.getBoundingClientRect();
  ctxmenu.style.left = Math.max(6, Math.min(x, window.innerWidth - r.width - 8)) + 'px';
  ctxmenu.style.top = Math.max(6, Math.min(y, window.innerHeight - r.height - 8)) + 'px';
}
function openNodeMenu(e, i) {
  if (!nodes[i]) return;
  e.preventDefault();
  e.stopPropagation();
  hideNodeTip();
  select(i);
  if (IS_ONNX) {
    showCtxMenu(e.clientX, e.clientY, `#${i} · ${nodes[i].module}`, [
      { label: '查看节点', run: () => select(i) },
      { label: '复位节点位置', disabled: !nodes[i].pos, run: () => resetNodePos(i) },
    ]);
    return;
  }
  const last = i === nodes.length - 1;
  const items = [
    { label: '编辑节点', run: () => select(i) },
    { label: last ? '输出头前插入模块…' : '插入模块…', run: () => openAddModule(i, last ? 'before_head' : 'after') },
    { label: '快速插入 Conv', disabled: last, run: () => insertAfter(i) },
    { label: '删除该层', disabled: last, run: () => removeNode(i) },
    { label: '复位节点位置', disabled: !nodes[i].pos, run: () => resetNodePos(i) },
  ];
  if (last) items.push({ label: '删除整个输出头…', run: () => removeOutputHead(last) });
  if (last && !isHeadModule(nodes[last].module)) items.push({ label: '追加输出头…', run: () => openAddModule(last, 'end', 'head', 'Detect') });
  if (ONLINE) items.push({ label: expansions[i] ? '收起内部结构' : '展开内部结构', run: () => toggleExpand(i) });
  showCtxMenu(e.clientX, e.clientY, `#${i} · ${nodes[i].module}`, items);
}
function openDetectMenu(e, anchor, label) {
  e.preventDefault();
  e.stopPropagation();
  hideNodeTip();
  const last = nodes.length - 1;
  select(last);
  const count = inputs(nodes[last], last).length;
  const items = [
    { label: '编辑输出头', run: () => select(last) },
    { label: '添加检测尺度', run: () => { select(last); setTimeout(() => { const el = $('#head_pick'); if (el) el.focus(); }, 0); } },
    { label: `删除 ${label} 头`, disabled: count <= 1, run: () => removeHeadScale(anchor, label) },
    { label: '删除整个输出头…', run: () => removeOutputHead(last) },
  ];
  if (ONLINE) items.push({ label: expansions[last] ? '收起内部结构' : '展开内部结构', run: () => toggleExpand(last) });
  showCtxMenu(e.clientX, e.clientY, `${nodes[last].module} · ${label}`, items);
}
function removeHeadScale(anchor, label) {
  const last = nodes.length - 1;
  const head = nodes[last];
  if (inputs(head, last).length <= 1) return status('至少保留一个检测尺度', true);
  push();
  head.from = head.from.filter((f) => (f < 0 ? last + f : f) !== anchor);
  invalidate(); select(last);
  status(`已删除 ${label} 头（输入节点 #${anchor}）`);
}
document.addEventListener('pointerdown', (e) => {
  if (ctxOpen && !ctxmenu.contains(e.target)) hideCtxMenu();
}, true);
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hideCtxMenu(); });
window.addEventListener('blur', hideCtxMenu);
window.addEventListener('resize', hideCtxMenu);
$('#svg').addEventListener('wheel', hideCtxMenu, { passive: true });
$('#canvas').addEventListener('contextmenu', (e) => {
  if (e.defaultPrevented) return;
  e.preventDefault();
  hideNodeTip();
  select(-1);
  showCtxMenu(e.clientX, e.clientY, '画布', [
    { label: '插入模块…', disabled: IS_ONNX, run: () => openAddModule(sel >= 0 ? sel : nodes.length - 1, sel >= 0 ? 'after' : 'before_head') },
    { label: '追加输出头…', disabled: IS_ONNX || !nodes.length || isHeadModule(nodes[nodes.length - 1].module), run: () => openAddModule(nodes.length - 1, 'end', 'head', 'Detect') },
    { label: '适应窗口', run: () => fit(true) },
    { label: '重置视图', run: () => fit(false) },
    { label: '取消选择', run: () => select(-1) },
  ]);
});
