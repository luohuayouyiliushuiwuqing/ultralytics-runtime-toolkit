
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
  const last = i === nodes.length - 1;
  const items = [
    { label: '编辑节点', run: () => select(i) },
    { label: '下方插入一层', disabled: last, run: () => insertAfter(i) },
    { label: '删除该层', disabled: last, run: () => removeNode(i) },
    { label: '复位节点位置', disabled: !nodes[i].pos, run: () => resetNodePos(i) },
  ];
  if (ONLINE) items.push({ label: expansions[i] ? '收起内部结构' : '展开内部结构', run: () => toggleExpand(i) });
  showCtxMenu(e.clientX, e.clientY, `#${i} · ${nodes[i].module}`, items);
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
    { label: '适应窗口', run: () => fit(true) },
    { label: '重置视图', run: () => fit(false) },
    { label: '取消选择', run: () => select(-1) },
  ]);
});
