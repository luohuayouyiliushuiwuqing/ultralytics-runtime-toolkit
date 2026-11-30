function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) {
    const v = attrs[k];
    if ((k === 'fill' || k === 'stroke') && typeof v === 'string' && v.startsWith('var(')) e.style[k] = v;
    else e.setAttribute(k, v);
  }
  if (parent) parent.appendChild(e);
  return e;
}
function trunc(s, n) { s = String(s); return s.length > n ? s.slice(0, n - 1) + '…' : s; }
function editable(n) { return JSON.stringify({ from: n.from, repeat: n.repeat, module: n.module, args: n.args, comment: n.comment }); }
function isEdited(n, i) { const o = DATA.nodes[i]; return !o || editable(n) !== editable(o); }
function fmtActs(c) { return Object.entries(c || {}).map(([k, v]) => k + ':' + v).join('/'); }
function shortErr(s) { return String(s).split('\n').filter(Boolean).slice(-2).join(' ').slice(0, 280); }
function fmtShape(s) { return s ? s.slice(1).join('×') : '—'; }
function fmtShapeHWC(s) { return s && s.length >= 4 ? `${s[2]}×${s[3]}×${s[1]}` : ''; }
function stageOf(n) {
  const m = (n.comment || '').match(/(P\d)\/(\d+)/i);
  return m ? m[1] + '/' + m[2] : '';
}
function argsBrief(n) {
  const a = n.args || [], m = n.module;
  if (m.includes('Conv')) return `k=${a[1] == null ? 3 : a[1]}, s=${a[2] == null ? 1 : a[2]}`;
  if (m === 'Concat') return `dim=${a[0] == null ? 1 : a[0]}`;
  if (m.includes('Upsample') || m.includes('Resize')) return `×${a[1] == null ? 2 : a[1]}`;
  if (m === 'SPPF' || m === 'SPP') return `k=${a[1] == null ? 5 : a[1]}`;
  if (m === 'C2f' || m === 'C3' || m === 'C3k2' || m === 'C2' || m === 'Bottleneck') {
    return `n=${n.repeat}, shortcut=${a[1] === false ? 'False' : 'True'}`;
  }
  if (m === 'Detect' || m === 'Segment' || m === 'Pose' || m === 'OBB') {
    const v = ncVal == null ? a[0] : ncVal;
    return `nc=${v == null ? '?' : v}`;
  }
  return a.map(String).join(',');
}
function archEdgePath(a, b, p) {
  const A = lastLayout.arch, PA = p[a], PB = p[b];
  if (b === A.last) {
    const y = PA.y + H / 2, x1 = PA.x + W, dx = A.detectX;
    const blocked = nodes.some((n, i) => {
      if (i === a || i === A.last) return false;
      const q = p[i];
      return q && q.x >= x1 && q.x + W <= dx + 1 && Math.abs(q.y - PA.y) < H;
    });
    if (!blocked) return `M ${x1} ${y} L ${dx} ${y}`;
    const ch = ARCH_TOP - 20, xx = dx - 16;
    return `M ${x1} ${y} L ${x1 + 12} ${y} L ${x1 + 12} ${ch} L ${xx} ${ch} L ${xx} ${y} L ${dx} ${y}`;
  }
  const special = A.edgeD[a + '-' + b];
  if (special) return special;
  if (Math.abs(PA.x - PB.x) < 1) {
    const down = PB.y >= PA.y;
    const x = PA.x + W / 2;
    const y1 = down ? PA.y + H : PA.y;
    const y2 = down ? PB.y : PB.y + H;
    return `M ${x} ${y1} L ${x} ${y2}`;
  }
  const feedsDetect = inputs(nodes[A.last], A.last).indexOf(a) >= 0;
  const y1 = PA.y + H / 2 + (feedsDetect ? -7 : 0), y2 = PB.y + H / 2;
  if (Math.abs(y1 - y2) < 1) return `M ${PA.x + W} ${y1} L ${PB.x} ${y2}`;
  const x1 = PA.x + W, x2 = PB.x;
  const xv = A.routesX[a + '-' + b] == null ? (x1 + x2) / 2 : A.routesX[a + '-' + b];
  return `M ${x1} ${y1} L ${xv} ${y1} L ${xv} ${y2} L ${x2} ${y2}`;
}
function drawArchGroups(g) {
  const A = lastLayout.arch, p = lastLayout.pos;
  A.groups.forEach((grp) => {
    el('rect', { class: 'arch-group', x: grp.x, y: grp.y, width: grp.w, height: grp.h, rx: 12, fill: 'var(--bp-card)', 'fill-opacity': 0.3, stroke: 'var(--bp-bd)', 'stroke-dasharray': '6 5' }, g);
    el('text', { x: grp.x + 12, y: grp.y + 17, 'font-size': 12, 'font-weight': 600, fill: 'var(--bp-fg)' }, g).textContent = grp.label;
  });
  const head = A.groups.find((grp) => grp.label === 'Head');
  if (!head) return;
  const colXs = [...new Set(A.fpn.concat(A.pan).map((i) => p[i].x))].sort((x, y) => x - y);
  colXs.slice(1).concat(A.detectX).forEach((x) => {
    el('line', { x1: x - 16, y1: head.y + 6, x2: x - 16, y2: head.y + head.h - 8, stroke: 'var(--bp-bd)', 'stroke-dasharray': '3 5', opacity: 0.9 }, g);
  });
}
function drawArchEdge(g, a, b, p, hot) {
  el('path', {
    d: archEdgePath(a, b, p), fill: 'none', stroke: hot ? 'var(--bp-acc)' : 'var(--bp-bd)',
    'stroke-width': hot ? 2.2 : 1.3, 'marker-end': 'url(#arrow)', opacity: hot ? 1 : 0.75,
  }, g);
}
function archLabelPos(a, b, p) {
  const A = lastLayout.arch, PA = p[a], PB = p[b];
  if (b === A.last) {
    const y = PA.y + H / 2, x1 = PA.x + W, dx = A.detectX;
    const blocked = nodes.some((n, i) => {
      if (i === a || i === A.last) return false;
      const q = p[i];
      return q && q.x >= x1 && q.x + W <= dx + 1 && Math.abs(q.y - PA.y) < H;
    });
    if (!blocked) return { x: (x1 + dx) / 2, y: y - 6, anchor: 'middle' };
    return { x: (x1 + 12 + dx - 16) / 2, y: ARCH_TOP - 24, anchor: 'middle' };
  }
  if (Math.abs(PA.x - PB.x) < 1) return { x: PA.x + W / 2 + 8, y: (PA.y + PB.y + H) / 2, anchor: 'start' };
  const feedsDetect = inputs(nodes[A.last], A.last).indexOf(a) >= 0;
  const y1 = PA.y + H / 2 + (feedsDetect ? -7 : 0);
  return { x: (PA.x + W + PB.x) / 2, y: y1 - 6, anchor: 'middle' };
}
function drawArchLabels(g, p) {
  const A = lastLayout.arch;
  for (const [a, b] of edges()) {
    if (b !== A.last && b !== a + 1) continue;
    const label = fmtShapeHWC(nodes[a].shape);
    if (!label) continue;
    const pos = archLabelPos(a, b, p);
    el('text', {
      x: pos.x, y: pos.y, 'font-size': 9, fill: 'var(--bp-mut)', 'text-anchor': pos.anchor,
      'paint-order': 'stroke', stroke: 'var(--bp-bg)', 'stroke-width': 3, 'stroke-linejoin': 'round',
    }, g).textContent = label;
  }
}
function drawArchDetects(g, p) {
  const A = lastLayout.arch;
  A.anchors.forEach((a, k) => {
    const y = a === A.last ? p[A.last].y : p[a].y;
    const box = el('g', { transform: `translate(${A.detectX},${y})`, style: 'cursor:pointer' }, g);
    const hot = sel === A.last;
    el('rect', { width: W, height: H, rx: 7, fill: '#eab308', 'fill-opacity': hot ? 0.3 : 0.16, stroke: hot ? 'var(--bp-acc)' : '#eab308', 'stroke-width': hot ? 2.4 : 1.3 }, box);
    el('text', { x: 8, y: 17, 'font-size': 12, fill: 'var(--bp-fg)' }, box).textContent = 'Detect';
    const ncv = ncVal == null ? nodes[A.last].args[0] : ncVal;
    el('text', { x: 8, y: 32, 'font-size': 10.5, fill: 'var(--bp-mut)' }, box).textContent = `${A.labels[k]} · nc=${ncv === undefined ? '?' : ncv}`;
    box.addEventListener('click', (ev) => { ev.stopPropagation(); select(A.last); });
  });
}
function drawNode(g, i, p, arch) {
  const n = nodes[i];
  const col = colorOf(n.module);
  const node = el('g', { transform: `translate(${p[i].x},${p[i].y})`, style: 'cursor:pointer' }, g);
  const edited = isEdited(n, i);
  el('rect', {
    width: W, height: H, rx: 7, fill: col, 'fill-opacity': i === sel ? 0.3 : 0.16,
    stroke: i === sel ? 'var(--bp-acc)' : col, 'stroke-width': i === sel ? 2.4 : 1.3,
  }, node);
  if (arch) {
    const divX = W - 36;
    el('line', { x1: divX, y1: 6, x2: divX, y2: H - 6, stroke: 'var(--bp-bd)', 'stroke-width': 1 }, node);
    el('text', { x: 8, y: 17, 'font-size': 12, fill: 'var(--bp-fg)' }, node).textContent = trunc(n.module, 14);
    el('text', { x: 8, y: 32, 'font-size': 10.5, fill: 'var(--bp-mut)' }, node).textContent = trunc(argsBrief(n), 16);
    el('text', { x: divX + 18, y: 17, 'font-size': 11, fill: 'var(--bp-fg)', 'text-anchor': 'middle' }, node).textContent = i;
    const st = stageOf(n);
    if (st) el('text', { x: divX + 18, y: 32, 'font-size': 9.5, fill: 'var(--bp-mut)', 'text-anchor': 'middle' }, node).textContent = st;
    if (edited) el('circle', { cx: divX - 7, cy: 9, r: 3, fill: '#f59e0b' }, node);
    if (expansions[i]) el('text', { x: W + 7, y: 13, 'font-size': 11, fill: 'var(--bp-acc)', 'text-anchor': 'start' }, node).textContent = '⊟';
  } else {
    el('text', { x: 8, y: 17, 'font-size': 12, fill: 'var(--bp-fg)' }, node).textContent = `${i} · ${trunc(n.module, 17)}`;
    el('text', { x: 8, y: 32, 'font-size': 10.5, fill: 'var(--bp-mut)' }, node).textContent = trunc(n.args.map(String).join(','), 26);
    if (edited) el('circle', { cx: W - 9, cy: 9, r: 3, fill: '#f59e0b' }, node);
    if (expansions[i]) el('text', { x: W - 10, y: 12, 'font-size': 11, fill: 'var(--bp-acc)', 'text-anchor': 'end' }, node).textContent = '⊟';
    el('text', { x: W + 7, y: 25, 'font-size': 10, fill: 'var(--bp-mut)' }, node).textContent = stale && edited ? '?' : fmtShape(n.shape);
  }
  node.addEventListener('click', (ev) => { ev.stopPropagation(); select(i); });
  node.addEventListener('mouseenter', () => { if (i !== sel) node.setAttribute('opacity', 0.82); });
  node.addEventListener('mouseleave', () => node.removeAttribute('opacity'));
}
function edgePath(a, b, p, lift) {
  const x1 = p[a].x + W, y1 = p[a].y + H / 2, x2 = p[b].x, y2 = p[b].y + H / 2;
  const dx = Math.max(28, (x2 - x1) / 2);
  const ly = lift || 0;
  return `M ${x1} ${y1} C ${x1 + dx} ${y1 + ly}, ${x2 - dx} ${y2 + ly}, ${x2} ${y2}`;
}

function drawLaneBands(g) {
  const L = lastLayout.lanes;
  const x0 = 12, x1 = L.x1;
  L.bands.forEach((b, k) => {
    el('rect', { class: 'lane-band', x: x0, y: b.y, width: x1 - x0, height: b.h, rx: 8, fill: 'var(--bp-card)', 'fill-opacity': k % 2 ? 0.55 : 0.28 }, g);
    const t = el('text', { x: x0 + 8, y: b.y + 12, 'font-size': 10, fill: 'var(--bp-mut)' }, g);
    t.textContent = b.label + ' lane';
  });
  if (L.dividerX != null) {
    el('line', { x1: L.dividerX, y1: L.bands[0].y - 6, x2: L.dividerX, y2: L.bottom + 8, stroke: 'var(--bp-bd)', 'stroke-dasharray': '4 4' }, g);
    const t = el('text', { x: L.dividerX + 6, y: L.bottom + 18, 'font-size': 10, fill: 'var(--bp-mut)' }, g);
    t.textContent = 'backbone | neck/head';
  }
}

function drawExpansion(g, i, p) {
  const ex = expansions[i];
  const rows = ex.rows.slice(0, 22);
  const rowH = 13, pad = 8, wCard = 300;
  const hidden = ex.rows.length - rows.length;
  const hCard = pad * 2 + 16 + rows.length * rowH + (hidden > 0 || ex.truncated ? 11 : 0);
  const x = p.x, y = p.y + H + 6;
  el('rect', { class: 'expand-card', x, y, width: wCard, height: hCard, rx: 7, fill: 'var(--bp-card)', stroke: 'var(--bp-acc)', 'fill-opacity': 0.98 }, g);
  const title = el('text', { x: x + pad, y: y + 13, 'font-size': 10.5, fill: 'var(--bp-fg)' }, g);
  title.textContent = `#${i} ${ex.type} · ${ex.params.toLocaleString()} params · ${ex.rows.length} 子模块`;
  rows.forEach((r, k) => {
    const yy = y + pad + 20 + k * rowH;
    el('text', { x: x + pad + r.depth * 10, y: yy, 'font-size': 10, fill: 'var(--bp-fg)' }, g).textContent = trunc(r.act ? `${r.type} · ${r.act}` : r.type, 20);
    el('text', { x: x + pad + 170, y: yy, 'font-size': 9.5, fill: 'var(--bp-mut)' }, g).textContent = trunc(r.name, 14);
    el('text', { x: x + wCard - pad, y: yy, 'font-size': 9.5, fill: 'var(--bp-mut)', 'text-anchor': 'end' }, g).textContent = r.shape ? fmtShape(r.shape) : '—';
  });
  if (hidden > 0 || ex.truncated) {
    el('text', { x: x + pad, y: y + hCard - 5, 'font-size': 9.5, fill: 'var(--bp-mut)' }, g).textContent = `… 共 ${ex.rows.length} 项，完整列表见右侧面板`;
  }
}

function draw() {
  const p = layout();
  const g = $('#view');
  g.innerHTML = '';
  g.setAttribute('transform', `translate(${view.x},${view.y}) scale(${view.k})`);
  const arch = lastLayout.arch;
  const L = lastLayout.lanes;
  if (arch) drawArchGroups(g);
  if (L) drawLaneBands(g);
  for (const [a, b] of edges()) {
    const hot = sel >= 0 && (b === sel || a === sel);
    if (arch) { drawArchEdge(g, a, b, p, hot); continue; }
    const sameRow = L && b !== L.last && L.laneOf[a] === L.laneOf[b];
    const cross = L && b !== L.last && !sameRow;
    const long = sameRow && Math.abs(p[b].x - p[a].x) > XGAP * 1.6;
    const attrs = {
      d: edgePath(a, b, p, long ? 47 : 0), fill: 'none', stroke: hot ? 'var(--bp-acc)' : 'var(--bp-bd)',
      'stroke-width': hot ? 2.2 : 1.3, 'marker-end': 'url(#arrow)', opacity: hot ? 1 : 0.75,
    };
    if (cross) attrs['stroke-dasharray'] = '5 4';
    el('path', attrs, g);
  }
  if (arch) {
    nodes.forEach((n, i) => { if (i !== arch.last) drawNode(g, i, p, true); });
    drawArchDetects(g, p);
    drawArchLabels(g, p);
  } else {
    nodes.forEach((n, i) => drawNode(g, i, p, false));
  }
  Object.keys(expansions).forEach((key) => { const i = Number(key); if (p[i]) drawExpansion(g, i, p[i]); });
  $('#undo').disabled = hist.length === 0;
  const dirty = nodes.filter((n, i) => isEdited(n, i)).length;
  $('#dirty').textContent = dirty ? `已修改 ${dirty} 层` : '未修改';
  $('#dirty').className = dirty ? 'warn' : '';
}
