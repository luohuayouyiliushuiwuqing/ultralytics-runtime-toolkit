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
function isEdited(n, i) { const o = n.origin == null ? null : DATA.nodes[n.origin]; return !o || editable(n) !== editable(o); }
function fmtActs(c) { return Object.entries(c || {}).map(([k, v]) => k + ':' + v).join('/'); }
function shortErr(s) { return String(s).split('\n').filter(Boolean).slice(-2).join(' ').slice(0, 280); }
function fmtShape(s) { return s ? s.slice(1).join('×') : '—'; }
function fmtShapeHWC(s) { return s && s.length >= 4 ? `${s[2]}×${s[3]}×${s[1]}` : ''; }
function stageOf(n) {
  const m = (n.comment || '').match(/(P\d)\/(\d+)/i);
  if (m) return m[1] + '/' + m[2];
  const s = n.shape;
  if (!s || s.length < 4 || !imgsz) return '';
  const stride = imgsz / s[2];
  const level = Math.log2(stride);
  if (stride < 2 || Math.abs(level - Math.round(level)) > 0.02) return '';
  return `P${Math.round(level)}/${Math.round(stride)}`;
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
function roundedPath(points, radius = 22) {
  const [x0, y0] = points[0];
  let d = `M ${x0} ${y0}`;
  for (let i = 1; i < points.length - 1; i++) {
    const [px, py] = points[i - 1], [cx, cy] = points[i], [nx, ny] = points[i + 1];
    const inLen = Math.hypot(cx - px, cy - py), outLen = Math.hypot(nx - cx, ny - cy);
    if (!inLen || !outLen) continue;
    const r = Math.min(radius, inLen / 2, outLen / 2);
    d += ` L ${cx - ((cx - px) / inLen) * r} ${cy - ((cy - py) / inLen) * r}`;
    d += ` Q ${cx} ${cy} ${cx + ((nx - cx) / outLen) * r} ${cy + ((ny - cy) / outLen) * r}`;
  }
  const [xn, yn] = points[points.length - 1];
  return `${d} L ${xn} ${yn}`;
}
function nodeSides(P) {
  const h = P.h || H;
  return [
    { side: 'right', x: P.x + W, y: P.y + h / 2, nx: 1, ny: 0, out: true },
    { side: 'bottom', x: P.x + W / 2, y: P.y + h, nx: 0, ny: 1, out: true },
    { side: 'left', x: P.x, y: P.y + h / 2, nx: -1, ny: 0, out: false },
    { side: 'top', x: P.x + W / 2, y: P.y, nx: 0, ny: -1, out: false },
  ];
}
function bestPorts(PA, PB, inSet, outSet) {
  let best = null;
  for (const o of nodeSides(PA)) {
    for (const i of nodeSides(PB)) {
      const dx = i.x - o.x, dy = i.y - o.y;
      const d = Math.hypot(dx, dy) || 1;
      const okOut = o.nx * dx + o.ny * dy >= -1;
      const okIn = i.nx * (o.x - i.x) + i.ny * (o.y - i.y) >= -1;
      const facing = o.nx === 0 && i.nx === 0 && o.ny === -i.ny;
      const clash = (inSet && inSet.has(o.side) ? 2000 : 0) + (outSet && outSet.has(i.side) ? 2000 : 0);
      const score = d + (o.out ? 0 : 15) + (i.out ? 15 : 0) - (facing ? 30 : 0) + clash + (okOut ? 0 : 500) + (okIn ? 0 : 500);
      if (!best || score < best.score) best = { o, i, d, score };
    }
  }
  return best;
}
function shiftPort(port, P, Q) {
  if (port.side === 'right' || port.side === 'left') {
    const dy = Q.y + (Q.h || H) / 2 - (P.y + (P.h || H) / 2);
    return { ...port, y: port.y + Math.max(-12, Math.min(12, dy * 0.18)) };
  }
  const dx = Q.x + W / 2 - (P.x + W / 2);
  return { ...port, x: port.x + Math.max(-30, Math.min(30, dx * 0.18)) };
}
function portCubic(o, i) {
  const d = Math.hypot(i.x - o.x, i.y - o.y) || 1;
  const k = Math.max(12, Math.min(70, d / 2));
  return `M ${o.x} ${o.y} C ${o.x + o.nx * k} ${o.y + o.ny * k}, ${i.x + i.nx * k} ${i.y + i.ny * k}, ${i.x} ${i.y}`;
}
function portPath(PA, PB, inSet, outSet) {
  const { o, i } = bestPorts(PA, PB, inSet, outSet);
  return portCubic(shiftPort(o, PA, PB), shiftPort(i, PB, PA));
}
function archEdgePath(a, b, p) {
  const A = lastLayout.arch, PA = p[a], PB = p[b];
  if (!IS_ONNX && b === A.last) {
    const y = PA.y + (PA.h || H) / 2, x1 = PA.x + W, dx = A.detectX;
    const blocked = nodes.some((n, i) => {
      if (i === a || i === A.last) return false;
      const q = p[i];
      return q && q.x >= x1 && q.x + W <= dx + 1 && Math.abs(q.y - PA.y) < (PA.h || H);
    });
    if (!blocked) {
      if (x1 <= dx) return `M ${x1} ${y} L ${dx} ${y}`;
      return portPath(PA, { x: dx, y: PA.y });
    }
    const ch = ARCH_TOP - 20, xx = dx - 16;
    return roundedPath([[x1, y], [x1 + 12, y], [x1 + 12, ch], [xx, ch], [xx, y], [dx, y]]);
  }
  const special = A.edgeD[a + '-' + b];
  if (special) return roundedPath(special);
  return portPath(PA, PB, lastLayout.inSide[a], lastLayout.outSide[b]);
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
  if (!IS_ONNX && b === A.last) {
    const y = PA.y + (PA.h || H) / 2, x1 = PA.x + W, dx = A.detectX;
    const blocked = nodes.some((n, i) => {
      if (i === a || i === A.last) return false;
      const q = p[i];
      return q && q.x >= x1 && q.x + W <= dx + 1 && Math.abs(q.y - PA.y) < (PA.h || H);
    });
    if (!blocked) return { x: (x1 + dx) / 2, y: y - 6, anchor: 'middle' };
    return { x: (x1 + 12 + dx - 16) / 2, y: ARCH_TOP - 24, anchor: 'middle' };
  }
  const midY = (PA.y + (PA.h || H) / 2 + PB.y + (PB.h || H) / 2) / 2;
  if (Math.abs(PA.x - PB.x) < 1) return { x: PA.x + W / 2 + 8, y: midY + 6, anchor: 'start' };
  return { x: (PA.x + W + PB.x) / 2, y: midY - 6, anchor: 'middle' };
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
    const y = a === A.last ? p[A.last].y : p[a].y + ((p[a].h || H) - H) / 2;
    const box = el('g', { transform: `translate(${A.detectX},${y})`, style: 'cursor:pointer' }, g);
    box.dataset.node = String(A.last);
    const hot = sel === A.last;
    el('rect', { width: W, height: H, rx: 7, fill: '#eab308', 'fill-opacity': hot ? 0.3 : 0.16, stroke: hot ? 'var(--bp-acc)' : '#eab308', 'stroke-width': hot ? 2.4 : 1.3 }, box);
    if (detailOn) {
      const last = nodes[A.last];
      drawDetailBody(box, {
        name: last.module || 'Detect',
        args: argsBrief(last),
        params: last.params,
        stage: A.labels[k],
        inputs: [{ id: a, shape: fmtShapeHWC(nodes[a].shape) || '—' }],
        output: fmtShapeHWC(last.shape) || fmtShape(last.shape),
        consumers: [],
      }, A.last);
    } else {
      el('text', { x: 8, y: 17, 'font-size': 12, fill: 'var(--bp-fg)' }, box).textContent = nodes[A.last].module || 'Detect';
      const ncv = ncVal == null ? nodes[A.last].args[0] : ncVal;
      const headDetail = isHeadModule(nodes[A.last].module) ? 'nc=' + (ncv === undefined ? '?' : ncv) : argsBrief(nodes[A.last]);
      el('text', { x: 8, y: 32, 'font-size': 10.5, fill: 'var(--bp-mut)' }, box).textContent = A.labels[k] + ' · ' + headDetail;
    }
    box.addEventListener('click', (ev) => { ev.stopPropagation(); select(A.last); });
    box.addEventListener('contextmenu', (ev) => openDetectMenu(ev, a, A.labels[k]));
    box.addEventListener('mouseenter', () => showNodeTip(A.last));
    box.addEventListener('mouseleave', hideNodeTip);
  });
}
function nodeInputRows(n, i) {
  const froms = n.from.map((f) => (f < 0 ? i + f : f));
  const shapes = n.inputs || [];
  const rows = [];
  const count = Math.min(3, Math.max(froms.length, shapes.length));
  for (let k = 0; k < count; k++) {
    const f = froms[k];
    rows.push({ id: f == null ? '?' : f >= 0 ? f : f === -1 ? 'img' : '?', shape: fmtShapeHWC(shapes[k]) || '—' });
  }
  return rows;
}
function drawDetailBody(node, info, id) {
  const leftW = 100, rightX = W - 100;
  el('line', { x1: leftW, y1: 6, x2: leftW, y2: H - 6, stroke: 'var(--bp-bd)', 'stroke-width': 1 }, node);
  el('line', { x1: rightX, y1: 6, x2: rightX, y2: H - 6, stroke: 'var(--bp-bd)', 'stroke-width': 1 }, node);
  el('text', { x: 8, y: 15, 'font-size': 9, fill: 'var(--bp-mut)' }, node).textContent = '输入';
  info.inputs.forEach((r, k) => {
    el('text', { x: 8, y: 34 + k * 17, 'font-size': 9, fill: 'var(--bp-fg)' }, node).textContent = `${r.id} · ${r.shape}`;
  });
  el('text', { x: leftW + 10, y: 30, 'font-size': 11, fill: 'var(--bp-fg)' }, node).textContent = `#${id}`;
  el('text', { x: leftW + 36, y: 30, 'font-size': info.name.length > 14 ? 11 : 12, fill: 'var(--bp-fg)' }, node).textContent = info.name;
  const args = info.args || '—';
  el('text', { x: rightX - 10, y: 30, 'font-size': args.length > 22 ? 8 : 9, fill: 'var(--bp-mut)', 'text-anchor': 'end' }, node).textContent = args;
  el('text', { x: leftW + 10, y: 66, 'font-size': 9.5, fill: 'var(--bp-mut)' }, node).textContent = info.params == null ? '—' : `${info.params.toLocaleString()} params`;
  el('text', { x: rightX - 10, y: 66, 'font-size': 9.5, fill: 'var(--bp-mut)', 'text-anchor': 'end' }, node).textContent = info.stage || '—';
  el('text', { x: rightX + 10, y: 15, 'font-size': 9, fill: 'var(--bp-mut)' }, node).textContent = '输出';
  el('text', { x: rightX + 10, y: 34, 'font-size': 10, fill: 'var(--bp-fg)' }, node).textContent = info.output || '—';
  const cons = info.consumers || [];
  if (cons.length) {
    const lines = [];
    let cur = '→';
    cons.forEach((c) => {
      const add = (cur === '→' ? ' ' : ', ') + c;
      if (cur !== '→' && (cur + add).length > 12) { lines.push(cur); cur = String(c); }
      else cur += add;
    });
    if (cur) lines.push(cur);
    const t = el('text', { x: rightX + 10, y: 52, 'font-size': 8.5, fill: 'var(--bp-mut)' }, node);
    lines.slice(0, 4).forEach((line, k) => {
      el('tspan', { x: rightX + 10, dy: k ? 13 : 0 }, t).textContent = line;
    });
  }
}
function fmtParams(v) {
  if (v == null) return '—';
  if (v >= 1e6) return (v / 1e6).toFixed(2).replace(/\.?0+$/, '') + 'M';
  if (v >= 1e3) return (v / 1e3).toFixed(1).replace(/\.?0+$/, '') + 'k';
  return String(v);
}
function drawExpandedBody(node, i) {
  const ex = expansions[i];
  const rows = expRows(i);
  const hTot = nodeH(i), top = 44, rowH = 30;
  const cut = expTrunc(i);
  el('text', { x: 8, y: 15, 'font-size': 11, fill: 'var(--bp-fg)' }, node).textContent = `#${i} ${trunc(nodes[i].module, 12)}`;
  el('text', { x: W - 8, y: 15, 'font-size': 8.5, fill: 'var(--bp-mut)', 'text-anchor': 'end' }, node).textContent = `⊟ ${ex.graph.total || ex.graph.nodes.length} 步`;
  const inShapes = (nodes[i].inputs || []).map((s) => fmtShapeHWC(s) || fmtShape(s)).filter(Boolean);
  const inText = inShapes.length ? `输入 ${inShapes[0]}${inShapes.length > 1 ? ' +' + (inShapes.length - 1) : ''}` : '输入';
  el('rect', { x: 6, y: 22, width: W - 12, height: 16, rx: 4, fill: 'var(--bp-bg)', stroke: 'var(--bp-bd)', 'stroke-width': 1 }, node);
  el('text', { x: 11, y: 33, 'font-size': 8.5, fill: 'var(--bp-fg)' }, node).textContent = trunc(inText, 22);
  rows.forEach((g) => {
    (g.from || []).forEach((f) => {
      let y0;
      if (f < 0) y0 = 38;
      else if (rows[f]) y0 = top + f * rowH + 26;
      else return;
      const y1 = top + g.i * rowH;
      const cx = W / 2;
      const d = f >= 0 && g.i - f > 1
        ? roundedPath([[cx + 18, y0], [W - 5, y0 + 4], [W - 5, y1 - 4], [cx + 18, y1]], 5)
        : `M ${cx} ${y0} C ${cx} ${y0 + 10}, ${cx} ${y1 - 10}, ${cx} ${y1}`;
      el('path', { d, fill: 'none', stroke: 'var(--bp-bd)', 'stroke-width': 1.1, 'marker-end': 'url(#arrow)', opacity: 0.8 }, node);
    });
  });
  rows.forEach((g, k) => {
    const y = top + k * rowH;
    const col = colorOf(g.type);
    el('rect', { x: 6, y, width: W - 12, height: 26, rx: 5, fill: col, 'fill-opacity': 0.14, stroke: col, 'stroke-width': 1 }, node);
    el('text', { x: 11, y: y + 10, 'font-size': 9, fill: 'var(--bp-fg)' }, node).textContent = trunc(g.call > 1 ? `${g.type} ×${g.call}` : g.type, 16);
    el('text', { x: W - 11, y: y + 10, 'font-size': 8, fill: 'var(--bp-mut)', 'text-anchor': 'end' }, node).textContent = fmtParams(g.params);
    el('text', { x: 11, y: y + 21, 'font-size': 7.5, fill: 'var(--bp-mut)' }, node).textContent = trunc(g.name, 10);
    el('text', { x: W - 11, y: y + 21, 'font-size': 7.5, fill: 'var(--bp-mut)', 'text-anchor': 'end' }, node).textContent = fmtShapeHWC(g.shape) || '—';
  });
  if (cut) {
    el('text', { x: W / 2, y: top + rows.length * rowH + 10, 'font-size': 7.5, fill: 'var(--bp-mut)', 'text-anchor': 'middle' }, node).textContent = `… 共 ${ex.graph.total || ex.graph.nodes.length} 个`;
  }
  const oy = hTot - 30;
  el('rect', { x: 6, y: oy, width: W - 12, height: 18, rx: 4, fill: 'var(--bp-bg)', stroke: 'var(--bp-bd)', 'stroke-width': 1 }, node);
  el('text', { x: 11, y: oy + 12, 'font-size': 8.5, fill: 'var(--bp-fg)' }, node).textContent = trunc(`输出 ${fmtShapeHWC(nodes[i].shape) || fmtShape(nodes[i].shape)}`, 22);
}
function drawNode(g, i, p) {
  const n = nodes[i];
  const col = colorOf(n.op_kind || n.module);
  const node = el('g', { transform: `translate(${p[i].x},${p[i].y})`, style: 'cursor:grab' }, g);
  node.dataset.node = String(i);
  const edited = isEdited(n, i);
  const h = nodeH(i);
  el('rect', {
    width: W, height: h, rx: 7, fill: col, 'fill-opacity': i === sel ? 0.3 : 0.16,
    stroke: i === sel ? 'var(--bp-acc)' : col, 'stroke-width': i === sel ? 2.4 : 1.3,
  }, node);
  if (expHeight(i)) {
    drawExpandedBody(node, i);
  } else if (detailOn) {
    drawDetailBody(node, {
      name: n.module,
      args: argsBrief(n) || n.args.map(String).join(','),
      params: n.params,
      stage: stageOf(n),
      inputs: nodeInputRows(n, i),
      output: fmtShapeHWC(n.shape) || fmtShape(n.shape),
      consumers: edges().filter((e) => e[0] === i).map((e) => e[1]),
    }, i);
  } else {
    const divX = W - 36;
    el('line', { x1: divX, y1: 6, x2: divX, y2: H - 6, stroke: 'var(--bp-bd)', 'stroke-width': 1 }, node);
    el('text', { x: 8, y: 17, 'font-size': 12, fill: 'var(--bp-fg)' }, node).textContent = trunc(n.module, 14);
    el('text', { x: 8, y: 32, 'font-size': 10.5, fill: 'var(--bp-mut)' }, node).textContent = trunc(argsBrief(n), 16);
    el('text', { x: divX + 18, y: 17, 'font-size': 11, fill: 'var(--bp-fg)', 'text-anchor': 'middle' }, node).textContent = i;
    const st = IS_ONNX ? (n.op_count ? `${n.op_count} op` : '') : stageOf(n);
    if (st) el('text', { x: divX + 18, y: 32, 'font-size': 9.5, fill: 'var(--bp-mut)', 'text-anchor': 'middle' }, node).textContent = st;
  }
  if (edited) el('circle', { cx: W - 8, cy: 9, r: 3, fill: '#f59e0b' }, node);
  if (expansions[i] && !expHeight(i)) el('text', { x: W + 7, y: 13, 'font-size': 11, fill: 'var(--bp-acc)', 'text-anchor': 'start' }, node).textContent = '⊟';
  if (!IS_ONNX) {
    const outPort = el('circle', { cx: W, cy: h / 2, r: 4.5, class: 'bp-port out' }, node);
    outPort.addEventListener('pointerdown', (ev) => startLinkDrag(ev, i));
    el('circle', { cx: 0, cy: h / 2, r: 4.5, class: 'bp-port in' }, node);
  }
  node.addEventListener('click', (ev) => { ev.stopPropagation(); select(i); });
  node.addEventListener('contextmenu', (ev) => openNodeMenu(ev, i));
  node.addEventListener('pointerdown', (ev) => startNodeDrag(ev, i));
  node.addEventListener('dblclick', (ev) => { ev.stopPropagation(); resetNodePos(i); });
  node.addEventListener('mouseenter', () => { if (i !== sel) node.setAttribute('opacity', 0.82); showNodeTip(i); });
  node.addEventListener('mouseleave', () => { node.removeAttribute('opacity'); hideNodeTip(); });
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
  hideNodeTip();
  const p = layout();
  const g = $('#view');
  g.innerHTML = '';
  g.setAttribute('transform', `translate(${view.x},${view.y}) scale(${view.k})`);
  const A = lastLayout.arch;
  if (IS_ONNX) {
    for (const [a, b] of edges()) drawArchEdge(g, a, b, p, sel >= 0 && (a === sel || b === sel));
    nodes.forEach((n, i) => drawNode(g, i, p));
  } else {
    drawArchGroups(g);
    for (const [a, b] of edges()) {
      const hot = sel >= 0 && (b === sel || a === sel);
      drawArchEdge(g, a, b, p, hot);
    }
    nodes.forEach((n, i) => { if (i !== A.last) drawNode(g, i, p); });
    drawArchDetects(g, p);
    if (!detailOn) drawArchLabels(g, p);
    Object.keys(expansions).forEach((key) => { const i = Number(key); if (i === A.last && p[i] && expansions[i].rows) drawExpansion(g, i, p[i]); });
  }
  if (linkDrag && !IS_ONNX && lastLayout.pos[linkDrag.from]) {
    const P = lastLayout.pos[linkDrag.from];
    el('path', {
      d: 'M ' + (P.x + W) + ' ' + (P.y + (P.h || H) / 2) + ' L ' + linkDrag.x + ' ' + linkDrag.y,
      class: 'bp-link-temp',
    }, g);
  }
  $('#undo').disabled = hist.length === 0;
  if (IS_ONNX) {
    $('#dirty').textContent = 'ONNX 只读';
    $('#dirty').className = '';
  } else {
    const dirty = nodes.filter((n, i) => isEdited(n, i)).length;
    $('#dirty').textContent = dirty ? `已修改 ${dirty} 层` : '未修改';
    $('#dirty').className = dirty ? 'warn' : '';
  }
}
