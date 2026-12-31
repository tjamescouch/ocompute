// Shared by the peer page and the dashboard.
'use strict';
const ui = {
  room: new URLSearchParams(location.hash.slice(1)).get('room') || '',
  $: (id) => document.getElementById(id),
  // el('p', { class: 'soft' }, 'text', child): text is set as text, never as HTML.
  el(tag, attrs = {}, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) n.setAttribute(k, v);
    n.append(...kids.filter((k) => k !== null && k !== undefined));
    return n;
  },
  ms: (x) => (x < 1 ? `${x.toFixed(2)} ms` : x < 1000 ? `${x.toFixed(x < 10 ? 1 : 0)} ms` : x < 60000 ? `${(x / 1000).toFixed(1)} s` : ui.age(x / 1000)),
  age: (s) => (s < 60 ? `${Math.floor(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min` : s < 86400 ? `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min` : `${Math.floor(s / 86400)} d`),
  scale(x, base, units) {
    let i = 0;
    while (x >= base && i < units.length - 1) { x /= base; i++; }
    return `${x < 10 && i ? x.toFixed(1) : Math.round(x)} ${units[i]}`;
  },
  bytes: (x) => ui.scale(x, 1024, ['B', 'KB', 'MB', 'GB', 'TB']),
  ops: (x) => ui.scale(x, 1000, ['ops/s', 'Kops/s', 'Mops/s', 'Gops/s', 'Tops/s']),
  // Tabs in a circle. nodes: [{ id, me, busy, away, title }]; links: [[id, id]].
  ring(svg, nodes, links) {
    const N = 'http://www.w3.org/2000/svg', C = 120, R = nodes.length > 1 ? 88 : 0, r = nodes.length > 16 ? 9 : 18, at = new Map();
    const make = (tag, attrs) => { const e = document.createElementNS(N, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
    nodes.forEach((n, i) => { const a = (2 * Math.PI * i) / nodes.length - Math.PI / 2; at.set(n.id, [C + R * Math.cos(a), C + R * Math.sin(a)]); });
    svg.setAttribute('viewBox', '0 0 240 240');
    svg.replaceChildren();
    for (const [a, b] of links) {
      if (at.has(a) && at.has(b)) svg.append(make('line', { class: 'link', x1: at.get(a)[0], y1: at.get(a)[1], x2: at.get(b)[0], y2: at.get(b)[1] }));
    }
    for (const n of nodes) {
      const [x, y] = at.get(n.id), g = make('g', { class: ['peer', n.me && 'me', n.busy && 'busy', n.away && 'away'].filter(Boolean).join(' ') });
      const t = make('title', {});
      t.textContent = n.title || `Tab ${n.id}`;
      g.append(t, make('circle', { class: 'node', cx: x, cy: y, r }));
      if (r > 10) { const s = make('text', { x, y }); s.textContent = n.id; g.append(s); }
      svg.append(g);
    }
  },
};
