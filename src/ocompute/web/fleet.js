'use strict';
(() => {
  const $ = (id) => document.getElementById(id);
  const cards = new Map();
  const cells = [];

  const text = (n, s) => { if (n.textContent !== String(s)) n.textContent = s; };
  const pct = (x) => x == null ? '–' : `${Math.round(x * 100)}%`;
  const rate = (x) => (x >= 10 ? x.toFixed(0) : x.toFixed(1));

  function spark(canvas, values, color) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr; canvas.height = h * dpr;
    }
    const c = canvas.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, w, h);
    if (!values.length) return;
    const max = Math.max(1, ...values);
    c.beginPath();
    values.forEach((v, i) => {
      const x = values.length === 1 ? w : (i / (values.length - 1)) * w;
      const y = h - 4 - (v / max) * (h - 8);
      i ? c.lineTo(x, y) : c.moveTo(x, y);
    });
    c.strokeStyle = color;
    c.lineWidth = 2;
    c.stroke();
    c.lineTo(w, h); c.lineTo(0, h); c.closePath();
    c.fillStyle = color + '33';
    c.fill();
  }

  function card(n) {
    let el = cards.get(n.name);
    if (!el) {
      el = document.createElement('article');
      el.className = 'card';
      el.innerHTML = `<div class="row"><div><div class="name"></div><div class="backend"></div></div><div class="status"></div></div>
        <div class="stats"><div><b data-p="rate"></b><span>tiles / s</span></div>
        <div><b data-p="tiles"></b><span>tiles done</span></div>
        <div><b data-p="wit"></b><span>witness</span></div></div>
        <canvas class="spark"></canvas><div class="lost-note"></div>`;
      $('cards').append(el);
      cards.set(n.name, el);
    }
    el.style.setProperty('--accent', n.color);
    el.className = `card ${n.status}`;
    text(el.querySelector('.name'), n.name);
    text(el.querySelector('.backend'), n.backend);
    const st = el.querySelector('.status');
    st.className = `status ${n.status}`;
    text(st, n.status);
    text(el.querySelector('[data-p="rate"]'), rate(n.jobs_per_s));
    text(el.querySelector('[data-p="tiles"]'), n.tiles);
    text(el.querySelector('[data-p="wit"]'), pct(n.witness_rate));
    text(el.querySelector('.lost-note'), n.why || '');
    spark(el.querySelector('canvas'), n.spark || [], n.color);
  }

  function grid(d) {
    const box = $('grid');
    const n = d.tiles || 0;
    while (cells.length < n) {
      const c = document.createElement('div');
      c.className = 'cell';
      box.append(c);
      cells.push(c);
    }
    while (cells.length > n) cells.pop().remove();
    (d.grid || []).forEach((who, i) => {
      const c = cells[i];
      const color = who ? (d.colors[who] || '#5eead4') : '';
      const cls = who ? 'cell on' : 'cell';
      if (c.className !== cls) c.className = cls;
      if (c.dataset.who !== (who || '')) {
        c.dataset.who = who || '';
        c.style.background = color;
        c.title = who ? `tile ${i} · ${who}` : `tile ${i}`;
      }
    });
    const legend = $('legend');
    const sig = JSON.stringify(d.nodes.map((n) => [n.name, n.color]));
    if (legend.dataset.sig !== sig) {
      legend.dataset.sig = sig;
      legend.replaceChildren(...d.nodes.map((n) => {
        const s = document.createElement('span');
        const i = document.createElement('i');
        i.style.background = n.color;
        s.append(i, n.name);
        return s;
      }));
    }
  }

  function feed(d) {
    const ul = $('feed');
    const rows = [...(d.recent || [])].reverse().slice(0, 24);
    const sig = JSON.stringify(rows.map((e) => [e.kind, e.t, e.node, e.first, e.witness]));
    if (ul.dataset.sig === sig) return;
    ul.dataset.sig = sig;
    ul.replaceChildren(...rows.map((e) => {
      const li = document.createElement('li');
      const bits = [e.kind, e.node, e.backend, e.first != null && e.last != null ? `tiles ${e.first}–${e.last}` : '',
                    e.witness, e.why].filter(Boolean);
      li.textContent = bits.join(' · ');
      return li;
    }));
  }

  function draw(d) {
    const live = d.nodes.filter((n) => n.status !== 'lost');
    const totalRate = d.nodes.reduce((a, n) => a + (n.jobs_per_s || 0), 0);
    const ok = d.nodes.reduce((a, n) => a + n.witness_pass, 0);
    const bad = d.nodes.reduce((a, n) => a + n.witness_fail, 0);
    text($('about'), d.job_state === 'running' ? `Job ${d.job} · ${d.done} of ${d.tiles} tiles` : (d.job ? `Job ${d.job} ${d.job_state}` : 'Waiting for work'));
    text($('k-nodes'), live.length);
    text($('k-rate'), rate(totalRate));
    text($('k-done'), d.done);
    text($('k-wit'), pct(ok + bad ? ok / (ok + bad) : null));
    $('progress').style.width = `${Math.round((d.progress || 0) * 100)}%`;
    const seen = new Set(d.nodes.map((n) => n.name));
    for (const [name, el] of cards) if (!seen.has(name)) { el.remove(); cards.delete(name); }
    d.nodes.forEach(card);
    grid(d);
    feed(d);
  }

  async function once() {
    try {
      const r = await fetch('/state', { cache: 'no-store' });
      if (r.ok) draw(await r.json());
    } catch (e) { /* SSE will retry */ }
  }

  function listen() {
    const es = new EventSource('/events');
    es.onmessage = (m) => { try { draw(JSON.parse(m.data)); } catch (e) { console.error(e); } };
    es.onerror = () => { text($('about'), 'Lost contact. Retrying…'); };
  }

  once();
  listen();
})();
