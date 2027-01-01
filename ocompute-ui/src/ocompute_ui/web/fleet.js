'use strict';
(() => {
  const $ = (id) => document.getElementById(id);
  const cards = new Map();
  const cells = [];
  const seen = new Set();
  const flights = [];
  const pulses = [];
  const compileUntil = new Map();
  const compileSeen = new Set();
  const verdictUntil = new Map();
  let latest = null;
  let stageReady = false;

  const text = (n, s) => { if (n.textContent !== String(s)) n.textContent = s; };
  const pct = (x) => x == null ? '–' : `${Math.round(x * 100)}%`;
  const rate = (x) => (x >= 10 ? x.toFixed(0) : x.toFixed(1));
  const keyOf = (e) => [e.kind, e.t, e.node, e.first, e.last, e.witness, e.hash, e.job].join('|');
  const ease = (t) => t < 0.5 ? 2 * t * t : 1 - ((-2 * t + 2) ** 2) / 2;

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

  function lanes(nodes, w, h) {
    const live = nodes.filter((n) => n.status !== 'lost');
    const n = Math.max(1, live.length);
    return live.map((node, i) => {
      const y = 56 + ((i + 0.5) / n) * (h - 88);
      return { node, x: w - 228, y, hx: 92, hy: h / 2 };
    });
  }

  function takeEvents(d) {
    const fresh = [];
    for (const e of [...(d.compiles || []), ...(d.recent || [])]) {
      const k = keyOf(e);
      if (seen.has(k)) continue;
      seen.add(k);
      fresh.push(e);
    }
    if (seen.size > 800) {
      const keep = [...seen].slice(-400);
      seen.clear();
      keep.forEach((k) => seen.add(k));
    }
    return fresh;
  }

  function spawn(d, events, layout) {
    const byName = new Map(layout.map((ln) => [ln.node.name, ln]));
    for (const e of events) {
      const ln = e.node ? byName.get(e.node) : null;
      const color = (e.node && d.colors[e.node]) || '#5eead4';
      if (e.kind === 'job_submitted' || (e.kind === 'job' && e.state === 'running')) {
        pulses.push({ kind: 'job', born: performance.now(), life: 900, tiles: e.tiles || d.tiles });
      } else if ((e.kind === 'tile_dispatched' || e.kind === 'lease') && ln) {
        flights.push({ dir: 'out', born: performance.now(), life: 700, ln, color,
                       first: e.first, last: e.last, verdict: '' });
      } else if (e.kind === 'compile_start' && e.node) {
        const ck = `${e.node}|${e.hash || ''}|start`;
        if (!compileSeen.has(ck)) {
          compileSeen.add(ck);
          compileUntil.set(e.node, performance.now() + 2800);
        }
      } else if (e.kind === 'compile_end' && e.node) {
        const ck = `${e.node}|${e.hash || ''}|end`;
        if (!compileSeen.has(ck)) {
          compileSeen.add(ck);
          compileUntil.set(e.node, Math.max(compileUntil.get(e.node) || 0, performance.now() + 900));
        }
      } else if ((e.kind === 'tile_done' || e.kind === 'tile') && ln) {
        flights.push({ dir: 'back', born: performance.now(), life: 760, ln, color,
                       first: e.first, last: e.last, verdict: e.witness || '' });
      } else if (e.kind === 'witness_verdict' && e.node) {
        verdictUntil.set(e.node, { until: performance.now() + 1200, verdict: e.witness || '' });
      } else if (e.kind === 'job' && e.trust) {
        pulses.push({ kind: 'trust', born: performance.now(), life: 1400, trust: e.trust });
      }
    }
  }

  function fit(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const c = canvas.getContext('2d');
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { c, w, h };
  }

  function drawStage(now) {
    const canvas = $('stage');
    if (!canvas || !latest) return;
    const { c, w, h } = fit(canvas);
    const d = latest;
    const layout = lanes(d.nodes, w, h);
    c.clearRect(0, 0, w, h);
    c.fillStyle = '#080c12';
    c.fillRect(0, 0, w, h);

    const hubX = 92, hubY = h / 2;
    for (const ln of layout) {
      c.beginPath();
      c.moveTo(hubX + 46, hubY);
      c.bezierCurveTo(w * 0.38, hubY, w * 0.58, ln.y, ln.x - 8, ln.y);
      c.strokeStyle = ln.node.color + '55';
      c.lineWidth = ln.node.status === 'working' || ln.node.compiling ? 3 : 1.5;
      c.stroke();
    }

    c.beginPath();
    c.arc(hubX, hubY, 44, 0, Math.PI * 2);
    c.fillStyle = '#101826';
    c.fill();
    c.strokeStyle = '#5eead4';
    c.lineWidth = 2;
    c.stroke();
    c.fillStyle = '#eef3fb';
    c.font = '700 16px Segoe UI, system-ui, sans-serif';
    c.textAlign = 'center';
    c.fillText(d.job ? `Job ${d.job}` : 'Idle', hubX, hubY - 6);
    c.fillStyle = '#8b9bb0';
    c.font = '12px Segoe UI, system-ui, sans-serif';
    c.fillText(d.tiles ? `${d.tiles} tiles` : 'waiting', hubX, hubY + 14);

    for (const ln of layout) {
      const n = ln.node;
      c.beginPath();
      const compiling = n.compiling || (compileUntil.get(n.name) || 0) > now;
      c.roundRect(ln.x, ln.y - 26, 210, 52, 12);
      c.fillStyle = '#10151d';
      c.fill();
      c.strokeStyle = compiling ? '#fbbf24' : n.color;
      c.lineWidth = compiling || n.status === 'working' ? 2.5 : 1.2;
      c.stroke();
      c.fillStyle = '#eef3fb';
      c.font = '700 13px Segoe UI, system-ui, sans-serif';
      c.textAlign = 'left';
      c.fillText(n.name, ln.x + 12, ln.y - 4);
      c.fillStyle = compiling ? '#fbbf24' : '#8b9bb0';
      c.font = '11px Segoe UI, system-ui, sans-serif';
      c.fillText(compiling ? `${n.backend} · JIT compile` : n.backend, ln.x + 12, ln.y + 14);
      const mark = verdictUntil.get(n.name);
      if (mark && mark.until > now) {
        c.fillStyle = mark.verdict === 'fail' ? '#fb7185' : '#5eead4';
        c.font = '700 13px Segoe UI, system-ui, sans-serif';
        c.textAlign = 'right';
        c.fillText(mark.verdict === 'fail' ? 'FAIL' : 'PASS', ln.x - 28, ln.y + 4);
      }
    }

    const alive = [];
    for (const f of flights) {
      const t = Math.min(1, (now - f.born) / f.life);
      if (t >= 1) continue;
      alive.push(f);
      const u = ease(t);
      const x0 = f.dir === 'out' ? hubX + 46 : f.ln.x;
      const y0 = f.dir === 'out' ? hubY : f.ln.y;
      const x1 = f.dir === 'out' ? f.ln.x : hubX + 46;
      const y1 = f.dir === 'out' ? f.ln.y : hubY;
      const x = x0 + (x1 - x0) * u;
      const y = y0 + (y1 - y0) * u - Math.sin(u * Math.PI) * 28;
      c.beginPath();
      c.arc(x, y, 8, 0, Math.PI * 2);
      c.fillStyle = f.dir === 'back' && f.verdict === 'fail' ? '#fb7185' : f.color;
      c.fill();
    }
    flights.length = 0;
    flights.push(...alive);

    const livePulses = [];
    for (const p of pulses) {
      const t = (now - p.born) / p.life;
      if (t >= 1) continue;
      livePulses.push(p);
      if (p.kind === 'job') {
        c.beginPath();
        c.arc(hubX, hubY, 44 + t * 28, 0, Math.PI * 2);
        c.strokeStyle = `rgba(94,234,212,${1 - t})`;
        c.lineWidth = 2;
        c.stroke();
      }
    }
    pulses.length = 0;
    pulses.push(...livePulses);
  }

  function loop(now) {
    drawStage(now);
    requestAnimationFrame(loop);
  }

  function draw(d) {
    latest = d;
    const live = d.nodes.filter((n) => n.status !== 'lost');
    const totalRate = d.nodes.reduce((a, n) => a + (n.jobs_per_s || 0), 0);
    const ok = d.nodes.reduce((a, n) => a + n.witness_pass, 0);
    const bad = d.nodes.reduce((a, n) => a + n.witness_fail, 0);
    text($('about'), d.job_state === 'running' ? `Job ${d.job} · ${d.done} of ${d.tiles} tiles` : (d.job ? `Job ${d.job} ${d.job_state}` : 'Waiting for work'));
    text($('k-nodes'), live.length);
    text($('k-rate'), rate(totalRate));
    text($('k-done'), d.done);
    text($('k-wit'), pct(ok + bad ? ok / (ok + bad) : null));
    const trust = $('trust');
    const verdict = d.trust || (d.job_state === 'running' ? 'running' : '');
    text(trust, verdict ? `Witness ${verdict}` : 'Witness —');
    trust.className = 'trust' + (verdict === 'AGREE' ? ' agree' : verdict === 'DISAGREE' ? ' disagree' : '');
    $('progress').style.width = `${Math.round((d.progress || 0) * 100)}%`;
    const names = new Set(d.nodes.map((n) => n.name));
    for (const [name, el] of cards) if (!names.has(name)) { el.remove(); cards.delete(name); }
    d.nodes.forEach(card);
    grid(d);
    feed(d);
    const canvas = $('stage');
    if (canvas) {
      const { w, h } = { w: canvas.clientWidth || 1200, h: canvas.clientHeight || 460 };
      spawn(d, takeEvents(d), lanes(d.nodes, w, h));
    }
    if (!stageReady) {
      stageReady = true;
      requestAnimationFrame(loop);
    }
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
