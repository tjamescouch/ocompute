// The cluster at a glance. Reads /state once a second and changes only what
// differs, so an open row, a text selection or the focus survives each update.
'use strict';
const HEAT = { normal: ['good', 'Normal'], warm: ['warn', 'Warm'], hot: ['bad', 'Hot'], throttled: ['bad', 'Slowed by heat'] };
(() => {
  const { $, el } = ui;
  const ADDRESS = `${location.origin}/#room=${ui.room}`;
  const ANSWER = {
    AGREE: ['good', 'Checked'], PARTIAL: ['warn', 'Partly checked'], UNVERIFIED: ['', 'Not checked'], DISAGREE: ['bad', 'Check failed'],
    'NOT-CONVERGED': ['warn', 'Did not converge'], PURE: ['', 'Nothing to check'],
  };
  const STATE = { running: ['busy', 'Running'], done: ['good', 'Done'], failed: ['bad', 'Failed'] };
  const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

  const text = (n, s) => { if (n.textContent !== String(s)) n.textContent = s; };
  const attr = (n, k, v) => { if (n.getAttribute(k) !== String(v)) n.setAttribute(k, v); };
  const show = (n, yes) => { if (n.hidden === yes) n.hidden = !yes; };
  const state = (n, [kind, word]) => { attr(n, 'class', `state ${kind}`); text(n, word); };

  // Keep one node per item, in order, moving a node only when its place changed.
  function sync(box, items, key, make, update, first = null) {
    const old = new Map([...box.children].filter((n) => n.dataset.key).map((n) => [n.dataset.key, n]));
    let at = first ? first.nextElementSibling : box.firstElementChild;
    for (const it of items) {
      const k = String(key(it));
      let n = old.get(k);
      old.delete(k);
      if (!n) { n = make(it); n.dataset.key = k; }
      while (at && old.has(at.dataset.key) && !items.some((x) => String(key(x)) === at.dataset.key)) { const gone = at; at = at.nextElementSibling; old.delete(gone.dataset.key); gone.remove(); }
      if (n === at) at = at.nextElementSibling;
      else box.insertBefore(n, at);
      update(n, it);
    }
    for (const n of old.values()) n.remove();
  }

  const part = (n, name) => n.querySelector(`[data-p="${name}"]`);
  const bar = () => el('div', { class: 'bar', 'aria-hidden': 'true' }, el('i'));
  const fill = (n, share) => { const w = `${Math.max(0, Math.min(1, share)) * 100}%`, i = n.querySelector('.bar i'); if (i.dataset.w !== w) { i.dataset.w = w; i.style.width = w; } };

  // ---- jobs

  function makeJob(j) {
    const id = `job-${j.id}`;
    const open = el('button', { class: 'open', type: 'button', 'aria-expanded': 'false', 'aria-controls': id }, `Job ${j.id}`);
    const detail = el('tr', { class: 'detail', id, hidden: '' }, el('td', { colspan: 6, 'data-p': 'detail' }));
    open.addEventListener('click', () => { detail.hidden = !detail.hidden; open.setAttribute('aria-expanded', String(!detail.hidden)); });
    return el('tbody', {},
      el('tr', {}, el('td', {}, open), el('td', {}, el('span', { 'data-p': 'state' })), el('td', { class: 'wide', 'data-p': 'where' }),
        el('td', { class: 'time num', 'data-p': 'time' }, el('span', { 'data-p': 'ms' }), bar()),
        el('td', { class: 'wide' }, el('span', { 'data-p': 'trust' })), el('td', { class: 'right num soft wide', 'data-p': 'ago' })),
      detail);
  }

  const took = (j) => j.ms ?? j.ago_s * 1000;
  const targets = (j) => [...new Set(j.stages.map((s) => s.target))];

  function updateJob(n, j, longest) {
    state(part(n, 'state'), STATE[j.state] || ['', j.state]);
    text(part(n, 'where'), targets(j).join(', ') || (j.state === 'running' ? 'In progress' : '–'));
    text(part(n, 'ms'), ui.ms(took(j)));
    attr(part(n, 'time'), 'title', `${ui.ms(took(j))}. The bar compares it with the longest job listed, ${ui.ms(longest)}.`);
    fill(part(n, 'time'), longest ? took(j) / longest : 0);
    const answer = j.state === 'done' && j.trust ? ANSWER[j.trust] || ['', j.trust] : ['', '–'];
    state(part(n, 'trust'), answer);
    if (answer[1] === '–') attr(part(n, 'trust'), 'class', 'soft');
    if (j.trust) attr(part(n, 'trust'), 'title', j.trust);
    text(part(n, 'ago'), `${ui.age(j.ago_s)} ago`);
    const box = part(n, 'detail'), sig = JSON.stringify([j.state, j.error, j.trust, j.stages]);
    if (box.dataset.sig === sig) return;
    box.dataset.sig = sig;
    box.replaceChildren(...detailOf(j));
  }

  function detailOf(j) {
    const out = [];
    if (j.state === 'done' && j.trust) out.push(el('p', { class: 'narrow soft small' }, `Ran on ${targets(j).join(', ') || 'nothing'}. Answer: ${(ANSWER[j.trust] || ['', j.trust])[1].toLowerCase()}.`));
    if (j.error) out.push(el('p', { class: 'error small' }, j.error));
    j.stages.forEach((s, i) => {
      const facts = [s.device, s.shard && `shard ${s.shard}`, s.cached ? 'kernel reused' : 'kernel compiled for this run'].filter(Boolean).join(', ');
      out.push(el('div', { class: 'stage small' },
        el('div', { class: 'line' }, el('b', {}, `${i + 1}. ${s.target}`), el('span', { class: 'num' }, ui.ms(s.ms))),
        el('p', { class: 'soft' }, facts),
        ...(s.hops || []).map((h) => el('p', { class: 'mono' }, h)),
        ...(s.notes || []).map((t) => el('p', {}, t))));
    });
    if (!out.length) out.push(el('p', { class: 'soft small' }, j.state === 'running' ? 'Details appear when the job finishes.' : 'No stage was recorded.'));
    return out;
  }

  // ---- the other panels

  const makeRow = () => el('li', {}, el('div', { class: 'line' }, el('span', { 'data-p': 'name' }), el('span', { 'data-p': 'state' })), el('p', { class: 'soft small', 'data-p': 'note' }));
  function updateRow(n, name, s, note) {
    text(part(n, 'name'), name);
    state(part(n, 'state'), s);
    text(part(n, 'note'), note);
    show(part(n, 'note'), Boolean(note));
  }

  function drawTabs(d) {
    show($('no-tabs'), !d.peers.length);
    show($('tabs'), d.peers.length > 0);
    $('ring').style.display = d.peers.length ? '' : 'none';
    const word = (p) => (d.now?.peer === p.id ? ['busy', 'Working'] : p.cadence < 0.5 ? ['warn', 'Slowed by browser'] : p.in_ring ? ['good', 'Ready'] : ['', 'Connecting']);
    const nodes = d.peers.map((p) => ({ id: p.id, busy: d.now?.peer === p.id, away: !p.in_ring, title: `Tab ${p.id}: ${p.adapter}, ${word(p)[1].toLowerCase()}` }));
    const pairs = new Map(d.peers.flatMap((p) => p.links.map((q) => [Math.min(p.id, q), Math.max(p.id, q)])).map((x) => [x.join(), x]));
    const sig = JSON.stringify([nodes, [...pairs.keys()]]);
    if ($('ring').dataset.sig !== sig) { $('ring').dataset.sig = sig; ui.ring($('ring'), nodes, [...pairs.values()]); }
    sync($('tabs'), d.peers, (p) => p.id, makeRow, (n, p) => updateRow(n, `Tab ${p.id}`, word(p),
      [p.gpu ? p.adapter : 'no WebGPU, computing in JavaScript', `about ${ui.ops(p.ops_per_s)}`, `${plural(p.stages, 'stage')} run`, `joined ${ui.age(p.joined_s)} ago`].join(', ')));
  }

  function drawTargets(d) {
    const ready = d.targets.filter((t) => t.available), off = d.targets.filter((t) => t.available === false), wait = d.targets.filter((t) => t.available === null);
    sync($('ready'), [...ready, ...wait], (t) => t.name, makeRow, (n, t) => updateRow(n, t.name, t.available ? ['good', 'Ready'] : ['', 'Checking'], t.device));
    show($('off-box'), off.length > 0);
    text($('off-title'), `${off.length} unavailable`);
    sync($('off'), off, (t) => t.name, makeRow, (n, t) => updateRow(n, t.name, ['', 'Unavailable'], t.reason));
    text($('t-targets'), ready.length);
    text($('t-targets-note'), wait.length ? `still checking ${wait.length}` : `of ${d.targets.length} known`);
    return { ready, wait };
  }

  function drawMachines(d) {
    show($('no-machines'), !d.machines.length);
    show($('machines'), d.machines.length > 0);
    sync($('machines').tBodies[0], d.machines, (m) => m.name,
      () => el('tr', {}, el('td', { 'data-p': 'name' }), el('td', { class: 'time num', 'data-p': 'load' }, el('span', { 'data-p': 'pct' }), bar()), el('td', { class: 'num', 'data-p': 'mem' }), el('td', {}, el('span', { 'data-p': 'heat' }))),
      (n, m) => {
        text(part(n, 'name'), m.name);
        text(part(n, 'pct'), `${Math.round(m.load * 100)}% of ${plural(m.cores, 'core')}`);
        fill(part(n, 'load'), m.load);
        text(part(n, 'mem'), m.mem_free === null ? 'Not reported' : ui.bytes(m.mem_free));
        attr(part(n, 'mem'), 'class', m.mem_free === null ? 'num none' : 'num');
        state(part(n, 'heat'), HEAT[m.thermal] || ['', 'Not reported']);
      });
  }

  function draw(d) {
    text($('about'), `${d.host}, version ${d.version}, up ${ui.age(d.uptime_s)}`);
    const { ready, wait } = drawTargets(d);
    const running = d.jobs.filter((j) => j.state === 'running'), done = d.jobs.filter((j) => j.state === 'done'), failed = d.jobs.filter((j) => j.state === 'failed');
    state($('now'), d.now ? ['busy', `Working on stage ${d.now.stage + 1} of ${d.now.stages} in tab ${d.now.peer}`]
      : running.length ? ['busy', running.length === 1 ? `Running job ${running[0].id}` : `Running ${running.length} jobs`]
        : ready.length ? ['good', 'Ready, nothing is running']
          : wait.length ? ['', 'Checking what can run here'] : ['bad', 'No back end can run a job']);

    const joined = d.peers.filter((p) => p.in_ring).length;
    text($('t-tabs'), joined);
    text($('t-tabs-note'), d.peers.length > joined ? `${d.peers.length - joined} still connecting` : joined ? 'linked to each other' : 'none joined');
    text($('t-jobs'), done.length);
    text($('t-jobs-note'), `${failed.length} failed${d.jobs.length >= 50 ? ', last 50 jobs' : ''}`);
    const times = done.map(took).sort((a, b) => a - b), mid = times.length >> 1;
    text($('t-ms'), times.length ? ui.ms(times.length % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2) : '–');
    text($('t-ms-note'), times.length ? `over ${plural(times.length, 'finished job')}` : 'no finished jobs yet');

    show($('no-jobs'), !d.jobs.length);
    show($('jobs'), d.jobs.length > 0);
    const longest = Math.max(0, ...d.jobs.map(took));
    sync($('jobs'), d.jobs, (j) => j.id, makeJob, (n, j) => updateJob(n, j, longest), $('jobs').tHead);
    drawTabs(d);
    drawMachines(d);
  }

  // ---- polling

  let boot = null, seen = 0, timer = 0, busy = false;
  function trouble(message) {
    show($('banner'), Boolean(message));
    text($('banner'), message || '');
    attr($('data'), 'class', message ? 'stale' : '');
    show($('loading'), !seen && !message);
    if (message && !seen) text($('about'), 'Not connected');
  }

  async function poll() {
    if (busy) return;
    busy = true;
    clearTimeout(timer);
    try {
      const r = await fetch('state', { headers: { 'X-Ring-Token': ui.room }, cache: 'no-store', signal: AbortSignal.timeout(8000) });
      if (r.status === 403) trouble('The key in this address is wrong or missing. Open the full address that ocompute printed, including the part after #.');
      else if (!r.ok) throw new Error(`status ${r.status}`);
      else {
        const d = await r.json();
        boot ??= d.boot;
        if (d.boot !== boot) return location.reload(); // the server restarted: its page may have changed
        seen = performance.now();
        show($('data'), true);
        trouble('');
        queueMicrotask(() => draw(d)); // outside this try: a fault in drawing is not a lost connection
      }
    } catch (e) {
      if (e instanceof TypeError || e.name === 'TimeoutError' || /^status/.test(e.message)) {
        trouble(seen ? `Lost contact with the cluster. This is how it looked ${ui.age((performance.now() - seen) / 1000)} ago. Still trying.` : `No answer from ${location.origin} yet. ocompute may be stopped. Still trying.`);
      } else throw e; // a fault in this page, not in the connection
    } finally {
      busy = false;
      timer = setTimeout(poll, document.hidden ? 5000 : 1000);
    }
  }

  $('join').href = ADDRESS;
  $('copy').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(ADDRESS);
      text($('copy'), 'Copied');
      setTimeout(() => text($('copy'), 'Copy address for a new tab'), 2000);
    } catch { // browsers allow the clipboard only over https or on localhost
      show($('share'), true);
      $('address').value = ADDRESS;
      $('address').focus();
      $('address').select();
    }
  });
  addEventListener('hashchange', () => location.reload());
  document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });
  poll();
})();
