// One peer of a browser ring. The page server introduces peers and hands
// work to the first of them; tensors between peers go over WebRTC only.
"use strict";
const VERSION = new URL(document.currentScript.src).search;
const args = new URLSearchParams(location.hash.slice(1));
const TOKEN = args.get("room") || "";
const QUOTA = { bytes: Number(args.get("maxbytes")) || 2 ** 30, invocations: Number(args.get("maxsteps")) || 1e10, ms: Number(args.get("maxms")) || 60000 };
const SILENT_MS = 6000, CHUNK = 65536, ARRAYS = { uint8: Uint8Array, uint32: Uint32Array, int32: Int32Array, float32: Float32Array, float64: Float64Array };
const peers = new Map();
const kept = new Map();
let me = 0, info = {}, cadence = 1, task = null, status = null;

const LINKS = typeof RTCPeerConnection === "function";

const $ = ui.$;
const events = [];
const log = (s) => { events.unshift(`${new Date().toLocaleTimeString()} ${s}`); events.length = Math.min(events.length, 100); $("log").textContent = events.join("\n"); };
const post = (path, body, raw) => fetch(path, { method: "POST", headers: { "X-Ring-Token": TOKEN, "X-Ring-Peer": String(me) }, body: raw || JSON.stringify(body) });

let savedSpeed = 0.7;
try {
  const s = Number(localStorage.getItem("ocompute_speed"));
  if (s > 0) savedSpeed = s;
} catch (_) {}
ui.bindSpeedControl($("speed-pill"), savedSpeed, "/api/throttle");
ui.bindAddDeviceModal({
  triggers: [$("add-device-btn")],
  modal: $("add-modal"),
  closeBtn: $("add-close"),
  qrBox: $("add-qr"),
  urlEl: $("add-url"),
  copyBtn: $("add-copy"),
  shareUrl: location.href,
});
$("this-device-icon").replaceChildren(ui.deviceIcon("laptop"));

// ---- the screen

const seen = { stages: 0, ms: 0, bytes: 0, recent: [] };
let doing = null;
let ended = false;
function say(tone, word, title, about) {
  $("word").className = `state ${tone}`;
  if ($("word").textContent !== word) $("word").textContent = word;
  if ($("state").textContent !== title) $("state").textContent = title;
  if ($("about").textContent !== about) $("about").textContent = about;
  if ($("this-device-state")) {
    $("this-device-state").className = `state ${tone}`;
    $("this-device-state").textContent = tone === "busy" ? "Working" : tone === "good" ? "Cool & Ready" : word;
  }
  if ($("this-device-icon")) {
    $("this-device-icon").className = `device-icon ${tone === "busy" ? "working" : "ready"}`;
  }
  document.title = `${word} · oCompute`;
}
function show() {
  if (ended || !me) return;
  const near = [...peers.keys()].filter(up), all = [me, ...near].sort((a, b) => a - b), n = all.length;
  if (doing) say("busy", "Working", "Working on a Task", "Keep this page open while your device helps finish this step.");
  else if (!LINKS) say("good", "Cool & Ready", "Cool & Ready", "This device is connected and ready to run tasks automatically.");
  else if (n === 1) say("good", "Cool & Ready", "Cool & Ready", "Keep this page open to lend speed, or add more devices anytime.");
  else say("good", "Cool & Ready", "Cool & Ready", `Connected with ${n - 1} other ${n === 2 ? "device" : "devices"}. Close anytime to disconnect.`);
  ui.ring($("ring"), all.map((id) => ({ id, me: id === me, busy: id === me && !!doing, title: id === me ? `Device ${id} (This one)` : `Device ${id}` })), near.map((id) => [me, id]));
  $("caption").textContent = n === 1 ? `Connected as Device ${me}` : `Device ${me} · Linked with ${n - 1} other${n > 2 ? "s" : ""}`;
  $("nstages").textContent = seen.stages.toLocaleString();
  $("ntime").textContent = seen.ms ? ui.ms(seen.ms) : "0 ms";
  $("nbytes").textContent = ui.bytes(seen.bytes);
}
function ran(job, stage, stages, r, bytes) {
  if (!r.error) { seen.stages++; seen.ms += r.ms; seen.bytes += bytes; }
  seen.recent = [{ job, stage, stages, r, bytes }, ...seen.recent].slice(0, 8);
  $("none").hidden = true;
  $("recent").hidden = false;
  $("rows").replaceChildren(...seen.recent.map((x) => ui.el("tr", {}, ui.el("td", {}, String(x.job)), ui.el("td", {}, `${x.stage + 1} of ${x.stages}`),
    ui.el("td", { title: x.r.error || x.r.note || null }, x.r.error ? ui.el("span", { class: "state bad" }, "Stopped") : x.r.kind === "webgpu" ? "GPU" : "JavaScript"),
    ui.el("td", { class: "r" }, ui.bytes(x.bytes)), ui.el("td", { class: "r" }, x.r.error ? "" : ui.ms(x.r.ms)))));
}
function introduce() {
  const friendly = ui.friendlyDevice(navigator.userAgent, info.adapter || "");
  $("this-device-name").textContent = `${friendly.name} (This Device)`;
  $("this-device-sub").textContent = info.gpu && info.adapter ? info.adapter : friendly.sub;
  $("this-device-icon").replaceChildren(ui.deviceIcon(friendly.kind));

  $("device").textContent = info.gpu ? info.adapter : "Processor";
  $("how").textContent = info.gpu ? "WebGPU graphics acceleration"
    : args.get("gpu") === "off" ? "JavaScript (GPU disabled in URL)"
      : "JavaScript engine";
  $("speedname").hidden = $("speed").hidden = info.gpu;
  if (!info.gpu) $("speed").textContent = `About ${ui.ops(info.jsOps)}`;
  $("facts").hidden = $("figure").hidden = false;
  $("copy").hidden = !navigator.clipboard;
}
function end(tone, word, title, about) {
  ended = true;
  $("figure").hidden = $("copy").hidden = true;
  $("totals").hidden = $("work").hidden = !me;
  say(tone, word, title, about);
}
function reconnect() {
  end("warn", "Reconnecting", "Reconnecting…", "Waiting for oCompute. This page reconnects automatically as soon as it is back.");
  setInterval(async () => {
    try { if ((await fetch("./", { cache: "no-store" })).ok) location.reload(); } catch { /* not back yet */ }
  }, 2000);
}
$("dash").href = `dashboard#room=${encodeURIComponent(TOKEN)}`;
$("copy").onclick = async () => {
  const lbl = $("copy-label") || $("copy");
  try { await navigator.clipboard.writeText(location.href); lbl.textContent = "Link Copied"; } catch { lbl.textContent = "Copy from the address bar"; }
  setTimeout(() => { lbl.textContent = "Copy Link for Another Device"; }, 2000);
};
addEventListener("hashchange", () => location.reload());

// ---- frames: the same format as ocompute/wire.py

function pack(head, arrays) {
  const h = new TextEncoder().encode(JSON.stringify({ ...head, arrays: arrays.map((a) => ({ dtype: a.type, shape: a.shape })) }));
  const out = new Uint8Array(4 + h.length + arrays.reduce((n, a) => n + a.data.byteLength, 0));
  new DataView(out.buffer).setUint32(0, h.length, true);
  out.set(h, 4);
  let at = 4 + h.length;
  for (const a of arrays) { out.set(new Uint8Array(a.data.buffer, a.data.byteOffset, a.data.byteLength), at); at += a.data.byteLength; }
  return out;
}

function unpack(buf) {
  const n = new DataView(buf).getUint32(0, true), head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  let at = 4 + n;
  const arrays = head.arrays.map((a) => {
    const T = ARRAYS[a.dtype], len = a.shape.reduce((x, y) => x * y, 1) * T.BYTES_PER_ELEMENT;
    if (at + len > buf.byteLength) throw new Error('truncated frame');
    const data = new T(buf.slice(at, at + len));
    at += len;
    return { type: a.dtype, shape: a.shape, data };
  });
  return [head, arrays];
}

// ---- compute, off the main thread so heartbeats go on

let worker = null, calls = new Map(), next = 1;
function startWorker() {
  worker = new Worker(`worker.js${VERSION}`);
  worker.onmessage = ({ data: m }) => { calls.get(m.id)?.(m); calls.delete(m.id); };
  worker.onerror = (e) => { for (const f of calls.values()) f({ error: `worker: ${e.message}` }); calls.clear(); };
  return ask({ init: true, gpu: args.get('gpu') !== 'off' });
}
function ask(m, ms = 0) {
  return new Promise((done) => {
    const id = next++;
    const t = ms && setTimeout(async () => {
      worker.terminate();
      calls.clear();
      await startWorker();
      done({ error: `quota: the stage ran longer than this peer's ${ms} ms` });
    }, ms);
    calls.set(id, (r) => { clearTimeout(t); done(r); });
    worker.postMessage({ ...m, id });
  });
}

// ---- links

function link(id, offer) {
  const pc = new RTCPeerConnection({ iceServers: [] }); // no STUN: addresses stay on this network
  const p = { pc, data: null, ctl: null, last: performance.now(), parts: [], want: 0, got: 0, queue: Promise.resolve() };
  peers.set(id, p);
  const attach = (ch) => {
    ch.binaryType = 'arraybuffer';
    if (ch.label === 'ctl') {
      p.ctl = ch;
      ch.onmessage = (e) => { p.last = performance.now(); control(id, JSON.parse(e.data)); };
    } else {
      p.data = ch;
      ch.bufferedAmountLowThreshold = 1 << 20;
      ch.onmessage = (e) => { p.last = performance.now(); receive(p, e.data); };
    }
    ch.onopen = show;
    ch.onclose = () => drop(id, 'left');
  };
  pc.ondatachannel = (e) => attach(e.channel);
  pc.onconnectionstatechange = () => { if (['failed', 'closed'].includes(pc.connectionState)) drop(id, 'lost'); };
  if (offer) { attach(pc.createDataChannel('data')); attach(pc.createDataChannel('ctl')); }
  return p;
}
const gathered = (pc) => new Promise((done) => {
  if (pc.iceGatheringState === 'complete') return done();
  pc.onicegatheringstatechange = () => { if (pc.iceGatheringState === 'complete') done(); };
  setTimeout(done, 3000);
});
async function offerTo(id) {
  const { pc } = link(id, true);
  await pc.setLocalDescription(await pc.createOffer());
  await gathered(pc);
  await post('signal', { to: id, type: 'offer', sdp: pc.localDescription.sdp });
}
async function signalled(m) {
  if (m.type === 'offer') {
    const { pc } = link(m.from, false);
    await pc.setRemoteDescription({ type: 'offer', sdp: m.sdp });
    await pc.setLocalDescription(await pc.createAnswer());
    await gathered(pc);
    await post('signal', { to: m.from, type: 'answer', sdp: pc.localDescription.sdp });
  } else await peers.get(m.from)?.pc.setRemoteDescription({ type: 'answer', sdp: m.sdp });
}
const up = (id) => id === me || (peers.has(id) && peers.get(id).data?.readyState === 'open' && peers.get(id).ctl?.readyState === 'open');
function drop(id, why) {
  const p = peers.get(id);
  if (!p) return;
  peers.delete(id);
  p.pc.close();
  log(`peer ${id} ${why}`);
  show();
  lost(id);
}
const tell = (id, m) => (id === me ? control(me, m) : up(id) && peers.get(id).ctl.send(JSON.stringify(m)));

function receive(p, d) {
  if (typeof d === 'string') { p.want = Number(d); p.got = 0; p.parts = []; return; }
  if (p.want > QUOTA.bytes) return;
  p.parts.push(d);
  p.got += d.byteLength;
  if (p.got < p.want) return;
  const all = new Uint8Array(p.got);
  let at = 0;
  for (const part of p.parts) { all.set(new Uint8Array(part), at); at += part.byteLength; }
  p.parts = [];
  arrived(all.buffer);
}
function send(id, bytes) {
  if (id === me) return arrived(bytes.buffer);
  const p = peers.get(id);
  if (!p) return;
  p.queue = p.queue.then(async () => {
    p.data.send(String(bytes.length));
    for (let at = 0; at < bytes.length; at += CHUNK) {
      if (p.data.bufferedAmount > 8 << 20) await new Promise((r) => { p.data.onbufferedamountlow = r; });
      p.data.send(bytes.subarray(at, at + CHUNK));
    }
  }).catch(() => drop(id, 'lost'));
}

// ---- the ring

// The peer for a stage: the planned one, or the next one round that is up.
function pick(plan, stage, dead) {
  const n = plan.ring.length, from = plan.ring.indexOf(plan.place[stage]);
  for (let k = 0; k < n; k++) { const id = plan.ring[(from + k) % n]; if (up(id) && !dead.includes(id)) return id; }
  return me;
}
function forward(plan, stage, epoch, dead, arrays, record) {
  const frame = pack({ t: 'stage', plan, stage, epoch, dead }, arrays), to = pick(plan, stage, dead);
  kept.set(`${plan.job}:${stage}`, arrays);
  tell(plan.ring[0], { t: 'progress', job: plan.job, epoch, stage, peer: to, holder: me, record });
  send(to, frame);
}
async function arrived(buf) {
  const [m, arrays] = unpack(buf);
  if (m.t === 'final') return finish(m, arrays);
  const { plan, stage, epoch, dead } = m, root = plan.ring[0], s = plan.stages[stage];
  tell(root, { t: 'started', job: plan.job, epoch, stage, peer: me });
  log(`job ${plan.job}: stage ${stage + 1} of ${plan.stages.length}`);
  const bytes = arrays.reduce((n, a) => n + a.data.byteLength, 0), mine = doing = { job: plan.job, stage, stages: plan.stages.length };
  show();
  const r = await ask({ stage: s, arrays: arrays.map((a) => a.data), quota: QUOTA }, QUOTA.ms);
  if (doing === mine) doing = null;
  ran(plan.job, stage, plan.stages.length, r, bytes);
  if (r.error) log(`job ${plan.job}: stage ${stage + 1} failed: ${r.error}`);
  show();
  if (r.error) return tell(root, { t: 'failed', job: plan.job, epoch, stage, peer: me, error: r.error });
  const out = r.out.map((data, i) => ({ type: s.gives[i].dtype, shape: s.gives[i].shape, data }));
  const record = { stage, peer: me, kind: r.kind, note: r.note, ms: r.ms, device: r.kind === 'webgpu' ? info.adapter : 'javascript', in_bytes: bytes };
  if (stage + 1 < plan.stages.length) return forward(plan, stage + 1, epoch, dead, out, record);
  send(root, pack({ t: 'final', job: plan.job, record }, out));
}
function control(from, m) {
  if (m.t === 'resend') {
    const a = kept.get(`${m.plan.job}:${m.stage}`);
    if (a) forward(m.plan, m.stage, m.epoch, m.dead, a, null);
  } else if (m.t === 'done') {
    for (const k of kept.keys()) if (k.startsWith(`${m.job}:`)) kept.delete(k);
  } else if (task && m.job === task.plan.job && m.epoch === task.epoch) {
    if (m.t === 'progress') {
      if (m.record) task.records.push(m.record);
      task.holders[m.stage] = m.holder;
      task.now = { stage: m.stage, peer: m.peer, started: false };
      status = { job: m.job, stage: m.stage, peer: m.peer };
    } else if (m.t === 'started' && m.stage === task.now.stage) task.now.started = true;
    else if (m.t === 'failed') settle({ error: `stage ${m.stage} on peer ${m.peer}: ${m.error}` }, []);
    // The peer may have gone between planning this hop and reporting it.
    if (task && !up(task.now.peer)) lost(task.now.peer);
  }
}
// Only the first peer supervises. It splices a lost peer out and restarts from
// the newest boundary buffer that a surviving peer still holds.
function lost(id) {
  if (!task) return;
  const { now, holders, plan, dead } = task;
  if (!dead.includes(id)) dead.push(id);
  if (now.peer !== id && (now.started || holders[now.stage] !== id)) return;
  let s = now.stage;
  while (s > 0 && !up(holders[s])) s--;
  task.epoch++;
  task.healed++;
  task.records = task.records.filter((r) => r.stage < s);
  log(`peer ${id} dropped out; resuming at stage ${s + 1}`);
  if (s === 0) holders[0] = me;
  task.now = { stage: s, peer: pick(plan, s, dead), started: false };
  tell(holders[s], { t: 'resend', plan, stage: s, epoch: task.epoch, dead });
}
async function begin(job) {
  const r = await fetch(`job?id=${job}`, { headers: { 'X-Ring-Token': TOKEN, 'X-Ring-Peer': String(me) } });
  if (!r.ok) return;
  const [plan, arrays] = unpack(await r.arrayBuffer());
  delete plan.arrays;
  task = { plan, epoch: 0, healed: 0, records: [], holders: [me], dead: [], now: { stage: 0, peer: me, started: false }, t: performance.now() };
  forward(plan, 0, 0, [], arrays, null);
}
function finish(m, arrays) {
  if (!task || m.job !== task.plan.job) return;
  task.records.push(m.record);
  settle({ records: task.records, healed: task.healed, ms: performance.now() - task.t }, arrays);
}
function settle(head, arrays) {
  const job = task.plan.job;
  task = status = null;
  for (const id of [me, ...peers.keys()]) tell(id, { t: 'done', job });
  post(`result?id=${job}`, null, pack(head, arrays));
}

// ---- life

async function main() {
  info = { ...(await startWorker()).info, links: LINKS };
  introduce();
  let r;
  try { r = await post('join', { info }); } catch { return reconnect(); }
  if (r.status === 503) {
    end('warn', 'Ring full', 'The ring is full', 'It has all the tabs it can take. This one tries again every 10 seconds.');
    return setTimeout(() => location.reload(), 10000);
  }
  if (!r.ok) return end('bad', 'Refused', 'The ring refused this tab', `The room key in this address is missing or wrong (${r.status}). Open the full address ocompute printed.`);
  const j = await r.json();
  me = j.id;
  log(`joined as peer ${me}`);
  show();
  let last = performance.now();
  setInterval(() => {
    const t = performance.now();
    cadence = 0.7 * cadence + 0.3 * Math.min(1, 1000 / (t - last));
    last = t;
    for (const [id, p] of [...peers]) {
      if (p.ctl && t - p.last > SILENT_MS) drop(id, 'went silent');
      else if (up(id)) p.ctl.send('{"t":"ping"}');
    }
  }, 1000);
  for (const id of j.peers) offerTo(id).catch((e) => log(String(e)));
  for (let misses = 0, boot = null; misses < 5;) {
    try {
      const a = await post('poll', { cadence, links: [...peers.keys()].filter(up), status, boot });
      if (!a.ok) break;
      const m = await a.json();
      misses = 0;
      boot = m.boot ?? null;
      for (const s of m.signals) signalled(s).catch((e) => log(String(e)));
      if (m.job) begin(m.job).catch((e) => log(String(e)));
    } catch (e) { misses++; await new Promise((f) => setTimeout(f, 500)); }
  }
  reconnect();
}
main();
