// Apple HIG Dashboard for oCompute. Updates only changed DOM nodes once a second.
"use strict";
const HEAT = { normal: ["good", "Cool & Ready"], warm: ["warn", "Warm"], hot: ["bad", "Warm · Resting"], throttled: ["bad", "Cooling Down"] };
(() => {
  const { $, el } = ui;
  const ADDRESS = `${location.origin}/#room=${ui.room}`;
  const SHARE_URL = location.hostname === "127.0.0.1" || location.hostname === "localhost"
    ? ADDRESS
    : (location.port && location.port !== "80" ? ADDRESS : `http://${location.hostname}`);

  const ANSWER = {
    AGREE: ["good", "Verified"], PARTIAL: ["warn", "Partly verified"], UNVERIFIED: ["", "Standard"], DISAGREE: ["bad", "Mismatch"],
    "NOT-CONVERGED": ["warn", "Incomplete"], PURE: ["", "Exact"],
  };
  const STATE = { running: ["busy", "Working"], done: ["good", "Completed"], failed: ["bad", "Stopped"] };
  const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

  const text = (n, s) => { if (n && n.textContent !== String(s)) n.textContent = s; };
  const attr = (n, k, v) => { if (n && n.getAttribute(k) !== String(v)) n.setAttribute(k, v); };
  const show = (n, yes) => { if (n && n.hidden === yes) n.hidden = !yes; };
  const state = (n, [kind, word]) => { if (n) { attr(n, "class", `state ${kind}`); text(n, word); } };

  function sync(box, items, key, make, update, first = null) {
    const old = new Map([...box.children].filter((n) => n.dataset.key).map((n) => [n.dataset.key, n]));
    let at = first ? first.nextElementSibling : box.firstElementChild;
    for (const it of items) {
      const k = String(key(it));
      let n = old.get(k);
      old.delete(k);
      if (!n) { n = make(it); n.dataset.key = k; }
      while (at && old.has(at.dataset.key) && !items.some((x) => String(key(x)) === at.dataset.key)) {
        const gone = at;
        at = at.nextElementSibling;
        old.delete(gone.dataset.key);
        gone.remove();
      }
      if (n === at) at = at.nextElementSibling;
      else box.insertBefore(n, at);
      update(n, it);
    }
    for (const n of old.values()) n.remove();
  }

  const part = (n, name) => n.querySelector(`[data-p="${name}"]`);
  const bar = () => el("div", { class: "bar", "aria-hidden": "true" }, el("i"));
  const fill = (n, share) => {
    const w = `${Math.max(0, Math.min(1, share)) * 100}%`, i = n.querySelector(".bar i");
    if (i && i.dataset.w !== w) { i.dataset.w = w; i.style.width = w; }
  };

  let savedSpeed = 0.7;
  try {
    const s = Number(localStorage.getItem("ocompute_speed"));
    if (s > 0) savedSpeed = s;
  } catch (_) {}
  ui.bindSpeedControl($("speed-pill"), savedSpeed, "/api/throttle");

  const modalCtl = ui.bindAddDeviceModal({
    triggers: [$("add-device-btn")],
    modal: $("add-modal"),
    closeBtn: $("add-close"),
    qrBox: $("add-qr"),
    urlEl: $("add-url"),
    copyBtn: $("add-copy"),
    shareUrl: SHARE_URL,
  });

  // ---- AirDrop / Home-app style Devices cards

  function makeDeviceCard(item) {
    if (item.isAddCard) {
      const btn = el("button", { type: "button", class: "device-card device-add-card" },
        el("div", { class: "device-icon" }, ui.deviceIcon("plus")),
        el("div", { class: "device-meta" },
          el("div", { class: "device-title" }, "Add a Device"),
          el("div", { class: "device-sub" }, "Mac, iPhone, iPad, or PS5")));
      btn.addEventListener("click", () => modalCtl && modalCtl.open());
      return btn;
    }
    return el("div", { class: "device-card" },
      el("div", { class: "device-icon ready", "data-p": "icon" }, ui.deviceIcon(item.kind)),
      el("div", { class: "device-meta" },
        el("div", { class: "device-title", "data-p": "title" }),
        el("div", { class: "device-sub", "data-p": "sub" }),
        el("div", { class: "device-state" }, el("span", { "data-p": "st" }))));
  }

  function drawDevices(d, running) {
    const cards = [];
    const metalTarget = d.targets.find((t) => t.name === "metal" && t.available);
    for (const m of d.machines) {
      const info = ui.friendlyDevice(m.name, metalTarget?.device || "");
      const busy = running.length > 0 && !d.now;
      const heat = HEAT[m.thermal] || ["good", "Cool & Ready"];
      cards.push({
        key: `m:${m.name}`,
        kind: info.kind,
        name: info.name,
        sub: metalTarget?.device ? metalTarget.device : info.sub,
        tone: busy ? "busy" : heat[0],
        word: busy ? "Working" : heat[1],
      });
    }
    for (const p of d.peers) {
      const info = ui.friendlyDevice(p.adapter, p.gpu ? "WebGPU" : "Browser");
      const busy = d.now?.peer === p.id;
      cards.push({
        key: `p:${p.id}`,
        kind: info.kind,
        name: d.peers.length > 1 ? `${info.name} #${p.id}` : info.name,
        sub: p.gpu && p.adapter ? p.adapter : "Browser Worker",
        tone: busy ? "busy" : p.in_ring ? "good" : "warn",
        word: busy ? "Working" : p.in_ring ? "Cool & Ready" : "Connecting…",
      });
    }
    text($("device-count"), plural(cards.length, "device") + " connected");
    cards.push({ key: "add-card", isAddCard: true });
    sync($("device-grid"), cards, (c) => c.key, makeDeviceCard, (n, c) => {
      if (c.isAddCard) return;
      text(part(n, "title"), c.name);
      text(part(n, "sub"), c.sub);
      state(part(n, "st"), [c.tone, c.word]);
      attr(part(n, "icon"), "class", `device-icon ${c.tone === "busy" ? "working" : "ready"}`);
    });
  }

  // ---- jobs (Details disclosure)

  function makeJob(j) {
    const id = `job-${j.id}`;
    const open = el("button", { class: "open", type: "button", "aria-expanded": "false", "aria-controls": id }, `Task ${j.id}`);
    const detail = el("tr", { class: "detail", id, hidden: "" }, el("td", { colspan: 6, "data-p": "detail" }));
    open.addEventListener("click", () => { detail.hidden = !detail.hidden; open.setAttribute("aria-expanded", String(!detail.hidden)); });
    return el("tbody", {},
      el("tr", {}, el("td", {}, open), el("td", {}, el("span", { "data-p": "state" })), el("td", { class: "wide", "data-p": "where" }),
        el("td", { class: "time num", "data-p": "time" }, el("span", { "data-p": "ms" }), bar()),
        el("td", { class: "wide" }, el("span", { "data-p": "trust" })), el("td", { class: "right num soft wide", "data-p": "ago" })),
      detail);
  }

  const took = (j) => j.ms ?? j.ago_s * 1000;
  const targets = (j) => [...new Set(j.stages.map((s) => s.target))];

  function updateJob(n, j, longest) {
    state(part(n, "state"), STATE[j.state] || ["", j.state]);
    text(part(n, "where"), targets(j).join(", ") || (j.state === "running" ? "In progress" : "–"));
    text(part(n, "ms"), ui.ms(took(j)));
    attr(part(n, "time"), "title", `${ui.ms(took(j))}`);
    fill(part(n, "time"), longest ? took(j) / longest : 0);
    const answer = j.state === "done" && j.trust ? ANSWER[j.trust] || ["", j.trust] : ["", "–"];
    state(part(n, "trust"), answer);
    if (answer[1] === "–") attr(part(n, "trust"), "class", "soft");
    if (j.trust) attr(part(n, "trust"), "title", j.trust);
    text(part(n, "ago"), `${ui.age(j.ago_s)} ago`);
    const box = part(n, "detail"), sig = JSON.stringify([j.state, j.error, j.trust, j.stages]);
    if (box.dataset.sig === sig) return;
    box.dataset.sig = sig;
    box.replaceChildren(...detailOf(j));
  }

  function detailOf(j) {
    const out = [];
    if (j.state === "done" && j.trust) out.push(el("p", { class: "narrow soft small" }, `Ran on ${targets(j).join(", ") || "local device"}.`));
    if (j.error) out.push(el("p", { class: "error small" }, j.error));
    j.stages.forEach((s, i) => {
      const facts = [s.device, s.shard && `shard ${s.shard}`, s.cached ? "cached kernel" : "compiled"].filter(Boolean).join(" · ");
      out.push(el("div", { class: "stage small" },
        el("div", { class: "line" }, el("b", {}, `${i + 1}. ${s.target}`), el("span", { class: "num" }, ui.ms(s.ms))),
        el("p", { class: "soft" }, facts),
        ...(s.hops || []).map((h) => el("p", { class: "mono" }, h)),
        ...(s.notes || []).map((t) => el("p", {}, t))));
    });
    if (!out.length) out.push(el("p", { class: "soft small" }, j.state === "running" ? "Details appear when finished." : "No stage details recorded."));
    return out;
  }

  // ---- Details panels

  const makeRow = () => el("li", {}, el("div", { class: "line" }, el("span", { "data-p": "name" }), el("span", { "data-p": "state" })), el("p", { class: "soft small", "data-p": "note" }));
  function updateRow(n, name, s, note) {
    text(part(n, "name"), name);
    state(part(n, "state"), s);
    text(part(n, "note"), note);
    show(part(n, "note"), Boolean(note));
  }

  function drawTabs(d) {
    show($("no-tabs"), !d.peers.length);
    show($("tabs"), d.peers.length > 0);
    $("ring").style.display = d.peers.length ? "" : "none";
    const word = (p) => (d.now?.peer === p.id ? ["busy", "Working"] : p.cadence < 0.5 ? ["warn", "Backgrounded"] : p.in_ring ? ["good", "Cool & Ready"] : ["", "Connecting"]);
    const nodes = d.peers.map((p) => ({ id: p.id, busy: d.now?.peer === p.id, away: !p.in_ring, title: `Device ${p.id}: ${p.adapter || "Browser"}` }));
    const pairs = new Map(d.peers.flatMap((p) => p.links.map((q) => [Math.min(p.id, q), Math.max(p.id, q)])).map((x) => [x.join(), x]));
    const sig = JSON.stringify([nodes, [...pairs.keys()]]);
    if ($("ring").dataset.sig !== sig) { $("ring").dataset.sig = sig; ui.ring($("ring"), nodes, [...pairs.values()]); }
    sync($("tabs"), d.peers, (p) => p.id, makeRow, (n, p) => updateRow(n, `Tab ${p.id}`, word(p),
      [p.gpu ? p.adapter : "JavaScript engine", ui.ops(p.ops_per_s), `${plural(p.stages, "stage")}`].join(" · ")));
  }

  function drawTargets(d) {
    const ready = d.targets.filter((t) => t.available), off = d.targets.filter((t) => t.available === false), wait = d.targets.filter((t) => t.available === null);
    sync($("ready"), [...ready, ...wait], (t) => t.name, makeRow, (n, t) => updateRow(n, t.name, t.available ? ["good", "Ready"] : ["", "Checking"], t.device));
    show($("off-box"), off.length > 0);
    text($("off-title"), `${off.length} inactive`);
    sync($("off"), off, (t) => t.name, makeRow, (n, t) => updateRow(n, t.name, ["", "Inactive"], t.reason));
    text($("t-targets"), ready.length);
    text($("t-targets-note"), wait.length ? `checking ${wait.length}` : `of ${d.targets.length} available`);
    return { ready, wait };
  }

  function drawMachines(d) {
    show($("no-machines"), !d.machines.length);
    show($("machines"), d.machines.length > 0);
    sync($("machines").tBodies[0], d.machines, (m) => m.name,
      () => el("tr", {}, el("td", { "data-p": "name" }), el("td", { class: "time num", "data-p": "load" }, el("span", { "data-p": "pct" }), bar()), el("td", { class: "num", "data-p": "mem" }), el("td", {}, el("span", { "data-p": "heat" }))),
      (n, m) => {
        const friendly = ui.friendlyDevice(m.name, "");
        text(part(n, "name"), friendly.name);
        text(part(n, "pct"), `${Math.round(m.load * 100)}% · ${plural(m.cores, "core")}`);
        fill(part(n, "load"), m.load);
        text(part(n, "mem"), m.mem_free === null ? "–" : ui.bytes(m.mem_free));
        state(part(n, "heat"), HEAT[m.thermal] || ["good", "Cool & Ready"]);
      });
  }

  function draw(d) {
    const hostFriendly = ui.friendlyDevice(d.host, "").name;
    text($("about"), `${hostFriendly} · Active for ${ui.age(d.uptime_s)}`);
    const { ready, wait } = drawTargets(d);
    const running = d.jobs.filter((j) => j.state === "running"), done = d.jobs.filter((j) => j.state === "done"), failed = d.jobs.filter((j) => j.state === "failed");

    if (d.now || running.length) {
      state($("now"), ["busy", "Working"]);
      text($("hero-title"), d.now ? "Working Across Your Devices" : (running.length === 1 ? "Running Task" : `Running ${running.length} Tasks`));
      text($("hero-sub"), done.length ? `${plural(done.length, "task")} completed so far.` : "Accelerating work automatically.");
    } else if (ready.length) {
      state($("now"), ["good", "Cool & Ready"]);
      text($("hero-title"), "All Devices Ready");
      text($("hero-sub"), done.length ? `${plural(done.length, "task")} completed · Standing by for work.` : "Your devices share work automatically on your local network.");
    } else if (wait.length) {
      state($("now"), ["", "Starting…"]);
      text($("hero-title"), "Preparing Devices");
    } else {
      state($("now"), ["warn", "Standby"]);
      text($("hero-title"), "Waiting for a Device");
    }

    drawDevices(d, running);

    const joined = d.peers.filter((p) => p.in_ring).length;
    text($("t-tabs"), joined);
    text($("t-tabs-note"), d.peers.length > joined ? `${d.peers.length - joined} connecting` : joined ? "linked" : "none open");
    text($("t-jobs"), done.length);
    text($("t-jobs-note"), failed.length ? `${failed.length} stopped` : "all verified");
    const times = done.map(took).sort((a, b) => a - b), mid = times.length >> 1;
    text($("t-ms"), times.length ? ui.ms(times.length % 2 ? times[mid] : (times[mid - 1] + times[mid]) / 2) : "–");
    text($("t-ms-note"), times.length ? plural(times.length, "run") : "no tasks yet");

    show($("no-jobs"), !d.jobs.length);
    show($("jobs"), d.jobs.length > 0);
    const longest = Math.max(0, ...d.jobs.map(took));
    sync($("jobs"), d.jobs, (j) => j.id, makeJob, (n, j) => updateJob(n, j, longest), $("jobs").tHead);
    drawTabs(d);
    drawMachines(d);
  }

  // ---- polling

  let boot = null, seen = 0, timer = 0, busy = false;
  function trouble(message) {
    show($("banner"), Boolean(message));
    text($("banner"), message || "");
    attr($("data"), "class", message ? "stale" : "");
    show($("loading"), !seen && !message);
    if (message && !seen) text($("about"), "Reconnecting…");
  }

  async function poll() {
    if (busy) return;
    busy = true;
    clearTimeout(timer);
    try {
      const r = await fetch("state", { headers: { "X-Ring-Token": ui.room }, cache: "no-store", signal: AbortSignal.timeout(8000) });
      if (r.status === 403) trouble("Open the complete link shown by oCompute (including the #room key) to view live activity.");
      else if (!r.ok) throw new Error(`status ${r.status}`);
      else {
        const d = await r.json();
        boot ??= d.boot;
        if (d.boot !== boot) return location.reload();
        seen = performance.now();
        show($("data"), true);
        trouble("");
        queueMicrotask(() => draw(d));
      }
    } catch (e) {
      if (e instanceof TypeError || e.name === "TimeoutError" || /^status/.test(e.message)) {
        trouble(seen ? `Connection paused (${ui.age((performance.now() - seen) / 1000)} ago). Reconnecting automatically…` : `Waiting for oCompute at ${location.origin}…`);
      } else throw e;
    } finally {
      busy = false;
      timer = setTimeout(poll, document.hidden ? 5000 : 1000);
    }
  }

  $("join").href = ADDRESS;
  $("copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(ADDRESS);
      text($("copy"), "Copied");
      setTimeout(() => text($("copy"), "Copy Link"), 2000);
    } catch {
      show($("share"), true);
      $("address").value = ADDRESS;
      $("address").focus();
      $("address").select();
    }
  });
  addEventListener("hashchange", () => location.reload());
  document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
  poll();
})();
