// Shared Apple HIG UI utilities for the oCompute peer page and dashboard.
"use strict";
const ui = {
  room: new URLSearchParams(location.hash.slice(1)).get("room") || "",
  $: (id) => document.getElementById(id),
  // el("p", { class: "soft" }, "text", child): text is set as text, never as HTML.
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
  bytes: (x) => ui.scale(x, 1024, ["B", "KB", "MB", "GB", "TB"]),
  ops: (x) => ui.scale(x, 1000, ["ops/s", "Kops/s", "Mops/s", "Gops/s", "Tops/s"]),

  // Friendly Apple Home / AirDrop device naming & icon classification
  friendlyDevice(rawName, extra) {
    const s = `${rawName || ""} ${extra || ""}`;
    const u = s.toUpperCase();
    if (u.includes("PLAYSTATION") || u.includes("PS5") || u.includes("PROSPERO") || u.includes("RDNA")) {
      return { name: "PlayStation 5", sub: "Console Compute", kind: "console" };
    }
    if (u.includes("IPHONE")) {
      return { name: "iPhone", sub: "Apple Mobile GPU", kind: "phone" };
    }
    if (u.includes("IPAD")) {
      return { name: "iPad", sub: "Apple Tablet GPU", kind: "tablet" };
    }
    if (u.includes("QUEST") || u.includes("ADRENO")) {
      return { name: "Meta Quest", sub: "Wireless Headset", kind: "display" };
    }
    if (u.includes("FPGA") || u.includes("ECP5")) {
      return { name: "FPGA Accelerator", sub: "Hardware Circuit", kind: "chip" };
    }
    if (u.includes("STUDIO") || u.includes("ULTRA")) {
      return { name: "Mac Studio", sub: "Apple Silicon", kind: "studio" };
    }
    if (u.includes("MACBOOK AIR") || u.includes("AIR")) {
      return { name: "MacBook Air", sub: "Apple Silicon", kind: "laptop" };
    }
    if (u.includes("MACBOOK") || u.includes("M1 MAX") || u.includes("M2 MAX") || u.includes("M3 MAX") || u.includes("M4 MAX") || u.includes("PRO")) {
      return { name: "MacBook Pro", sub: "Apple Silicon", kind: "laptop" };
    }
    if (u.includes("MAC") || u.includes("APPLE M")) {
      return { name: "Mac", sub: "Apple Silicon", kind: "studio" };
    }
    const clean = String(rawName || "Device").replace(/\.local$/i, "").trim();
    return { name: clean || "Compute Device", sub: extra ? String(extra).slice(0, 32) : "Local Network", kind: "laptop" };
  },

  svgEl(tag, attrs = {}, ...kids) {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    for (const k of kids) if (k) e.append(k);
    return e;
  },

  deviceIcon(kind) {
    const paths = {
      studio: [
        ui.svgEl("rect", { x: "3", y: "7", width: "18", height: "10", rx: "3", fill: "none", stroke: "currentColor", "stroke-width": "1.8" }),
        ui.svgEl("line", { x1: "7", y1: "14", x2: "11", y2: "14", stroke: "currentColor", "stroke-width": "1.8", "stroke-linecap": "round" }),
        ui.svgEl("circle", { cx: "17", cy: "14", r: "1", fill: "currentColor" }),
      ],
      laptop: [
        ui.svgEl("rect", { x: "4", y: "5", width: "16", height: "11", rx: "2", fill: "none", stroke: "currentColor", "stroke-width": "1.8" }),
        ui.svgEl("path", { d: "M2 18h20", stroke: "currentColor", "stroke-width": "1.8", "stroke-linecap": "round" }),
      ],
      phone: [
        ui.svgEl("rect", { x: "7", y: "3", width: "10", height: "18", rx: "2.5", fill: "none", stroke: "currentColor", "stroke-width": "1.8" }),
        ui.svgEl("line", { x1: "10.5", y1: "6", x2: "13.5", y2: "6", stroke: "currentColor", "stroke-width": "1.6", "stroke-linecap": "round" }),
      ],
      tablet: [
        ui.svgEl("rect", { x: "5", y: "3", width: "14", height: "18", rx: "2.5", fill: "none", stroke: "currentColor", "stroke-width": "1.8" }),
        ui.svgEl("circle", { cx: "12", cy: "18", r: "0.9", fill: "currentColor" }),
      ],
      console: [
        ui.svgEl("rect", { x: "3", y: "7", width: "18", height: "10", rx: "4.5", fill: "none", stroke: "currentColor", "stroke-width": "1.8" }),
        ui.svgEl("path", { d: "M8 10.5v3M6.5 12h3", stroke: "currentColor", "stroke-width": "1.7", "stroke-linecap": "round" }),
        ui.svgEl("circle", { cx: "15.5", cy: "11", r: "1", fill: "currentColor" }),
        ui.svgEl("circle", { cx: "17.5", cy: "13", r: "1", fill: "currentColor" }),
      ],
      chip: [
        ui.svgEl("rect", { x: "6", y: "6", width: "12", height: "12", rx: "2.5", fill: "none", stroke: "currentColor", "stroke-width": "1.8" }),
        ui.svgEl("rect", { x: "9.5", y: "9.5", width: "5", height: "5", rx: "1", fill: "currentColor" }),
      ],
      plus: [
        ui.svgEl("path", { d: "M12 6v12M6 12h12", stroke: "currentColor", "stroke-width": "2", "stroke-linecap": "round" }),
      ],
    };
    return ui.svgEl("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, ...(paths[kind] || paths.laptop));
  },

  // Pure client-side ISO-18004 Byte-mode QR Code SVG generator (Versions 1..5, Level L, Mask 0)
  qrSvg(text) {
    const bytes = Array.from(new TextEncoder().encode(String(text)));
    const VERS = [
      null,
      { v: 1, size: 21, data: 19, ec: 7 },
      { v: 2, size: 25, data: 34, ec: 10 },
      { v: 3, size: 29, data: 55, ec: 15 },
      { v: 4, size: 33, data: 80, ec: 20 },
      { v: 5, size: 37, data: 108, ec: 26 },
    ];
    let cfg = VERS[5];
    for (let v = 1; v <= 5; v++) {
      if (bytes.length + 2 <= VERS[v].data) { cfg = VERS[v]; break; }
    }
    const payload = bytes.slice(0, cfg.data - 2);
    const bits = [];
    const pushBits = (val, len) => { for (let i = len - 1; i >= 0; i--) bits.push((val >>> i) & 1); };
    pushBits(0b0100, 4);
    pushBits(payload.length, 8);
    for (const b of payload) pushBits(b, 8);
    pushBits(0, Math.min(4, cfg.data * 8 - bits.length));
    while (bits.length & 7) bits.push(0);
    const dataCw = [];
    for (let i = 0; i < bits.length; i += 8) {
      let w = 0;
      for (let j = 0; j < 8; j++) w = (w << 1) | bits[i + j];
      dataCw.push(w);
    }
    for (let p = 0; dataCw.length < cfg.data; p++) dataCw.push(p & 1 ? 0x11 : 0xec);

    // GF(256) Reed-Solomon with primitive polynomial 0x11d
    const exp = new Uint8Array(512), log = new Uint8Array(256);
    let x = 1;
    for (let i = 0; i < 255; i++) { exp[i] = x; log[x] = i; x <<= 1; if (x & 256) x ^= 0x11d; }
    for (let i = 255; i < 512; i++) exp[i] = exp[i - 255];
    const mul = (a, b) => (a && b ? exp[log[a] + log[b]] : 0);
    let gen = [1];
    for (let i = 0; i < cfg.ec; i++) {
      const nxt = new Array(gen.length + 1).fill(0);
      for (let j = 0; j < gen.length; j++) {
        nxt[j] ^= gen[j];
        nxt[j + 1] ^= mul(gen[j], exp[i]);
      }
      gen = nxt;
    }
    const ecCw = new Array(cfg.ec).fill(0);
    for (const b of dataCw) {
      const lead = b ^ ecCw.shift();
      ecCw.push(0);
      for (let j = 0; j < cfg.ec; j++) ecCw[j] ^= mul(gen[j + 1], lead);
    }
    const stream = [];
    for (const cw of [...dataCw, ...ecCw]) for (let i = 7; i >= 0; i--) stream.push((cw >>> i) & 1);

    const N = cfg.size;
    const mat = Array.from({ length: N }, () => new Array(N).fill(null));
    const fixed = Array.from({ length: N }, () => new Array(N).fill(false));
    const setMod = (r, c, val) => {
      if (r >= 0 && r < N && c >= 0 && c < N) { mat[r][c] = val ? 1 : 0; fixed[r][c] = true; }
    };
    const finder = (r0, c0) => {
      for (let dr = -1; dr <= 7; dr++) {
        for (let dc = -1; dc <= 7; dc++) {
          const in7 = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
          const on = in7 && (dr === 0 || dr === 6 || dc === 0 || dc === 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4));
          setMod(r0 + dr, c0 + dc, on);
        }
      }
    };
    finder(0, 0);
    finder(0, N - 7);
    finder(N - 7, 0);
    for (let i = 8; i < N - 8; i++) {
      setMod(6, i, i % 2 === 0);
      setMod(i, 6, i % 2 === 0);
    }
    if (cfg.v >= 2) {
      const ac = N - 7;
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          setMod(ac + dr, ac + dc, Math.max(Math.abs(dr), Math.abs(dc)) !== 1);
        }
      }
    }
    setMod(N - 8, 8, 1);
    for (let i = 0; i < 9; i++) {
      if (!fixed[8][i]) fixed[8][i] = true;
      if (!fixed[i][8]) fixed[i][8] = true;
    }
    for (let i = 0; i < 8; i++) {
      fixed[8][N - 1 - i] = true;
      fixed[N - 1 - i][8] = true;
    }

    let bi = 0, upward = true;
    for (let col = N - 1; col > 0; col -= 2) {
      if (col === 6) col--;
      for (let s = 0; s < N; s++) {
        const r = upward ? N - 1 - s : s;
        for (let dc = 0; dc < 2; dc++) {
          const c = col - dc;
          if (!fixed[r][c]) {
            const bit = bi < stream.length ? stream[bi++] : 0;
            mat[r][c] = bit ^ ((r + c) % 2 === 0 ? 1 : 0);
          }
        }
      }
      upward = !upward;
    }

    // Format info for ECC Level L (01) + Mask 0 (000) => 0x77c4 (bit 14..0 = format bit 0..14)
    const FMT = 0x77c4;
    const fbit = (i) => (FMT >>> i) & 1;
    // Around top-left finder: bit 14 at (8,0) .. bit 0 at (0,8)
    const tlCoords = [[8,0],[8,1],[8,2],[8,3],[8,4],[8,5],[8,7],[8,8],[7,8],[5,8],[4,8],[3,8],[2,8],[1,8],[0,8]];
    for (let i = 0; i < 15; i++) mat[tlCoords[i][0]][tlCoords[i][1]] = fbit(14 - i);
    // Split across bottom-left (bits 14..8) and top-right (bits 7..0)
    for (let i = 0; i < 7; i++) mat[N - 1 - i][8] = fbit(14 - i);
    for (let i = 0; i < 8; i++) mat[8][N - 8 + i] = fbit(7 - i);

    let d = "";
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        if (mat[r][c]) d += `M${c + 2},${r + 2}h1v1h-1z`;
      }
    }
    return ui.svgEl(
      "svg",
      { viewBox: `0 0 ${N + 4} ${N + 4}`, role: "img", "aria-label": `QR code for ${text}` },
      ui.svgEl("rect", { width: String(N + 4), height: String(N + 4), fill: "#FFFFFF", rx: "2" }),
      ui.svgEl("path", { d, fill: "#1D1D1F" }),
    );
  },

  // Apple Control Center 3-segment Speed pill: Quiet (0.40), Balanced (0.70), Max Speed (1.00)
  bindSpeedControl(root, initial = 0.70, endpoint = "/api/throttle") {
    if (!root) return { sync() {} };
    const btns = [...root.querySelectorAll("[data-throttle]")];
    const nearest = (val) => (val <= 0.52 ? "0.4" : val <= 0.85 ? "0.7" : "1");
    const apply = (val) => {
      const target = nearest(Number(val));
      for (const b of btns) b.setAttribute("aria-pressed", String(b.dataset.throttle === target));
    };
    apply(initial);
    for (const b of btns) {
      b.addEventListener("click", () => {
        const v = Number(b.dataset.throttle);
        apply(v);
        try { localStorage.setItem("ocompute_speed", String(v)); } catch (_) {}
        if (endpoint && location.protocol.startsWith("http")) {
          fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ throttle: v }),
          }).catch(() => {});
        }
      });
    }
    return { sync: apply };
  },

  // One-click "Add a Device" modal sheet
  bindAddDeviceModal({ triggers = [], modal, closeBtn, qrBox, urlEl, copyBtn, shareUrl }) {
    if (!modal) return;
    let rendered = false;
    const open = () => {
      if (!rendered && qrBox) {
        qrBox.replaceChildren(ui.qrSvg(shareUrl));
        rendered = true;
      }
      if (urlEl) urlEl.textContent = shareUrl;
      modal.hidden = false;
    };
    const close = () => { modal.hidden = true; };
    for (const t of triggers) if (t) t.addEventListener("click", open);
    if (closeBtn) closeBtn.addEventListener("click", close);
    modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
    addEventListener("keydown", (e) => { if (e.key === "Escape" && !modal.hidden) close(); });
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const orig = copyBtn.textContent;
        try {
          await navigator.clipboard.writeText(shareUrl);
          copyBtn.textContent = "Copied";
        } catch {
          copyBtn.textContent = "Select URL";
        }
        setTimeout(() => { copyBtn.textContent = orig; }, 1800);
      });
    }
    return { open, close };
  },

  // Tabs in a circle. nodes: [{ id, me, busy, away, title }]; links: [[id, id]].
  ring(svg, nodes, links) {
    const N = "http://www.w3.org/2000/svg", C = 120, R = nodes.length > 1 ? 88 : 0, r = nodes.length > 16 ? 9 : 18, at = new Map();
    const make = (tag, attrs) => { const e = document.createElementNS(N, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
    nodes.forEach((n, i) => { const a = (2 * Math.PI * i) / nodes.length - Math.PI / 2; at.set(n.id, [C + R * Math.cos(a), C + R * Math.sin(a)]); });
    svg.setAttribute("viewBox", "0 0 240 240");
    svg.replaceChildren();
    for (const [a, b] of links) {
      if (at.has(a) && at.has(b)) svg.append(make("line", { class: "link", x1: at.get(a)[0], y1: at.get(a)[1], x2: at.get(b)[0], y2: at.get(b)[1] }));
    }
    for (const n of nodes) {
      const [x, y] = at.get(n.id), g = make("g", { class: ["peer", n.me && "me", n.busy && "busy", n.away && "away"].filter(Boolean).join(" ") });
      const t = make("title", {});
      t.textContent = n.title || `Tab ${n.id}`;
      g.append(t, make("circle", { class: "node", cx: x, cy: y, r }));
      if (r > 10) { const s = make("text", { x, y }); s.textContent = n.id; g.append(s); }
      svg.append(g);
    }
  },
};
