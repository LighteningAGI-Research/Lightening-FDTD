/* Shared utilities for all frontend modules. Stateless small helpers only, no business logic.
 * Contract: /v1/* OpenAPI (bundled data/openapi.json). Exposed on window.NF; other modules use NF.* only.
 * Auth: token lives in sessionStorage; every request carries Authorization: Bearer (never in the URL).
 * Every request also carries Accept-Language so the server localizes messages in the UI language.
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};

  // ---------------------------------------------------------------- token
  const TOKEN_KEY = 'lfdtd.token';
  function getToken() { try { return global.sessionStorage.getItem(TOKEN_KEY) || ''; } catch (e) { return ''; } }
  function setToken(t) { try { global.sessionStorage.setItem(TOKEN_KEY, t || ''); } catch (e) { /* private mode */ } }
  function authHeaders(extra) {
    const h = Object.assign({}, extra || {});
    h['Accept-Language'] = NF.lang || 'en';
    const t = getToken();
    if (t) h['Authorization'] = 'Bearer ' + t;
    return h;
  }

  // ---------------------------------------------------------------- requests
  async function api(path, opt) {
    opt = opt || {};
    const q = new URLSearchParams(opt.query || {});
    const qs = q.toString();
    const url = qs ? path + '?' + qs : path;
    const init = { method: opt.method || 'GET', headers: authHeaders() };
    if (opt.body !== undefined) {
      init.body = opt.body;
      if (!(opt.body instanceof Blob) && !(opt.body instanceof ArrayBuffer) && !(opt.body instanceof FormData)) {
        init.headers['Content-Type'] = 'application/json';
      }
    }
    let r;
    try { r = await fetch(url, init); }
    catch (e) { throw apiError(0, { code: 'E8003', message: NF.t('ui.err.network', { detail: e.message }) }); }
    let j = null;
    try { j = await r.json(); } catch (e) { j = { code: 'E9001', message: NF.t('ui.err.not_json') }; }
    if (!r.ok) throw apiError(r.status, j);
    return j;
  }
  // Unified error envelope: {code, category, message, field, actual, expected, hint, suggested_fix}
  function apiError(status, j) {
    j = j || {};
    const e = new Error(j.message || j.error || ('HTTP ' + status));
    e.status = status; e.code = j.code; e.hint = j.hint || j.suggested_fix;
    e.field = j.field; e.envelope = j;
    e.tokenExpired = status === 401;
    return e;
  }
  const post = (path, obj) => api(path, { method: 'POST', body: JSON.stringify(obj || {}) });

  // Multipart upload (assets): hand FormData to fetch; the browser sets the boundary.
  async function upload(path, file, name) {
    const fd = new FormData();
    fd.append('file', file, name || file.name || 'device.gds');
    return api(path, { method: 'POST', body: fd });
  }

  // SSE progress stream: fetch streaming with Authorization header (no EventSource; token stays out of the URL).
  function sse(path, onEvent, onEnd) {
    const ctrl = new AbortController();
    (async () => {
      try {
        const r = await fetch(path, { headers: authHeaders({ 'Accept': 'text/event-stream' }), signal: ctrl.signal });
        if (!r.ok) { let j = {}; try { j = await r.json(); } catch (e) { /* ignore */ } throw apiError(r.status, j); }
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let idx;
          while ((idx = buf.indexOf('\n\n')) >= 0) {
            const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
            for (const line of chunk.split('\n')) {
              if (line.startsWith('data:')) {
                const payload = line.slice(5).trim();
                if (payload) { try { onEvent(JSON.parse(payload)); } catch (e) { console.error(e); } }
              }
            }
          }
        }
        if (onEnd) onEnd(null);
      } catch (e) {
        if (e.name !== 'AbortError' && onEnd) onEnd(e);
      }
    })();
    return { abort: () => ctrl.abort() };
  }

  // Artifact download: fetch the blob with Authorization header, then save via object URL (token stays out of the URL).
  async function download(path, filename) {
    let r;
    try { r = await fetch(path, { headers: authHeaders() }); }
    catch (e) { throw apiError(0, { code: 'E8003', message: NF.t('ui.err.network', { detail: e.message }) }); }
    if (!r.ok) { let j = {}; try { j = await r.json(); } catch (e) { /* ignore */ } throw apiError(r.status, j); }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = filename || 'download';
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }

  // ---------------------------------------------------------------- numbers
  const C_UM_THZ = 299.792458;                       // freqs are in 1/µm; THz = 299.792458 × f
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const db10 = p => 10 * Math.log10(Math.max(p, 1e-12));
  const thzOf = f => C_UM_THZ * f;                  // f: 1/µm
  const nmOf = f => 1000 / f;                         // f: 1/µm → λ nm
  const abs2 = (re, im) => re * re + im * im;
  function nice(raw) { const p = 10 ** Math.floor(Math.log10(raw)), m = raw / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; }
  function ticks(a, b, px, want) {
    const st = nice(Math.abs(b - a) / Math.max(2, px / want)), out = [];
    for (let v = Math.ceil(Math.min(a, b) / st) * st; v <= Math.max(a, b) + 1e-9; v += st) out.push(+v.toFixed(10));
    return { st, out };
  }
  const fmtTick = (v, st) => v.toFixed(Math.max(0, -Math.floor(Math.log10(st) + 1e-9)));
  function fmtDur(sec) {
    if (sec == null || !isFinite(sec)) return '—';
    if (sec < 60) return NF.t('ui.dur.sec', { n: Math.max(1, Math.round(sec)) });
    const m = sec / 60;
    if (m < 60) return NF.t('ui.dur.min', { n: Math.round(m) });
    return NF.t('ui.dur.hour', { n: (m / 60).toFixed(1) });
  }
  // base64 little-endian float32 → Float32Array (the z field of /v1/jobs/{id}/fields)
  function f32(b64) {
    const bin = atob(b64), n = bin.length, u = new Uint8Array(n);
    for (let i = 0; i < n; i++) u[i] = bin.charCodeAt(i);
    return new Float32Array(u.buffer);
  }

  // ---------------------------------------------------------------- colors
  const VIRIDIS = [[68,1,84],[72,40,120],[62,74,137],[49,104,142],[38,130,142],[31,158,137],[53,183,121],[109,205,89],[180,222,44],[253,231,37]];
  function cmap(t) {
    t = clamp(t, 0, 1) * (VIRIDIS.length - 1);
    const i = Math.min(VIRIDIS.length - 2, Math.floor(t)), f = t - i, a = VIRIDIS[i], b = VIRIDIS[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }
  const cssv = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const rgbOf = h => { h = String(h).replace('#', ''); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); };

  // ---------------------------------------------------------------- canvas
  function fitCanvas(cv) {
    const r = cv.getBoundingClientRect(), d = global.devicePixelRatio || 1;
    const W = Math.max(10, r.width), H = Math.max(10, r.height);
    if (cv.width !== Math.round(W * d) || cv.height !== Math.round(H * d)) { cv.width = Math.round(W * d); cv.height = Math.round(H * d); }
    const c = cv.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, W, H);
    return { c, W, H };
  }
  function label(c, txt, x, y, col, align, bold) {
    c.font = (bold === false ? '' : '600 ') + '12px ' + cssv('--font');
    const w = c.measureText(txt).width + 8, x0 = align === 'right' ? x - w : align === 'center' ? x - w / 2 : x;
    c.fillStyle = cssv('--panel'); c.globalAlpha = .88; c.fillRect(x0, y - 9, w, 18); c.globalAlpha = 1;
    c.fillStyle = col; c.textAlign = 'left'; c.textBaseline = 'middle'; c.fillText(txt, x0 + 4, y);
  }
  function hatch(c, x, y, w, h, col) {
    c.save(); c.beginPath(); c.rect(x, y, w, h); c.clip(); c.strokeStyle = col; c.globalAlpha = .35; c.lineWidth = 1;
    for (let t = -h; t < w; t += 8) { c.beginPath(); c.moveTo(x + t, y + h); c.lineTo(x + t + h, y); c.stroke(); }
    c.restore();
  }

  // ---------------------------------------------------------------- DOM
  const $ = id => document.getElementById(id);
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const stHtml = (g, txt) => `<span class="st ${g}">${esc(txt)}</span>`;
  // Provenance labels resolve through the catalog at read time so language switches apply instantly.
  const SRC_TXT = {};
  ['fact', 'der', 'est', 'asm', 'gap'].forEach(k =>
    Object.defineProperty(SRC_TXT, k, { enumerable: true, get: () => NF.t('ui.src.' + k) }));
  const srcHtml = (kind, txt) => `<span class="src ${kind}">${esc(txt || SRC_TXT[kind] || kind)}</span>`;

  function emitter() {
    const m = {};
    return {
      on(ev, fn) { (m[ev] = m[ev] || []).push(fn); return () => { m[ev] = (m[ev] || []).filter(f => f !== fn); }; },
      emit(ev, ...a) { (m[ev] || []).slice().forEach(fn => { try { fn(...a); } catch (e) { console.error(e); } }); },
    };
  }

  Object.assign(NF, {
    api, post, upload, sse, download, apiError, getToken, setToken, authHeaders,
    C_UM_THZ, clamp, db10, thzOf, nmOf, abs2, nice, ticks, fmtTick, fmtDur, f32,
    VIRIDIS, cmap, cssv, rgbOf, fitCanvas, label, hatch, $, esc, stHtml, srcHtml, SRC_TXT, emitter,
  });
})(window);
