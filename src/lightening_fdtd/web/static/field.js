/* Field planes (xy / yz / xz) and the 2D port mode. Zero dependencies, Canvas 2D.
 * Fields are time-domain snapshots of a broadband pulse, not steady-state fields at one wavelength; the plots must say so.
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};

  function cssv(name, fb) {
    try { return NF.cssv(name) || fb; } catch (e) { return fb; }
  }
  const esc = s => NF.esc(s);
  const TAGS = ['xy', 'yz', 'xz'];
  const POS = { xy: 'z ≈ 0', yz: 'x ≈ 0', xz: 'y ≈ 0' };
  const FALLBACK = ['#3b82f6', '#ef4444', '#22c55e', '#f59e0b', '#a855f7', '#06b6d4', '#ec4899', '#84cc16'];

  function fmtSnap(t) {
    if (t == null || !isFinite(t)) return NF.t('ui.field.unknown');
    return Math.abs(t) >= 1e-3 ? Number(t).toPrecision(4) + ' s' : Number(t).toExponential(3) + ' s';
  }

  // Paint the float32 field as a bitmap; y axis points up (data row 0 sits at the bottom).
  function paintPlane(cv, plane, opt) {
    let fit;
    try { fit = NF.fitCanvas(cv); } catch (e) { return null; }
    const c = fit.c, W = fit.W, H = fit.H;
    const pad = { l: 40, r: 58, t: 14, b: 30 };
    const pw = Math.max(10, W - pad.l - pad.r), ph = Math.max(10, H - pad.t - pad.b);
    const w = plane.w | 0, h = plane.h | 0;
    let data;
    try { data = NF.f32(plane.z); } catch (e) { data = null; }
    if (!data || data.length < w * h || !w || !h) {
      c.fillStyle = cssv('--mut', '#888'); c.font = '12px ' + cssv('--font', 'sans-serif');
      c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(NF.t('ui.field.incomplete'), W / 2, H / 2);
      return null;
    }
    const vmax = plane.vmax > 0 ? plane.vmax : 1;
    const db = opt.scale === 'db';
    const x0 = plane.x0, x1 = plane.x1, y0 = plane.y0, y1 = plane.y1;
    const kx = pw / (x1 - x0 || 1), ky = ph / (y1 - y0 || 1);
    const k = Math.min(kx, ky);
    const fw = (x1 - x0) * k, fh = (y1 - y0) * k;
    const ox = pad.l + (pw - fw) / 2, oy = pad.t + (ph - fh) / 2;

    const off = global.document.createElement('canvas');
    off.width = w; off.height = h;
    const oc = off.getContext('2d');
    const img = oc.createImageData(w, h);
    for (let j = 0; j < h; j++) {
      for (let i = 0; i < w; i++) {
        const v = Math.abs(data[j * w + i]) / vmax;
        const t = db ? NF.clamp((NF.db10(v) + 40) / 40, 0, 1) : NF.clamp(v, 0, 1);
        const col = NF.cmap(t);
        const q = ((h - 1 - j) * w + i) * 4;
        img.data[q] = col[0]; img.data[q + 1] = col[1]; img.data[q + 2] = col[2]; img.data[q + 3] = 255;
      }
    }
    oc.putImageData(img, 0, 0);
    c.imageSmoothingEnabled = true;
    c.drawImage(off, ox, oy, fw, fh);

    // Structure outline (overlaid on xy only; the other planes have no matching z-cut data).
    if (opt.overlay && opt.outline && opt.outline.polys && opt.tag === 'xy') {
      c.save();
      c.beginPath(); c.rect(ox, oy, fw, fh); c.clip();
      c.strokeStyle = 'rgba(255,255,255,.85)'; c.lineWidth = 1;
      for (const poly of opt.outline.polys) {
        if (!poly || poly.length < 4) continue;
        c.beginPath();
        for (let q = 0; q + 1 < poly.length; q += 2) {
          const X = ox + (poly[q] - x0) * k, Y = oy + (y1 - poly[q + 1]) * k;
          if (q === 0) c.moveTo(X, Y); else c.lineTo(X, Y);
        }
        c.closePath(); c.stroke();
      }
      c.restore();
    }

    // Color bar
    const bx = W - pad.r + 20, by = oy, bh = fh;
    for (let y = 0; y < bh; y++) {
      const t = 1 - y / bh;
      const col = NF.cmap(t);
      c.fillStyle = 'rgb(' + (col[0] | 0) + ',' + (col[1] | 0) + ',' + (col[2] | 0) + ')';
      c.fillRect(bx, by + y, 12, 1.2);
    }
    c.strokeStyle = cssv('--line', '#555'); c.strokeRect(bx, by, 12, bh);
    c.fillStyle = cssv('--mut', '#888'); c.font = '10px ' + cssv('--mono', 'monospace');
    c.textAlign = 'left'; c.textBaseline = 'middle';
    const marks = db ? ['0 dB', '−10', '−20', '−30', '−40'] : ['1.0', '0.75', '0.5', '0.25', '0'];
    marks.forEach((t, i) => c.fillText(t, bx + 16, by + bh * i / 4));

    // Axis ticks
    c.fillStyle = cssv('--mut', '#888'); c.font = '10px ' + cssv('--mono', 'monospace');
    c.textAlign = 'center'; c.textBaseline = 'top';
    const tx = NF.ticks(x0, x1, fw, 60);
    tx.out.forEach(x => c.fillText(NF.fmtTick(x, tx.st), ox + (x - x0) * k, oy + fh + 4));
    c.save(); c.translate(12, oy + fh / 2); c.rotate(-Math.PI / 2);
    c.textBaseline = 'middle'; c.fillText(plane.labels ? plane.labels[0] : '', 0, 0); c.restore();
    c.save(); c.translate(ox - 8, oy + fh / 2); c.rotate(-Math.PI / 2);
    c.textAlign = 'center'; c.textBaseline = 'middle';
    c.fillText(plane.labels ? plane.labels[1] : '', 0, 0); c.restore();

    return { ox: ox, oy: oy, k: k, x0: x0, x1: x1, y0: y0, y1: y1, w: w, h: h, data: data, vmax: vmax, scale: opt.scale };
  }

  class FieldView {
    constructor(container) {
      this.root = container;
      this.payload = null;
      this.source = '';
      this.outline = null;
      this.scale = 'db';
      this.overlay = true;
      this._maps = {};
      this._bind();
    }

    _bind() {
      if (!this.root || !this.root.addEventListener) return;
      this.root.addEventListener('click', e => {
        const b = e.target && e.target.closest ? e.target.closest('[data-nf-field]') : null;
        if (!b) return;
        const act = b.getAttribute('data-nf-field');
        if (act === 'db' || act === 'lin') this.scale = act;
        else if (act === 'ovl') return;
        this._render();
      });
      this.root.addEventListener('change', e => {
        const t = e.target;
        if (!t || !t.getAttribute || t.getAttribute('data-nf-field') !== 'ovl') return;
        this.overlay = !!t.checked;
        this._drawAll();
      });
      this.root.addEventListener('mousemove', e => {
        const cv = e.target;
        if (!cv || !cv.getAttribute) return;
        const tag = cv.getAttribute('data-nf-plane');
        if (!tag) return;
        const m = this._maps[tag];
        const out = this.root.querySelector('#nfFldRead_' + tag);
        if (!m || !out) return;
        const r = cv.getBoundingClientRect();
        const px = (e.clientX || 0) - (r.left || 0), py = (e.clientY || 0) - (r.top || 0);
        const x = m.x0 + (px - m.ox) / m.k, y = m.y1 - (py - m.oy) / m.k;
        if (x < m.x0 || x > m.x1 || y < m.y0 || y > m.y1) { out.textContent = ''; return; }
        const i = NF.clamp(Math.floor((x - m.x0) / (m.x1 - m.x0) * m.w), 0, m.w - 1);
        const j = NF.clamp(Math.floor((y - m.y0) / (m.y1 - m.y0) * m.h), 0, m.h - 1);
        const v = Math.abs(m.data[j * m.w + i]);
        out.textContent = (m.x1 - m.x0 ? 'x ' + x.toFixed(2) : '') +
          ((m.y1 - m.y0) ? '  y ' + y.toFixed(2) : '') + ' µm · |E|² ' +
          (m.scale === 'db' ? NF.db10(v / m.vmax).toFixed(1) + ' dB' : (v / m.vmax).toFixed(4));
      });
      this.root.addEventListener('mouseleave', () => {
        const outs = this.root.querySelectorAll ? this.root.querySelectorAll('.nf-fread') : [];
        for (let i = 0; i < outs.length; i++) outs[i].textContent = '';
      });
    }

    set(payload, opt) {
      this.payload = payload || { planes: {}, mode: null, t_snap: null };
      opt = opt || {};
      if (opt.source != null) this.source = opt.source;
      this.outline = opt.outline || null;
      this._render();
    }

    _render() {
      const p = this.payload;
      const planes = (p && p.planes) || {};
      const tags = TAGS.filter(t => planes[t]);
      if (!tags.length) {
        this.root.innerHTML = '<div class="nf-empty">' + esc(NF.t('ui.field.empty')) + '</div>';
        return;
      }
      const src = this.source || '—';
      let h = '<div class="nf-tools"><div class="seg">' +
        '<button class="btn sm' + (this.scale === 'db' ? ' on' : '') + '" data-nf-field="db">dB</button>' +
        '<button class="btn sm' + (this.scale === 'lin' ? ' on' : '') + '" data-nf-field="lin">' + esc(NF.t('ui.linear')) + '</button></div>' +
        (this.outline && this.outline.polys ? '<label class="nf-chk"><input type="checkbox" data-nf-field="ovl"' +
          (this.overlay ? ' checked' : '') + '>' + esc(NF.t('ui.field.overlay')) + '</label>' : '') +
        '</div>';
      h += '<div class="nf-note">' + esc(NF.t('ui.field.note', { t: fmtSnap(p.t_snap), src: src })) + '</div>';
      h += '<div class="nf-planes">';
      tags.forEach(tag => {
        const pl = planes[tag];
        const lab = pl.labels || ['x', 'y'];
        const okRange = [pl.x0, pl.x1, pl.y0, pl.y1].every(v => typeof v === 'number' && isFinite(v));
        const range = okRange ? NF.t('ui.field.range', { a: lab[0], a0: Number(pl.x0).toFixed(2), a1: Number(pl.x1).toFixed(2),
          b: lab[1], b0: Number(pl.y0).toFixed(2), b1: Number(pl.y1).toFixed(2) }) : '';
        h += '<div class="nf-plane"><div class="nf-plane-hd"><b>' + esc(tag) + '</b>' +
          esc(NF.t('ui.field.plane', { pos: POS[tag] })) + pl.w + '×' + pl.h + range +
          '<span class="nf-fread" id="nfFldRead_' + tag + '"></span></div>' +
          '<canvas id="nfFld_' + tag + '" data-nf-plane="' + tag + '"></canvas></div>';
      });
      h += '</div>';
      this.root.innerHTML = h;
      this._drawAll();
    }

    _drawAll() {
      const p = this.payload, planes = (p && p.planes) || {};
      this._maps = {};
      TAGS.forEach(tag => {
        const cv = this.root.querySelector('#nfFld_' + tag);
        if (!cv || !planes[tag]) return;
        const m = paintPlane(cv, planes[tag], {
          scale: this.scale, overlay: this.overlay, outline: this.outline, tag: tag,
        });
        if (m) this._maps[tag] = m;
      });
    }
  }

  class ModeView {
    constructor(container) {
      this.root = container;
      this.mode = null;
      this.source = '';
    }

    set(mode, opt) {
      this.mode = mode || null;
      if (opt && opt.source != null) this.source = opt.source;
      const m = this.mode;
      if (!m) {
        this.root.innerHTML = '<div class="nf-empty">' + esc(NF.t('ui.field.empty')) + '</div>';
        return;
      }
      this.root.innerHTML = '<div class="nf-note">' + esc(NF.t('ui.mode.note', { src: this.source || '—' })) + '</div>' +
        '<canvas id="nfModeCv"></canvas>';
      this._draw();
    }

    _draw() {
      const cv = this.root.querySelector('#nfModeCv');
      if (!cv) return;
      const m = this.mode;
      let fit;
      try { fit = NF.fitCanvas(cv); } catch (e) { return; }
      const c = fit.c, W = fit.W, H = fit.H;
      const pad = { l: 20, r: 52, t: 12, b: 12 };
      const pw = Math.max(10, W - pad.l - pad.r), ph = Math.max(10, H - pad.t - pad.b);
      const w = m.w | 0, h = m.h | 0;
      let data;
      try { data = NF.f32(m.z); } catch (e) { data = null; }
      if (!data || data.length < w * h || !w || !h) {
        c.fillStyle = cssv('--mut', '#888'); c.textAlign = 'center'; c.textBaseline = 'middle';
        c.fillText(NF.t('ui.mode.incomplete'), W / 2, H / 2);
        return;
      }
      const off = global.document.createElement('canvas');
      off.width = w; off.height = h;
      const oc = off.getContext('2d');
      const img = oc.createImageData(w, h);
      const vmax = m.vmax > 0 ? m.vmax : 1;
      for (let j = 0; j < h; j++) {
        for (let i = 0; i < w; i++) {
          const v = Math.abs(data[j * w + i]) / vmax;
          const col = NF.cmap(NF.clamp(v, 0, 1));
          const q = ((h - 1 - j) * w + i) * 4;
          img.data[q] = col[0]; img.data[q + 1] = col[1]; img.data[q + 2] = col[2]; img.data[q + 3] = 255;
        }
      }
      oc.putImageData(img, 0, 0);
      const k = Math.min(pw / w, ph / h);
      const fw = w * k, fh = h * k, ox = pad.l + (pw - fw) / 2, oy = pad.t + (ph - fh) / 2;
      c.imageSmoothingEnabled = true;
      c.drawImage(off, ox, oy, fw, fh);
      const bx = W - pad.r + 16;
      for (let y = 0; y < fh; y++) {
        const col = NF.cmap(1 - y / fh);
        c.fillStyle = 'rgb(' + (col[0] | 0) + ',' + (col[1] | 0) + ',' + (col[2] | 0) + ')';
        c.fillRect(bx, oy + y, 12, 1.2);
      }
      c.strokeStyle = cssv('--line', '#555'); c.strokeRect(bx, oy, 12, fh);
      c.fillStyle = cssv('--mut', '#888'); c.font = '10px ' + cssv('--mono', 'monospace');
      c.textAlign = 'left'; c.textBaseline = 'middle';
      c.fillText('max', bx + 16, oy + 4);
      c.fillText('0', bx + 16, oy + fh - 4);
    }
  }

  // neff / TE of every port versus frequency (one backend value per frequency point).
  class PortStats {
    constructor(canvas) {
      this.canvas = canvas;
      this.ports = null;
      this.freqs = [];
      this.idx = 0;
      this.show = null;
    }

    set(ports, freqs, idx) {
      this.ports = ports || null;
      this.freqs = freqs || [];
      this.idx = idx || 0;
      this.draw();
    }

    draw() {
      const cv = this.canvas;
      if (!cv) return;
      let fit;
      try { fit = NF.fitCanvas(cv); } catch (e) { return; }
      const c = fit.c, W = fit.W, H = fit.H;
      const ids = this.ports ? Object.keys(this.ports) : [];
      if (!ids.length || this.freqs.length < 2) {
        c.fillStyle = cssv('--mut', '#888'); c.font = '12px ' + cssv('--font', 'sans-serif');
        c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText(NF.t('ui.portstats.empty'), W / 2, H / 2);
        return;
      }
      const lam = this.freqs.map(f => NF.nmOf(f));
      let x0 = Math.min.apply(null, lam), x1 = Math.max.apply(null, lam);
      if (!(x1 > x0)) { x0 -= 0.5; x1 += 0.5; }
      const panels = [
        { key: 'neff', label: 'neff', get: p => p.neff || [] },
        { key: 'te', label: NF.t('ui.portstats.te'), get: p => (p.te || []).map(v => v == null ? null : (v <= 1.0001 ? v * 100 : v)) },
      ];
      const pw = (W - 30) / 2, ph = H - 46;
      const mut = cssv('--mut', '#888'), grid = cssv('--grid', '#333'), line = cssv('--line', '#555');
      panels.forEach((pan, pi) => {
        const ox = 8 + pi * (pw + 12), oy = 26;
        let lo = Infinity, hi = -Infinity;
        ids.forEach(id => {
          const vals = pan.get(this.ports[id] || {});
          vals.forEach(v => { if (v != null && isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } });
        });
        if (!isFinite(lo)) { lo = 0; hi = 1; }
        const pad = (hi - lo) * 0.08 || 0.1;
        lo -= pad; hi += pad;
        const sx = x => ox + 34 + (x - x0) / (x1 - x0) * (pw - 42);
        const sy = y => oy + 4 + (1 - (y - lo) / (hi - lo)) * (ph - 6);
        c.fillStyle = cssv('--txt', '#eee'); c.font = '600 11px ' + cssv('--font', 'sans-serif');
        c.textAlign = 'left'; c.textBaseline = 'top'; c.fillText(pan.label, ox, 4);
        const tx = NF.ticks(x0, x1, pw - 42, 50), ty = NF.ticks(lo, hi, ph - 6, 30);
        c.font = '10px ' + cssv('--mono', 'monospace'); c.strokeStyle = grid; c.fillStyle = mut;
        tx.out.forEach(x => {
          c.beginPath(); c.moveTo(sx(x), oy); c.lineTo(sx(x), oy + ph); c.stroke();
          c.textAlign = 'center'; c.textBaseline = 'top'; c.fillText(NF.fmtTick(x, tx.st), sx(x), oy + ph + 4);
        });
        ty.out.forEach(y => {
          c.beginPath(); c.moveTo(ox + 34, sy(y)); c.lineTo(ox + 34 + (pw - 42), sy(y)); c.stroke();
          c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText(NF.fmtTick(y, ty.st), ox + 30, sy(y));
        });
        c.strokeStyle = line; c.strokeRect(ox + 34, oy, pw - 42, ph);
        ids.forEach((id, k) => {
          const vals = pan.get(this.ports[id] || {});
          c.strokeStyle = FALLBACK[k % FALLBACK.length]; c.fillStyle = c.strokeStyle; c.lineWidth = 1.6;
          c.beginPath();
          let pen = false;
          for (let i = 0; i < lam.length; i++) {
            const v = vals[i];
            if (v == null || !isFinite(v)) { pen = false; continue; }
            const X = sx(lam[i]), Y = sy(v);
            if (pen) c.lineTo(X, Y); else c.moveTo(X, Y);
            pen = true;
          }
          c.stroke();
          if (this.idx >= 0 && this.idx < lam.length && vals[this.idx] != null) {
            c.beginPath(); c.arc(sx(lam[this.idx]), sy(vals[this.idx]), 2.5, 0, 6.2832); c.fill();
          }
        });
      });
      // Legend
      let lx = 10;
      c.font = '10px ' + cssv('--font', 'sans-serif'); c.textAlign = 'left'; c.textBaseline = 'middle';
      ids.forEach((id, k) => {
        c.fillStyle = FALLBACK[k % FALLBACK.length];
        c.fillRect(lx, 16, 10, 3);
        c.fillStyle = cssv('--txt', '#eee');
        c.fillText(id, lx + 14, 17);
        lx += 14 + c.measureText(id).width + 14;
      });
    }
  }

  NF.FieldView = FieldView;
  NF.ModeView = ModeView;
  NF.PortStats = PortStats;
})(window);
