/* |S|² spectrum and S-matrix heatmap. Zero dependencies, Canvas 2D.
 * Contract: /v1/* OpenAPI (bundled data/openapi.json). Metrics come from the backend only; this file does unit conversion and re²+im².
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};

  const FALLBACK = ['#3b82f6', '#ef4444', '#22c55e', '#f59e0b', '#a855f7'];
  function cssv(name, fb) {
    try { return NF.cssv(name) || fb; } catch (e) { return fb; }
  }
  function esc(s) { return NF.esc(s); }
  const clamp01 = v => NF.clamp(v, 0, 1);

  // f is in 1/µm. λ(nm) = 1000/f; THz = 299.792458·f.
  function xOf(f, mode) { return mode === 'thz' ? NF.thzOf(f) : NF.nmOf(f); }

  class SChart {
    constructor(canvas, opt) {
      this.canvas = canvas;
      this.opt = opt || {};
      this.data = null;
      this.hover = null;
      this.dragging = false;
      this._map = null;
      this._bind();
      if (this.opt.legend) this._bindLegend(this.opt.legend);
    }

    static xOf(f, mode) { return xOf(f, mode); }

    _bindLegend(el) {
      if (!el || !el.addEventListener) return;
      el.addEventListener('change', e => {
        const t = e.target;
        if (!t || !t.getAttribute || t.getAttribute('data-nf-series') == null) return;
        const k = t.getAttribute('data-nf-series');
        if (this.data) for (const s of this.data.series) if (s.key === k) s.visible = !!t.checked;
        this.draw();
      });
    }

    _bind() {
      const cv = this.canvas;
      if (!cv || !cv.addEventListener) return;
      const idxAt = e => this._idxAt(e);
      cv.addEventListener('mousedown', e => {
        this.dragging = true;
        const i = idxAt(e);
        if (i != null) this._cursor(i);
        e.preventDefault && e.preventDefault();
      });
      cv.addEventListener('mousemove', e => {
        const i = idxAt(e);
        this.hover = i;
        if (this.dragging && i != null) this._cursor(i);
        else this.draw();
      });
      cv.addEventListener('mouseleave', () => { this.hover = null; this.dragging = false; this.draw(); });
      const up = () => { this.dragging = false; };
      if (global.addEventListener) global.addEventListener('mouseup', up);
      else if (cv.ownerDocument && cv.ownerDocument.addEventListener) cv.ownerDocument.addEventListener('mouseup', up);
    }

    _cursor(i) {
      this.hover = i;
      const d = this.data;
      if (!d) return;
      d.idx = i;
      if (typeof this.opt.onCursor === 'function') this.opt.onCursor(i);
      this.draw();
    }

    _idxAt(e) {
      const m = this._map;
      if (!m || !e || !this.canvas.getBoundingClientRect) return null;
      const r = this.canvas.getBoundingClientRect();
      const x = (e.clientX || 0) - (r.left || 0);
      let best = 0, bd = Infinity;
      for (let i = 0; i < m.xs.length; i++) {
        const d = Math.abs(m.sx(m.xs[i]) - x);
        if (d < bd) { bd = d; best = i; }
      }
      return best;
    }

    setData(d) {
      d = d || {};
      const prev = {};
      if (this.data) for (const s of this.data.series) prev[s.key] = s.visible;
      const series = (d.series || []).map(s => Object.assign({}, s, {
        visible: prev[s.key] !== undefined ? prev[s.key] : s.visible !== false,
      }));
      this.data = {
        freqs: d.freqs || [], series: series, idx: d.idx || 0,
        xmode: d.xmode || 'nm', ymode: d.ymode || 'db',
      };
      this.legend(this.opt.legend);
      this.draw();
    }

    setIdx(i) {
      if (!this.data) return;
      const n = this.data.freqs.length;
      this.data.idx = NF.clamp(i | 0, 0, Math.max(0, n - 1));
      this.draw();
    }

    setModes(xmode, ymode) {
      if (!this.data) return;
      if (xmode) this.data.xmode = xmode;
      if (ymode) this.data.ymode = ymode;
      this.draw();
    }

    legend(el) {
      if (!el || !this.data) return;
      const show = this.data.series.filter(s => !s.hidden);
      el.innerHTML = show.map(s => {
        const col = s.color || cssv('--s1', FALLBACK[0]);
        const dash = (s.dash || []).join(' ');
        return '<label class="nf-lg"><input type="checkbox" data-nf-series="' + esc(s.key) + '"' +
          (s.visible !== false ? ' checked' : '') + '><svg width="22" height="8"><line x1="1" y1="4" x2="21" y2="4" stroke="' +
          esc(col) + '" stroke-width="2" stroke-dasharray="' + esc(dash) + '"></line></svg>' + esc(s.name) + '</label>';
      }).join('') + '<span class="nf-fine">' + esc(NF.t('ui.chart.legend_note')) + '</span>';
    }

    _yExtent(ymode) {
      let lo = Infinity, hi = -Infinity;
      if (this.data) {
        for (const s of this.data.series) {
          if (s.visible === false) continue;
          for (const v of (s.values || [])) {
            if (v == null || !isFinite(v)) continue;
            const y = ymode === 'db' ? NF.db10(v) : v;
            if (y < lo) lo = y;
            if (y > hi) hi = y;
          }
        }
      }
      if (!isFinite(lo)) { lo = 0; hi = 1; }
      if (ymode === 'db') return { y0: -50, y1: Math.max(3, Math.min(20, Math.ceil(hi + 1))) };
      // Linear: show Σ|S|² > 1 honestly; do not clamp to 1.
      return { y0: 0, y1: Math.max(1.05, hi * 1.05) };
    }

    draw() {
      const d = this.data;
      let fit;
      try { fit = NF.fitCanvas(this.canvas); } catch (e) { return; }
      const c = fit.c, W = fit.W, H = fit.H;
      const P = { l: 56, r: 16, t: 16, b: 38 };
      const pw = Math.max(10, W - P.l - P.r), ph = Math.max(10, H - P.t - P.b);
      const mut = cssv('--mut', '#888'), grid = cssv('--grid', '#333'), line = cssv('--line', '#555');
      c.font = '11px ' + cssv('--mono', 'monospace');
      if (!d || !d.freqs.length || !d.series.length) {
        c.fillStyle = mut; c.textAlign = 'center'; c.textBaseline = 'middle';
        c.fillText(NF.t('ui.chart.empty'), W / 2, H / 2);
        return;
      }
      const n = d.freqs.length;
      const xs = d.freqs.map(f => xOf(f, d.xmode));
      let x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs);
      if (!(x1 > x0)) { x0 -= 0.5; x1 += 0.5; }
      const ext = this._yExtent(d.ymode);
      const sx = x => P.l + (x - x0) / (x1 - x0) * pw;
      const sy = y => P.t + (1 - (y - ext.y0) / (ext.y1 - ext.y0)) * ph;
      const tx = NF.ticks(x0, x1, pw, 90), ty = NF.ticks(ext.y0, ext.y1, ph, 42);

      c.strokeStyle = grid; c.fillStyle = mut; c.lineWidth = 1;
      tx.out.forEach(x => {
        c.beginPath(); c.moveTo(sx(x), P.t); c.lineTo(sx(x), P.t + ph); c.stroke();
        c.textAlign = 'center'; c.textBaseline = 'top'; c.fillText(NF.fmtTick(x, tx.st), sx(x), P.t + ph + 6);
      });
      ty.out.forEach(y => {
        c.beginPath(); c.moveTo(P.l, sy(y)); c.lineTo(P.l + pw, sy(y)); c.stroke();
        c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText(NF.fmtTick(y, ty.st), P.l - 6, sy(y));
      });
      if (d.ymode === 'db') {
        c.strokeStyle = mut; c.setLineDash([2, 4]); c.globalAlpha = 0.65;
        c.beginPath(); c.moveTo(P.l, sy(-3)); c.lineTo(P.l + pw, sy(-3)); c.stroke();
        c.setLineDash([]); c.globalAlpha = 1;
        c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillText('−3 dB', P.l + 4, sy(-3) - 2);
      }
      c.strokeStyle = line; c.strokeRect(P.l, P.t, pw, ph);
      c.font = '11px ' + cssv('--font', 'sans-serif'); c.fillStyle = mut;
      c.textAlign = 'center'; c.textBaseline = 'bottom';
      c.fillText(d.xmode === 'nm' ? NF.t('ui.chart.x_nm') : NF.t('ui.chart.x_thz'), P.l + pw / 2, H - 2);
      c.save(); c.translate(12, P.t + ph / 2); c.rotate(-Math.PI / 2); c.textBaseline = 'middle';
      c.fillText(d.ymode === 'db' ? '|S|² (dB)' : '|S|²', 0, 0); c.restore();

      c.save(); c.beginPath(); c.rect(P.l, P.t, pw, ph); c.clip();
      for (const s of d.series) {
        if (s.visible === false) continue;
        const col = s.color || cssv('--s1', FALLBACK[0]);
        c.strokeStyle = col; c.fillStyle = col;
        c.lineWidth = s.key === 'sum' ? 1.4 : 2.1;
        c.setLineDash(s.dash || []);
        let pen = false;
        c.beginPath();
        for (let i = 0; i < n; i++) {
          const v = (s.values || [])[i];
          if (v == null || !isFinite(v)) { pen = false; continue; }
          const y = d.ymode === 'db' ? NF.db10(v) : v;
          const X = sx(xs[i]), Y = sy(y);
          if (pen) c.lineTo(X, Y); else c.moveTo(X, Y);
          pen = true;
        }
        c.stroke();
        // Draw data points when frequencies are sparse; no smoothing interpolation.
        if (n < 80) {
          for (let i = 0; i < n; i++) {
            const v = (s.values || [])[i];
            if (v == null || !isFinite(v)) continue;
            const y = d.ymode === 'db' ? NF.db10(v) : v;
            c.beginPath(); c.arc(sx(xs[i]), sy(y), s.key === 'sum' ? 1.7 : 2.3, 0, 6.2832); c.fill();
          }
        }
      }
      c.setLineDash([]);
      const ci = NF.clamp(d.idx || 0, 0, n - 1);
      c.strokeStyle = cssv('--txt', '#ddd'); c.setLineDash([4, 3]);
      c.beginPath(); c.moveTo(sx(xs[ci]), P.t); c.lineTo(sx(xs[ci]), P.t + ph); c.stroke(); c.setLineDash([]);
      for (const s of d.series) {
        if (s.visible === false) continue;
        const v = (s.values || [])[ci];
        if (v == null || !isFinite(v)) continue;
        const y = d.ymode === 'db' ? NF.db10(v) : v;
        c.fillStyle = s.color || cssv('--s1', FALLBACK[0]);
        c.beginPath(); c.arc(sx(xs[ci]), sy(y), 3.4, 0, 6.2832); c.fill();
      }
      c.restore();

      const hi = this.hover;
      if (hi != null && hi >= 0 && hi < n) {
        const rows = d.series.filter(s => s.visible !== false);
        const bw = 224, bh = 24 + rows.length * 16;
        const hx = sx(xs[hi]);
        const bx = hx + 12 + bw > P.l + pw ? hx - 12 - bw : hx + 12;
        const by = P.t + 8;
        c.fillStyle = cssv('--panel', '#111'); c.globalAlpha = 0.94;
        c.fillRect(bx, by, bw, bh); c.globalAlpha = 1;
        c.strokeStyle = line; c.strokeRect(bx, by, bw, bh);
        c.font = '600 11px ' + cssv('--mono', 'monospace'); c.fillStyle = cssv('--txt', '#eee');
        c.textAlign = 'left'; c.textBaseline = 'top';
        c.fillText(NF.nmOf(d.freqs[hi]).toFixed(1) + ' nm · ' + NF.thzOf(d.freqs[hi]).toFixed(2) + ' THz', bx + 8, by + 6);
        c.font = '11px ' + cssv('--mono', 'monospace');
        rows.forEach((s, k) => {
          const v = (s.values || [])[hi];
          c.fillStyle = s.color || cssv('--s1', FALLBACK[0]);
          c.fillRect(bx + 8, by + 27 + k * 16, 10, 3);
          c.fillStyle = cssv('--txt', '#eee');
          const txt = v == null || !isFinite(v) ? '—' :
            (d.ymode === 'db' ? NF.db10(v).toFixed(2) + ' dB' : v.toFixed(4));
          c.fillText(s.name + '  ' + txt, bx + 22, by + 22 + k * 16);
        });
      }
      this._map = { xs: xs, sx: sx };
    }
  }

  // S-matrix: columns = injected ports, rows = output ports. Un-injected columns read "not run", never drawn as 0.
  function matrixHtml(matrix, idx, portIds) {
    if (!matrix) return '<div class="nf-empty">' + esc(NF.t('ui.chart.matrix_empty')) + '</div>';
    const S = matrix.S || {};
    let rows = (matrix.rows || Object.keys(S)).slice();
    if (!rows.length) rows = (portIds || []).slice();
    let cols = (portIds && portIds.length ? portIds : rows).slice();
    const injected = matrix.injected || [];
    if (!cols.length) cols = Object.keys(S);
    const nf = matrix.freqs || [];
    if (!rows.length || !cols.length) return '<div class="nf-empty">' + esc(NF.t('ui.chart.matrix_empty')) + '</div>';
    const i = NF.clamp(idx | 0, 0, Math.max(0, nf.length - 1));
    let h = '<table class="nf-smat"><thead><tr><th>' + esc(NF.t('ui.chart.matrix_corner')) + '</th>';
    cols.forEach(p => { h += '<th>' + esc(p) + '</th>'; });
    h += '</tr></thead><tbody>';
    rows.forEach(o => {
      h += '<tr><td class="nf-rowh"><b>' + esc(o) + '</b></td>';
      cols.forEach(q => {
        if (injected.indexOf(q) < 0) {
          h += '<td class="nf-na">' + esc(NF.t('ui.chart.not_run')) + '</td>';
          return;
        }
        const pair = S[o] && S[o][q];
        if (!pair || pair.length < 2) {
          h += '<td class="nf-na">—</td>';
          return;
        }
        const re = pair[0][i], im = pair[1][i];
        if (re == null || im == null) {
          h += '<td class="nf-na">—</td>';
          return;
        }
        const p = NF.abs2(re, im), db = NF.db10(p);
        const t = clamp01((db + 50) / 50);
        const col = NF.cmap(t);
        const lt = t > 0.72 ? ' nf-lt' : '';
        h += '<td class="nf-cell' + lt + '" style="background:rgb(' + (col[0] | 0) + ',' +
          (col[1] | 0) + ',' + (col[2] | 0) + ')" title="|S|² = ' + p.toExponential(3) + '">' +
          db.toFixed(1) + '</td>';
      });
      h += '</tr>';
    });
    h += '</tbody></table>';
    if (injected.length < cols.length) {
      h += '<div class="nf-fine">' + esc(NF.t('ui.chart.matrix_note')) + '</div>';
    }
    return h;
  }

  NF.SChart = SChart;
  NF.matrixHtml = matrixHtml;
  NF.chartXOf = xOf;
})(window);
