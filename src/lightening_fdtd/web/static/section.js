/* Three-view sections: xy plane (with A/B cut lines) + xz (at y=y0) + yz (at x=x0).
 * Geometry cuts intersect polygons with the cut line exactly (even-odd rule); keyhole seams cancel in pairs naturally.
 * Along z it draws BOX / upper cladding / substrate (unmodeled, hatched) / PML / simulation domain.
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};
  const cssv = NF.cssv, clamp = NF.clamp, hatch = NF.hatch, ticks = NF.ticks, fmtTick = NF.fmtTick;
  const EPS = 1e-9;

  // Rectangle path: avoid ctx.rect; test stubs only need moveTo/lineTo
  function pathRect(ctx, x, y, w, h) {
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + h); ctx.lineTo(x, y + h); ctx.closePath();
  }

  // ---------------------------------------------------------------- intersection
  function lineCross(poly, axis, at) {
    const a = poly || [], out = [];
    if (a.length < 6) return out;
    const n = a.length / 2;
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, x1 = a[2 * i], y1 = a[2 * i + 1], x2 = a[2 * j], y2 = a[2 * j + 1];
      const q1 = axis === 'x' ? x1 : y1, q2 = axis === 'x' ? x2 : y2;
      const v1 = axis === 'x' ? y1 : x1, v2 = axis === 'x' ? y2 : x2;
      if (Math.abs(q2 - q1) < EPS) continue;
      // Half-open intervals so vertices are not counted twice
      if ((q1 <= at && at < q2) || (q2 <= at && at < q1)) out.push(v1 + (v2 - v1) * (at - q1) / (q2 - q1));
    }
    return out;
  }
  function parityValues(vals, eps) {
    vals.sort((a, b) => a - b);
    const out = [];
    for (let i = 0; i < vals.length;) {
      let j = i + 1;
      while (j < vals.length && Math.abs(vals[j] - vals[i]) <= eps) j++;
      if ((j - i) & 1) out.push(vals[i]);
      i = j;
    }
    return out;
  }
  function mergeIntervals(ints, eps) {
    ints = ints.filter(x => x[1] - x[0] > eps).sort((a, b) => a[0] - b[0]);
    const out = [];
    for (const q of ints) {
      const z = out[out.length - 1];
      if (z && q[0] <= z[1] + eps) z[1] = Math.max(z[1], q[1]); else out.push(q.slice());
    }
    return out;
  }
  function cutPolygons(polys, axis, at) {
    let scale = Math.max(1, Math.abs(at));
    for (const p of polys || []) for (let i = 0; i < (p || []).length; i++) scale = Math.max(scale, Math.abs(p[i]));
    const eps = 1e-9 * scale, ints = [];
    for (const p of polys || []) {
      const v = parityValues(lineCross(p, axis, at), eps);
      for (let i = 0; i + 1 < v.length; i += 2) ints.push([Math.min(v[i], v[i + 1]), Math.max(v[i], v[i + 1])]);
    }
    return mergeIntervals(ints, eps * 4);
  }
  function cutGroups(layout, axis, at, layerSet) {
    const polys = [];
    for (const g of (layout && layout.groups) || []) {
      if (layerSet && !layerSet.has(g.layer + '/' + (g.datatype | 0))) continue;
      for (const p of g.polygons || []) polys.push(p);
    }
    return cutPolygons(polys, axis, at);
  }
  // Keyhole polygons: pairs of edges with opposite direction and coincident endpoints
  function seamEdges(poly) {
    const a = poly || [], n = a.length / 2, skip = new Set();
    let tol = 1;
    for (let i = 0; i < a.length; i++) tol = Math.max(tol, Math.abs(a[i]));
    tol *= 1e-9;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const i2 = (i + 1) % n, j2 = (j + 1) % n;
      const same = Math.abs(a[2 * i] - a[2 * j2]) <= tol && Math.abs(a[2 * i + 1] - a[2 * j2 + 1]) <= tol &&
        Math.abs(a[2 * i2] - a[2 * j]) <= tol && Math.abs(a[2 * i2 + 1] - a[2 * j + 1]) <= tol;
      if (same) { skip.add(i); skip.add(j); }
    }
    return skip;
  }
  function pathWithoutSeams(ctx, poly, off) {
    const a = poly || [], n = a.length / 2;
    if (n < 3) return;
    const ox = off ? off[0] : 0, oy = off ? off[1] : 0;
    const skip = seamEdges(a);
    let started = false;
    for (let i = 0; i < n; i++) {
      if (skip.has(i)) { started = false; continue; }
      const x = a[2 * i] + ox, y = a[2 * i + 1] + oy;
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    if (started) ctx.closePath();
  }

  // ---------------------------------------------------------------- view
  class SectionView {
    constructor(canvas) {
      this.canvas = canvas;
      this.scene = null;
      this.x = 0;
      this.y = 0;
      this.activePreset = 'center';
      this._drag = null;
      this.enabled = null;          // () -> whether this view owns the mouse; set by Stage per mode
      this._bind();
    }

    // All three views share one canvas: ignore events unless this is the active mode
    _ok() { return !this.enabled || this.enabled(); }
    setScene(s) {
      this.scene = s || null;
      const d = s && s.domain;
      if (d) {
        if (!this._touchedX || this.x < d.x[0] || this.x > d.x[1]) {
          this.x = (d.x[0] + d.x[1]) / 2;
          this._touchedX = false;
        }
        if (!this._touchedY || this.y < d.y[0] || this.y > d.y[1]) {
          this.y = (d.y[0] + d.y[1]) / 2;
          this._touchedY = false;
        }
        if (!this._touchedX && !this._touchedY) this.activePreset = 'center';
      }
    }
    setCuts(x, y) {
      if (x != null) { this.x = +x; this._touchedX = true; }
      if (y != null) { this.y = +y; this._touchedY = true; }
    }
    preset(kind) {
      const s = this.scene;
      if (!s) return;
      const ports = s.ports || [];
      const first = ports[0], last = ports[ports.length - 1];
      if (kind === 'first' && first) {
        this.activePreset = 'first';
        if (first.axis === 'x') this.setCuts(first.pos, first.center); else this.setCuts(first.center, first.pos);
      } else if (kind === 'last' && last) {
        this.activePreset = 'last';
        if (last.axis === 'x') this.setCuts(last.pos, last.center); else this.setCuts(last.center, last.pos);
      } else if (s.domain) {
        this.activePreset = 'center';
        this._touchedX = this._touchedY = false;
        this.setCuts((s.domain.x[0] + s.domain.x[1]) / 2, (s.domain.y[0] + s.domain.y[1]) / 2);
      }
    }

    _rects(W, H) {
      const gap = 8, top = 10, bot = 10;
      const usableH = Math.max(80, H - top - bot);
      const leftW = Math.max(170, Math.round((W - gap * 3) * 0.46));
      const xy = { x: gap, y: top, w: leftW, h: usableH };
      const rw = Math.max(80, W - leftW - gap * 3);
      const hh = (usableH - gap) / 2;
      const xz = { x: leftW + gap * 2, y: top, w: rw, h: hh };
      const yz = { x: leftW + gap * 2, y: top + hh + gap, w: rw, h: hh };
      return { xy, xz, yz };
    }

    _xyGeom(R, s) {
      const d = s.domain || { x: [-1, 1], y: [-1, 1], pml: 0 };
      const o = s.origin || [0, 0];
      const bb = (s.layout && s.layout.bbox) || [d.x[0] - o[0], d.y[0] - o[1], d.x[1] - o[0], d.y[1] - o[1]];
      const lo = { x: Math.min(d.x[0], bb[0] + o[0]), y: Math.min(d.y[0], bb[1] + o[1]) };
      const hi = { x: Math.max(d.x[1], bb[2] + o[0]), y: Math.max(d.y[1], bb[3] + o[1]) };
      const k = Math.min((R.w - 14) / Math.max(1e-6, hi.x - lo.x), (R.h - 30) / Math.max(1e-6, hi.y - lo.y)) * 0.94;
      const cx = (lo.x + hi.x) / 2, cy = (lo.y + hi.y) / 2;
      const P = (x, y) => [R.x + R.w / 2 + k * (x - cx), R.y + 14 + (R.h - 14) / 2 - k * (y - cy)];
      const inv = (sx, sy) => ({ x: cx + (sx - (R.x + R.w / 2)) / k, y: cy - (sy - (R.y + 14 + (R.h - 14) / 2)) / k });
      return { d, o, lo, hi, k, cx, cy, P, inv };
    }

    draw() {
      const c = this.canvas;
      if (!c || !c.getContext) return;
      const { c: ctx, W, H } = NF.fitCanvas(c);
      ctx.fillStyle = cssv('--panel'); ctx.fillRect(0, 0, W, H);
      const s = this.scene;
      ctx.font = '11px ' + cssv('--font'); ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      if (!s) { ctx.fillStyle = cssv('--dim'); ctx.fillText(NF.t('ui.stage.no_layout'), 12, 56); return; }

      const { xy, xz, yz } = this._rects(W, H);
      this._drawXY(ctx, s, xy);
      this._drawFace(ctx, s, xz, 'x');
      this._drawFace(ctx, s, yz, 'y');
    }

    _panel(ctx, R, title) {
      ctx.strokeStyle = cssv('--line'); pathRect(ctx, R.x, R.y, R.w, R.h); ctx.stroke();
      ctx.fillStyle = cssv('--mut'); ctx.font = '11px ' + cssv('--font');
      ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      ctx.fillText(title, R.x + 6, R.y + 4);
    }

    _drawXY(ctx, s, R) {
      const { d, o, lo, hi, P } = this._xyGeom(R, s);

      ctx.save(); pathRect(ctx, R.x, R.y, R.w, R.h); if (ctx.clip) ctx.clip();
      ctx.strokeStyle = cssv('--line'); pathRect(ctx, R.x, R.y, R.w, R.h); ctx.stroke();
      // Simulation domain
      const a = P(d.x[0], d.y[1]), b = P(d.x[1], d.y[0]);
      ctx.fillStyle = cssv('--dom'); ctx.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
      // Geometry
      for (const g of (s.layout && s.layout.groups) || []) {
        const L = (s.stack || []).find(q => q.layer === g.layer && (q.datatype | 0) === (g.datatype | 0));
        ctx.beginPath();
        for (const poly of g.polygons || []) {
          const n = poly.length / 2;
          for (let i = 0; i < n; i++) {
            const [sx, sy] = P(poly[2 * i] + o[0], poly[2 * i + 1] + o[1]);
            if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }
          ctx.closePath();
        }
        if (L) { ctx.fillStyle = cssv('--wg'); ctx.globalAlpha = .9; ctx.fill('evenodd'); ctx.globalAlpha = 1; ctx.strokeStyle = cssv('--wgline'); }
        else { ctx.strokeStyle = cssv('--dim'); ctx.globalAlpha = .55; }
        ctx.lineWidth = .8; ctx.stroke(); ctx.globalAlpha = 1;
      }
      // Cut lines
      const v1 = P(this.x, lo.y), v2 = P(this.x, hi.y);
      ctx.strokeStyle = cssv('--s3'); ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(v1[0], v1[1]); ctx.lineTo(v2[0], v2[1]); ctx.stroke();
      const h1 = P(lo.x, this.y), h2 = P(hi.x, this.y);
      ctx.strokeStyle = cssv('--s2');
      ctx.beginPath(); ctx.moveTo(h1[0], h1[1]); ctx.lineTo(h2[0], h2[1]); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = cssv('--s3'); ctx.fillText('A–A′ x=' + this.x.toFixed(2), v1[0] + 4, R.y + 4);
      ctx.fillStyle = cssv('--s2'); ctx.fillText('B–B′ y=' + this.y.toFixed(2), h1[0] + 4, h1[1] - 14);
      ctx.restore();
      ctx.fillStyle = cssv('--dim'); ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.fillText(NF.t('ui.sec.xy'), R.x + 6, R.y + R.h - 4);
    }

    _drawFace(ctx, s, R, axis) {
      const d = s.domain;
      if (!d) return;
      const o = s.origin || [0, 0];
      const along = axis === 'x' ? d.x : d.y;
      const at = axis === 'x' ? this.y : this.x;
      const [z0, z1] = zRange(s);
      const zPad = (z1 - z0) * 0.45 + 0.15;
      const zlo = z0 - zPad, zhi = z1 + zPad;
      const padL = 30, padR = 8, padT = 18, padB = 18;
      const kx = (R.w - padL - padR) / Math.max(1e-6, along[1] - along[0]);
      const kz = (R.h - padT - padB) / Math.max(1e-6, zhi - zlo);
      const X = v => R.x + padL + (v - along[0]) * kx;
      const Z = z => R.y + padT + (zhi - z) * kz;

      this._panel(ctx, R, axis === 'x' ? NF.t('ui.sec.xz', { y: this.y.toFixed(3) }) : NF.t('ui.sec.yz', { x: this.x.toFixed(3) }));
      ctx.save(); pathRect(ctx, R.x, R.y, R.w, R.h); if (ctx.clip) ctx.clip();
      // Upper cladding (z > z0) and substrate (z < z0, unmodeled hatch)
      ctx.fillStyle = cssv('--clad'); ctx.fillRect(R.x + padL, Z(zhi), R.w - padL - padR, Z(z0) - Z(zhi));
      hatch(ctx, R.x + padL, Z(z0), R.w - padL - padR, Z(zlo) - Z(z0), cssv('--line'));
      // PML side strips
      const pm = (+d.pml || 0);
      ctx.fillStyle = cssv('--pml'); ctx.globalAlpha = .55;
      ctx.fillRect(X(along[0]), Z(z1), pm * kx, (z1 - z0) * kz);
      ctx.fillRect(X(along[1]) - pm * kx, Z(z1), pm * kx, (z1 - z0) * kz);
      ctx.globalAlpha = 1;
      // Layer cuts: the x-z face fixes y (cut along y, returns x intervals); the y-z face fixes x (cut along x, returns y intervals)
      const cutAxis = axis === 'x' ? 'y' : 'x';
      const alongOff = axis === 'x' ? o[0] : o[1];
      const atOff = axis === 'x' ? o[1] : o[0];
      const cuts = [];
      (s.stack || []).forEach((L, i) => {
        const polys = [];
        for (const g of (s.layout && s.layout.groups) || []) {
          if (g.layer === L.layer && (g.datatype | 0) === (L.datatype | 0)) for (const p of g.polygons || []) polys.push(p);
        }
        const ints = cutPolygons(polys, cutAxis, at - atOff);
        cuts.push({ L, ints, i });
        ctx.fillStyle = i === 0 ? cssv('--wg') : cssv('--wg2');
        for (const q of ints) {
          ctx.fillRect(X(q[0] + alongOff), Z(+L.z[1]),
            Math.max(1, (q[1] - q[0]) * kx), Math.max(2, (+L.z[1] - +L.z[0]) * kz));
        }
      });
      ctx.restore();
      // Axes
      ctx.fillStyle = cssv('--mut'); ctx.font = '10px ' + cssv('--mono'); ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      const t = ticks(along[0], along[1], R.w, 90);
      t.out.forEach(v => { const sx = X(v); if (sx > R.x + padL && sx < R.x + R.w - padR) ctx.fillText(fmtTick(v, t.st), sx, R.y + R.h - 13); });
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      [zlo, 0, z1].forEach(z => { ctx.fillText((+z).toFixed(2), R.x + padL - 4, Z(z)); });
      // yz: annotate widths and gaps
      if (axis === 'y' && cuts.length && cuts[0].ints.length) {
        const parts = cuts[0].ints.map(q => NF.t('ui.sec.width', { lo: (q[0] + o[1]).toFixed(2), hi: (q[1] + o[1]).toFixed(2), w: (q[1] - q[0]).toFixed(3) }));
        ctx.fillStyle = cssv('--mut'); ctx.textAlign = 'right'; ctx.textBaseline = 'top';
        ctx.fillText(parts.join(' · ').slice(0, 60), R.x + R.w - 8, R.y + 4);
      }
      ctx.fillStyle = cssv('--dim'); ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.fillText('µm', R.x + 6, R.y + R.h - 2);
    }

    _bind() {
      const c = this.canvas;
      if (!c || !c.addEventListener) return;
      const pick = e => {
        const r = c.getBoundingClientRect ? c.getBoundingClientRect() : { left: 0, top: 0 };
        return [e.clientX - r.left, e.clientY - r.top];
      };
      c.addEventListener('pointerdown', e => {
        if (!this._ok() || !this.scene) return;
        const [sx, sy] = pick(e);
        const W = c.clientWidth || 500, H = c.clientHeight || 300;
        const { xy } = this._rects(W, H);
        if (sx < xy.x || sx > xy.x + xy.w || sy < xy.y || sy > xy.y + xy.h) return;
        const g = this._xyGeom(xy, this.scene);
        const w = g.inv(sx, sy);
        const dxPx = Math.abs(w.x - this.x) * g.k, dyPx = Math.abs(w.y - this.y) * g.k;
        const axis = dxPx < 14 && dxPx <= dyPx ? 'x' : dyPx < 14 ? 'y' : 'both';
        this._drag = { axis };
        this._dragTo(sx, sy);
      });
      c.addEventListener('pointermove', e => {
        if (!this._ok() || !this._drag) return;
        const [sx, sy] = pick(e);
        this._dragTo(sx, sy);
      });
      const up = () => { this._drag = null; };
      c.addEventListener('pointerup', up);
      c.addEventListener('pointercancel', up);
      c.addEventListener('pointerleave', up);
    }
    // Lets Stage convert screen coordinates into cut positions
    dragToScreen(sx, sy) { this._dragTo(sx, sy); }
    _dragTo(sx, sy) {
      const c = this.canvas, W = c.clientWidth || 500, H = c.clientHeight || 300;
      const s = this.scene;
      if (!s || !s.domain) return;
      const { xy } = this._rects(W, H);
      const g = this._xyGeom(xy, s);
      const w = g.inv(sx, sy);
      const wx = clamp(w.x, g.d.x[0], g.d.x[1]);
      const wy = clamp(w.y, g.d.y[0], g.d.y[1]);
      const axis = this._drag && this._drag.axis;
      let moved = false;
      if (axis === 'x') { this.setCuts(wx, null); moved = true; }
      else if (axis === 'y') { this.setCuts(null, wy); moved = true; }
      else if (axis === 'both') { this.setCuts(wx, wy); moved = true; }
      else {
        const dxL = Math.abs(wx - this.x), dyL = Math.abs(wy - this.y);
        if (dxL * g.k < 14 && dxL <= dyL) { this.setCuts(wx, null); moved = true; }
        else if (dyL * g.k < 14) { this.setCuts(null, wy); moved = true; }
      }
      if (moved) this.activePreset = null;
      if (this.onChange) this.onChange(this.x, this.y);
    }
  }

  function zRange(s) {
    if (!s || !(s.stack || []).length) return [-0.3, 0.3];
    return [Math.min.apply(null, s.stack.map(L => +L.z[0])), Math.max.apply(null, s.stack.map(L => +L.z[1]))];
  }

  NF.cutPolygons = cutPolygons;
  NF.cutGroups = cutGroups;
  NF.seamEdges = seamEdges;
  NF.pathWithoutSeams = pathWithoutSeams;
  NF.SectionView = SectionView;
})(window);
