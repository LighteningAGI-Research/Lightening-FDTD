/* 2D layout view: draws in design coordinates; ticks, domain + PML, per-layer coloring, ports, zoom/pan, measuring, cut lines.
 * Reads the scene only (contract §3.2), issues no requests; driven by Stage.
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};
  const cssv = NF.cssv, ticks = NF.ticks, fmtTick = NF.fmtTick, label = NF.label, clamp = NF.clamp;

  class View2D {
    constructor(canvas) {
      this.canvas = canvas;
      this.scene = null;
      this.view = { k: 1, cx: 0, cy: 0, ox: 0, oy: 0 };
      this.highlight = null;
      this.measure = null;          // [{x,y},…]
      this.tool = 'pan';
      this.snap = null;
      this.onTip = null;            // (design coords | null) -> status bar
      this.cuts = { x: null, y: null };
      this._fitted = false;
      this.enabled = null;          // () -> whether this view owns the mouse; set by Stage per mode
      this._bind();
    }

    // All three views share one canvas: ignore events unless this is the active mode
    _ok() { return !this.enabled || this.enabled(); }

    // ---------------------------------------------------------------- geometry
    size() {
      const c = this.canvas;
      return [Math.max(10, c.clientWidth || c.width || 500), Math.max(10, c.clientHeight || c.height || 300)];
    }
    bounds() {
      const s = this.scene;
      if (!s) return { x: [-1, 1], y: [-1, 1] };
      if (s.domain) return { x: s.domain.x.slice(), y: s.domain.y.slice() };
      const b = (s.layout && s.layout.bbox) || [-1, -1, 1, 1], o = s.origin || [0, 0];
      const x = [b[0] + o[0], b[2] + o[0]], y = [b[1] + o[1], b[3] + o[1]];
      return { x, y };
    }
    fit() {
      const [W, H] = this.size(), b = this.bounds();
      const dw = Math.max(1e-6, b.x[1] - b.x[0]), dh = Math.max(1e-6, b.y[1] - b.y[0]);
      // Keep (cx, cy) at the canvas center (test I1); the toolbar is external, so only axis safe margins are needed
      const mx = Math.min(116, Math.max(20, W * 0.25));
      const my = Math.min(68, Math.max(20, H * 0.18));
      this.view = {
        k: Math.min(Math.max(10, W - mx) / dw, Math.max(10, H - my) / dh),
        cx: (b.x[0] + b.x[1]) / 2, cy: (b.y[0] + b.y[1]) / 2, ox: 0, oy: 0,
      };
      this._fitted = W > 10 && H > 10;
    }
    // Design coords -> screen (centered on the canvas center; test I1 relies on this)
    _toScreen(x, y) {
      const [W, H] = this.size(), v = this.view;
      return [W / 2 + v.ox + v.k * (x - v.cx), H / 2 + v.oy - v.k * (y - v.cy)];
    }
    _toWorld(sx, sy) {
      const [W, H] = this.size(), v = this.view;
      return { x: v.cx + (sx - W / 2 - v.ox) / v.k, y: v.cy - (sy - H / 2 - v.oy) / v.k };
    }

    setScene(s) {
      this.scene = s || null;
      this._paths = null;
      const b = this.bounds();
      if (this.cuts.x == null || this.cuts.x < b.x[0] || this.cuts.x > b.x[1]) this.cuts.x = (b.x[0] + b.x[1]) / 2;
      if (this.cuts.y == null || this.cuts.y < b.y[0] || this.cuts.y > b.y[1]) this.cuts.y = (b.y[0] + b.y[1]) / 2;
      this.fit();
    }

    setCuts(x, y) { if (x != null) this.cuts.x = +x; if (y != null) this.cuts.y = +y; }

    // ---------------------------------------------------------------- paths
    // One fill path per layer (even-odd) + one stroke path (skipping keyhole seam edges)
    paths() {
      if (this._paths) return this._paths;
      const s = this.scene, o = (s && s.origin) || [0, 0];
      const layers = (s && s.stack) || [];
      const byKey = {};
      layers.forEach(L => { byKey[L.layer + '/' + (L.datatype | 0)] = L; });
      const out = [];
      ((s && s.layout && s.layout.groups) || []).forEach((g, gi) => {
        const key = g.layer + '/' + (g.datatype | 0);
        const L = byKey[key];
        const fill = new Path2D(), stroke = new Path2D();
        let n = 0;
        for (const poly of g.polygons || []) {
          if (!poly || poly.length < 6) continue;
          addPoly(fill, poly, o);
          if (NF.pathWithoutSeams) NF.pathWithoutSeams(stroke, poly, o); else addPoly(stroke, poly, o);
          n++;
        }
        if (!n) return;
        out.push({ key, group: g, layer: L, fill, stroke, color: colorOf(g, L, layers), inStack: !!L });
      });
      this._paths = out;
      return out;
    }

    // ---------------------------------------------------------------- drawing
    draw() {
      const c = this.canvas;
      if (!c || !c.getContext) return;
      const { c: ctx, W, H } = NF.fitCanvas(c);
      const s = this.scene;
      if (!this._fitted && W > 10 && H > 10) this.fit();
      const b = this.bounds(), v = this.view;
      const line = cssv('--line'), grid = cssv('--grid'), mut = cssv('--mut');
      const PAD = { l: 44, r: 12, t: 12, b: 22 };
      const P = (x, y) => this._toScreen(x, y);

      ctx.save();
      pathRect(ctx, PAD.l, PAD.t, W - PAD.l - PAD.r, H - PAD.t - PAD.b);
      if (ctx.clip) ctx.clip();
      // Grid
      const x0 = v.cx - (W / 2 + v.ox - PAD.l) / v.k, x1 = v.cx + (PAD.l + (W - PAD.l - PAD.r) - W / 2 - v.ox) / v.k;
      const y1 = v.cy + (H / 2 + v.oy - PAD.t) / v.k, y0 = v.cy - (PAD.t + (H - PAD.t - PAD.b) - H / 2 - v.oy) / v.k;
      const tx = ticks(x0, x1, W - PAD.l - PAD.r, 90), ty = ticks(y0, y1, H - PAD.t - PAD.b, 60);
      ctx.strokeStyle = grid; ctx.lineWidth = 1;
      tx.out.forEach(x => { const [sx] = P(x, 0); ctx.beginPath(); ctx.moveTo(sx, PAD.t); ctx.lineTo(sx, H - PAD.b); ctx.stroke(); });
      ty.out.forEach(y => { const [, sy] = P(0, y); ctx.beginPath(); ctx.moveTo(PAD.l, sy); ctx.lineTo(W - PAD.r, sy); ctx.stroke(); });

      if (s && s.domain) {
        const d = s.domain, pm = (+d.pml || 0) * v.k;
        const [dx0, dy1] = P(d.x[0], d.y[1]), [dx1, dy0] = P(d.x[1], d.y[0]);
        ctx.fillStyle = cssv('--dom'); ctx.fillRect(dx0, dy1, dx1 - dx0, dy0 - dy1);
        ctx.fillStyle = cssv('--pml');
        if (pm > 0.5) {
          ctx.fillRect(dx0, dy1, dx1 - dx0, pm); ctx.fillRect(dx0, dy0 - pm, dx1 - dx0, pm);
          ctx.fillRect(dx0, dy1 + pm, pm, dy0 - dy1 - 2 * pm); ctx.fillRect(dx1 - pm, dy1 + pm, pm, dy0 - dy1 - 2 * pm);
        }
        ctx.setLineDash([6, 4]); ctx.strokeStyle = cssv('--acc'); ctx.globalAlpha = .5;
        ctx.strokeRect(dx0, dy1, dx1 - dx0, dy0 - dy1); ctx.globalAlpha = 1; ctx.setLineDash([]);
        ctx.fillStyle = mut; ctx.font = '11px ' + cssv('--font'); ctx.textAlign = 'left'; ctx.textBaseline = 'top';
        ctx.fillText(NF.t('ui.v2.domain', { pml: (+d.pml || 0) }), dx0 + 4, dy1 + 3);
      }

      // Polygons: paths are built in design coordinates; apply the world->screen transform here, then fill/stroke.
      // Divide line width by the zoom factor so strokes stay about 1 px while zooming.
      ctx.save();
      ctx.translate(W / 2 + v.ox, H / 2 + v.oy);
      ctx.scale(v.k, -v.k);
      ctx.translate(-v.cx, -v.cy);
      for (const P1 of this.paths()) {
        if (!P1.inStack) {
          ctx.strokeStyle = cssv('--dim'); ctx.globalAlpha = .5; ctx.lineWidth = .8 / v.k;
          ctx.stroke(P1.stroke); ctx.globalAlpha = 1;
          continue;
        }
        ctx.fillStyle = P1.color; ctx.globalAlpha = .85;
        ctx.fill(P1.fill, 'evenodd');
        ctx.globalAlpha = 1;
        ctx.strokeStyle = P1.color; ctx.lineWidth = .9 / v.k; ctx.stroke(P1.stroke);
      }
      ctx.restore();

      // Ports
      const ports = (s && s.ports) || [];
      ports.forEach(p => this._port(ctx, p, P));

      // Cut position lines
      if (this.cuts.x != null) this._cutLine(ctx, 'x', this.cuts.x, P, cssv('--s3'), PAD);
      if (this.cuts.y != null) this._cutLine(ctx, 'y', this.cuts.y, P, cssv('--s2'), PAD);

      // Measuring
      const ms = this.measure ? this.measure.slice() : [];
      if (ms.length === 1 && this.snap && this.tool === 'measure') ms.push(this.snap);
      if (ms.length) {
        ctx.strokeStyle = cssv('--s2'); ctx.fillStyle = cssv('--s2'); ctx.lineWidth = 1.5;
        const pts = ms.map(q => P(q.x, q.y));
        pts.forEach(([a, b]) => { ctx.beginPath(); ctx.arc(a, b, 3.4, 0, 7); ctx.fill(); });
        if (pts.length === 2) {
          ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); ctx.stroke();
          const d = Math.hypot(ms[1].x - ms[0].x, ms[1].y - ms[0].y);
          label(ctx, d.toFixed(3) + ' µm', (pts[0][0] + pts[1][0]) / 2 + 8, (pts[0][1] + pts[1][1]) / 2 - 12, cssv('--s2'), 'left');
        }
      }
      if (this.snap && this.tool === 'measure') { const [a, b] = P(this.snap.x, this.snap.y); ctx.strokeStyle = cssv('--s2'); ctx.strokeRect(a - 5, b - 5, 10, 10); }
      ctx.restore();

      // Axes
      ctx.strokeStyle = line; ctx.beginPath(); ctx.moveTo(PAD.l, PAD.t); ctx.lineTo(PAD.l, H - PAD.b); ctx.lineTo(W - PAD.r, H - PAD.b); ctx.stroke();
      ctx.fillStyle = mut; ctx.font = '11px ' + cssv('--mono');
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      tx.out.forEach(x => { const [sx] = P(x, 0); if (sx > PAD.l + 14 && sx < W - PAD.r) ctx.fillText(fmtTick(x, tx.st), sx, H - PAD.b + 5); });
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      ty.out.forEach(y => { const [, sy] = P(0, y); if (sy > PAD.t + 4 && sy < H - PAD.b - 4) ctx.fillText(fmtTick(y, ty.st), PAD.l - 6, sy); });
      ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText('µm', 6, H - PAD.b + 5);

      if (s && s.layout && s.layout.decimated) {
        ctx.fillStyle = cssv('--warn'); ctx.font = '11px ' + cssv('--font');
        ctx.textAlign = 'right'; ctx.fillText(NF.t('ui.v2.decimated', { shown: s.layout.shown_polys || s.layout.shown || '?', total: s.layout.total_polys || s.layout.count || '?' }), W - PAD.r - 6, PAD.t + 4);
      }
    }

    _cutLine(ctx, axis, at, P, col, PAD) {
      const pad = PAD || { l: 44, r: 12, t: 12, b: 22 };
      const [W, H] = this.size();
      ctx.save(); ctx.strokeStyle = col; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.2; ctx.globalAlpha = .85;
      ctx.beginPath();
      if (axis === 'x') { const [sx] = P(at, 0); ctx.moveTo(sx, pad.t); ctx.lineTo(sx, H - pad.b); }
      else { const [, sy] = P(0, at); ctx.moveTo(pad.l, sy); ctx.lineTo(W - pad.r, sy); }
      ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
      ctx.fillStyle = col; ctx.font = '11px ' + cssv('--font');
      if (axis === 'x') {
        const [sx] = P(at, 0);
        ctx.textAlign = 'left'; ctx.textBaseline = 'top';
        ctx.fillText('A–A′ x=' + (+at).toFixed(2), sx + 4, pad.t + 6);
      } else {
        const [, sy] = P(0, at);
        ctx.textAlign = 'left'; ctx.textBaseline = 'top';
        ctx.fillText('B–B′ y=' + (+at).toFixed(2), pad.l + 6, sy + 3);
      }
      ctx.restore();
    }

    _port(ctx, p, P) {
      const on = p.enabled !== false;
      const hl = this.highlight === p.id;
      const w = portWindow(p, this.scene);
      const col = on ? cssv('--port') : cssv('--dim');
      let a, b;
      if (p.axis === 'x') { a = P(p.pos, w.lo); b = P(p.pos, w.hi); } else { a = P(w.lo, p.pos); b = P(w.hi, p.pos); }
      if (hl) {
        ctx.fillStyle = cssv('--port'); ctx.globalAlpha = .15;
        if (p.axis === 'x') ctx.fillRect(Math.min(a[0], b[0]) - 6, Math.min(a[1], b[1]), 12, Math.abs(b[1] - a[1]));
        else ctx.fillRect(Math.min(a[0], b[0]), Math.min(a[1], b[1]) - 6, Math.abs(b[0] - a[0]), 12);
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = col; ctx.lineWidth = hl ? 3 : 2;
      if (!on) ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
      [a, b].forEach(([x, y]) => {
        ctx.beginPath();
        if (p.axis === 'x') { ctx.moveTo(x, y - 4); ctx.lineTo(x, y + 4); } else { ctx.moveTo(x - 4, y); ctx.lineTo(x + 4, y); }
        ctx.stroke();
      });
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const txt = p.id + (p.clipped ? ' ▲' : '') + (w.auto ? '' : '');
      if (p.axis === 'x') label(ctx, txt, mid[0], mid[1] + (p.sign > 0 ? -16 : 16), col, 'center');
      else label(ctx, txt, mid[0] + (p.sign > 0 ? 10 : -10), mid[1], col, p.sign > 0 ? 'left' : 'right');
      if (p.inject && on) {
        // Injection arrow: points into the simulation domain
        const dir = p.axis === 'x' ? [p.sign > 0 ? 1 : -1, 0] : [0, p.sign > 0 ? 1 : -1];
        const t = P(p.pos + dir[0] * 0.6, p.pos * 0 + (p.axis === 'x' ? p.center : p.pos) + dir[1] * 0.6);
        ctx.fillStyle = cssv('--port');
        ctx.beginPath(); ctx.arc(t[0], t[1], 3, 0, 7); ctx.fill();
      }
    }

    // ---------------------------------------------------------------- interaction
    hitPort(sx, sy) {
      const w = this._toWorld(sx, sy), tol = 9 / this.view.k;
      for (const p of (this.scene && this.scene.ports) || []) {
        const pw = portWindow(p, this.scene);
        if (p.axis === 'x') {
          if (Math.abs(w.x - p.pos) < tol && w.y >= pw.lo - tol && w.y <= pw.hi + tol) return p.id;
        } else if (Math.abs(w.y - p.pos) < tol && w.x >= pw.lo - tol && w.x <= pw.hi + tol) return p.id;
      }
      return null;
    }

    nearestVertex(w, px) {
      let best = null, bd = (px || 10) / this.view.k;
      for (const g of (this.scene && this.scene.layout && this.scene.layout.groups) || []) {
        const o = (this.scene && this.scene.origin) || [0, 0];
        for (const poly of g.polygons || []) {
          for (let i = 0; i < poly.length; i += 2) {
            const x = poly[i] + o[0], y = poly[i + 1] + o[1];
            const d = Math.hypot(x - w.x, y - w.y);
            if (d < bd) { bd = d; best = { x, y }; }
          }
        }
      }
      return best;
    }

    _bind() {
      const c = this.canvas;
      if (!c || !c.addEventListener) return;
      let drag = null;
      c.addEventListener('wheel', e => {
        if (!this._ok() || !this.scene || !e.deltaY) return;
        e.preventDefault();
        const r = c.getBoundingClientRect ? c.getBoundingClientRect() : { left: 0, top: 0 };
        const sx = e.clientX - r.left, sy = e.clientY - r.top;
        const before = this._toWorld(sx, sy);
        const f = e.deltaY < 0 ? 1.12 : 1 / 1.12;
        this.view.k = clamp(this.view.k * f, 1e-3, 1e6);
        const after = this._toWorld(sx, sy);
        this.view.cx += before.x - after.x;
        this.view.cy += before.y - after.y;
        this.draw();
      }, { passive: false });

      const down = e => {
        if (!this._ok()) return;
        const r = c.getBoundingClientRect ? c.getBoundingClientRect() : { left: 0, top: 0 };
        const sx = e.clientX - r.left, sy = e.clientY - r.top;
        if (this.tool === 'measure') {
          const w = this._toWorld(sx, sy), v = this.nearestVertex(w);
          const pt = v || w;
          if (!this.measure || this.measure.length >= 2) this.measure = [pt];
          else this.measure.push(pt);
          this.draw();
          return;
        }
        drag = { sx, sy, ox: this.view.ox, oy: this.view.oy };
      };
      const move = e => {
        if (!this._ok()) return;
        const r = c.getBoundingClientRect ? c.getBoundingClientRect() : { left: 0, top: 0 };
        const sx = e.clientX - r.left, sy = e.clientY - r.top;
        if (drag) {
          this.view.ox = drag.ox + (sx - drag.sx); this.view.oy = drag.oy + (sy - drag.sy);
          this.draw(); return;
        }
        const w = this._toWorld(sx, sy);
        if (this.tool === 'measure') this.snap = this.nearestVertex(w);
        if (this.onTip) this.onTip(w);
        const id = this.hitPort(sx, sy);
        if (c.style) c.style.cursor = id ? 'pointer' : this.tool === 'measure' ? 'crosshair' : 'grab';
        if (this._hover !== id) { this._hover = id; if (this.onHover) this.onHover(id); }
        if (this.snap) this.draw();
      };
      const up = () => { drag = null; };
      c.addEventListener('pointerdown', down);
      c.addEventListener('pointermove', move);
      c.addEventListener('pointerup', up);
      c.addEventListener('pointercancel', up);
      c.addEventListener('pointerleave', () => { up(); if (this._ok() && this.onTip) this.onTip(null); });
      c.addEventListener('dblclick', () => { if (!this._ok()) return; this.fit(); this.draw(); });
      c.addEventListener('click', e => {
        if (!this._ok()) return;
        const r = c.getBoundingClientRect ? c.getBoundingClientRect() : { left: 0, top: 0 };
        const id = this.hitPort(e.clientX - r.left, e.clientY - r.top);
        if (id && this.onPortClick) this.onPortClick(id, [e.clientX - r.left, e.clientY - r.top]);
      });
    }
  }

  // Port transverse extent: explicit windows use lo/hi; auto windows use center ± (width/2 + margin)
  function portWindow(p, scene) {
    const m = (p.window && p.window.margin) || 0.3;
    if (p.window && p.window.auto === false && p.window.lo && p.window.hi) {
      const k = p.axis === 'x' ? 'y' : 'x';
      return { lo: +p.window.lo[k], hi: +p.window.hi[k], auto: false };
    }
    const c = +p.center || 0, half = (+p.width || 0) / 2 + m;
    return { lo: c - half, hi: c + half, auto: true };
  }

  // Rectangle path: avoid ctx.rect; test stubs only need moveTo/lineTo
  function pathRect(ctx, x, y, w, h) {
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + h); ctx.lineTo(x, y + h); ctx.closePath();
  }

  function addPoly(path, poly, o) {
    const n = poly.length / 2;
    path.moveTo(poly[0] + o[0], poly[1] + o[1]);
    for (let i = 1; i < n; i++) path.lineTo(poly[2 * i] + o[0], poly[2 * i + 1] + o[1]);
    path.closePath();
  }

  function colorOf(g, layer, layers) {
    if (layer) {
      const idx = layers.indexOf(layer);
      return idx === 0 ? cssv('--wg') : idx === 1 ? cssv('--wg2') : cssv('--s' + ((idx % 4) + 1));
    }
    return g.color || cssv('--dim');
  }

  NF.View2D = View2D;
  NF.portWindow = portWindow;
})(window);
