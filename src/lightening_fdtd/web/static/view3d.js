/* 3D viewport: orthographic projection + painter's algorithm. Extrudes each layer's polygons along z into slabs per scene.stack;
 * layers get distinct colors (--wg / --wg2 / --s1..); port faces are drawn over their real window z range.
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};
  const cssv = NF.cssv, clamp = NF.clamp, label = NF.label, rgbOf = NF.rgbOf;

  class View3D {
    constructor(canvas) {
      this.canvas = canvas;
      this.scene = null;
      this.v = { yaw: -0.62, pitch: 0.62, ez: 4, k: 0, ox: 0, oy: 0 };
      this.activePreset = 'iso';
      this.onViewChange = null;
      this.showDomain = true;
      this.ports = true;
      this.enabled = null;          // () -> whether this view owns the mouse; set by Stage per mode
      this._mesh = null;
      this._k0 = 0;
      this._fitted = false;
      this._raf = 0;
      this._dirty = false;
      this._vel = { yaw: 0, pitch: 0 };
      this._targetK = null;
      this._anim = null;
      this._lastT = 0;
      this._bind();
    }

    // All three views share one canvas: ignore events unless this is the active mode
    _ok() { return !this.enabled || this.enabled(); }

    _stopAnim() {
      this._vel.yaw = 0; this._vel.pitch = 0;
      this._targetK = null; this._anim = null;
      if (this._raf && global.cancelAnimationFrame) {
        global.cancelAnimationFrame(this._raf);
        this._raf = 0;
      }
    }

    _schedule() {
      if (typeof global.requestAnimationFrame !== 'function') {
        this._dirty = false;
        this.draw();
        return;
      }
      this._dirty = true;
      if (this._raf) return;
      this._lastT = (global.performance && global.performance.now) ? global.performance.now() : Date.now();
      const tick = now => {
        this._raf = 0;
        const dt = clamp((now - this._lastT) || 16.67, 4, 48);
        this._lastT = now;
        let more = false;

        // 1. Smooth transitions for view presets / reset
        if (this._anim) {
          const a = this._anim;
          const t = clamp((now - a.t0) / a.dur, 0, 1);
          const e = 1 - Math.pow(1 - t, 3);
          this.v.yaw = a.yaw0 + (a.yaw1 - a.yaw0) * e;
          this.v.pitch = a.pitch0 + (a.pitch1 - a.pitch0) * e;
          if (a.ez1 != null) this.v.ez = a.ez0 + (a.ez1 - a.ez0) * e;
          const W = this.canvas.clientWidth || 500, H = this.canvas.clientHeight || 300;
          this.fit(W, H);
          this._dirty = true;
          if (t < 1) more = true; else this._anim = null;
        }

        // 2. Inertial damped rotation
        if (Math.abs(this._vel.yaw) > 1e-4 || Math.abs(this._vel.pitch) > 1e-4) {
          const decay = Math.pow(0.86, dt / 16.67);
          this.v.yaw += this._vel.yaw * (dt / 16.67);
          const nextP = clamp(this.v.pitch + this._vel.pitch * (dt / 16.67), -1.45, 1.45);
          if (Math.abs(nextP - this.v.pitch) < 1e-6) this._vel.pitch = 0;
          this.v.pitch = nextP;
          this._vel.yaw *= decay;
          this._vel.pitch *= decay;
          this._dirty = true;
          if (Math.abs(this._vel.yaw) > 1e-4 || Math.abs(this._vel.pitch) > 1e-4) more = true;
          else { this._vel.yaw = 0; this._vel.pitch = 0; }
        }

        // 3. Smooth zoom interpolation
        if (this._targetK != null) {
          const prevK = this.v.k || 1;
          const alpha = 1 - Math.pow(0.001, dt / 1000);
          const nextK = Math.abs(this._targetK - prevK) < prevK * 0.002 ? this._targetK : prevK + (this._targetK - prevK) * alpha;
          const f = nextK / prevK;
          this.v.k = nextK;
          this.v.ox *= f;
          this.v.oy *= f;
          this._dirty = true;
          if (nextK !== this._targetK) more = true; else this._targetK = null;
        }

        if (this._dirty && this._ok()) {
          this._dirty = false;
          this.draw();
        }
        if (more && this._ok()) this._raf = global.requestAnimationFrame(tick);
      };
      this._raf = global.requestAnimationFrame(tick);
    }

    setScene(s) { this._stopAnim(); this.scene = s || null; this._mesh = null; this.v.k = 0; this._k0 = 0; this._fitted = false; }

    // Per-layer extrusion mesh: entries carry {id, z:[z0,z1], faces}
    mesh() {
      const s = this.scene;
      if (!s) return [];
      const o = s.origin || [0, 0];
      const key = JSON.stringify((s.stack || []).map(L => [L.layer, L.datatype, L.z])) + '|' +
        o[0] + ',' + o[1] + '|' + ((s.layout && s.layout.groups) || []).length;
      if (this._mesh && this._mesh.key === key) return this._mesh.out;
      const groups = {};
      for (const g of (s.layout && s.layout.groups) || []) groups[g.layer + '/' + (g.datatype | 0)] = g;
      const out = [];
      (s.stack || []).forEach((L, idx) => {
        const g = groups[L.layer + '/' + (L.datatype | 0)];
        if (!g) return;
        const z0 = +L.z[0], z1 = +L.z[1];
        const entry = { id: L.id, idx, z: [z0, z1], layer: L.layer, datatype: L.datatype, faces: [] };
        const polysPts = [];
        const allEdges = [];
        for (const poly of g.polygons || []) {
          if (!poly || poly.length < 6) continue;
          const n = poly.length / 2, pts = [];
          for (let i = 0; i < n; i++) pts.push([poly[2 * i] + o[0], poly[2 * i + 1] + o[1]]);
          // Normalize to counter-clockwise so sidewall normals point outward
          let area2 = 0;
          for (let i = 0; i < n; i++) {
            const a = pts[i], b = pts[(i + 1) % n];
            area2 += a[0] * b[1] - b[0] * a[1];
          }
          if (area2 < 0) pts.reverse();
          polysPts.push(pts);
          entry.faces.push({ p: pts.map(([x, y]) => [x, y, z1]), n: [0, 0, 1], top: true });
          entry.faces.push({ p: pts.slice().reverse().map(([x, y]) => [x, y, z0]), n: [0, 0, -1], bot: true });
          for (let i = 0; i < n; i++) {
            const a = pts[i], b = pts[(i + 1) % n];
            const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
            if (len < 1e-9) continue;
            allEdges.push({ a, b, dx, dy, len });
          }
        }
        // Drop internal seam edges that coincide in opposite directions within a layer (half-ring joints, straight-to-bend junctions, keyhole seams)
        const skipEdge = new Set();
        const tol = 1e-5;
        for (let i = 0; i < allEdges.length; i++) {
          if (skipEdge.has(i)) continue;
          const e1 = allEdges[i];
          for (let j = i + 1; j < allEdges.length; j++) {
            if (skipEdge.has(j)) continue;
            const e2 = allEdges[j];
            if (Math.abs(e1.a[0] - e2.b[0]) <= tol && Math.abs(e1.a[1] - e2.b[1]) <= tol &&
                Math.abs(e1.b[0] - e2.a[0]) <= tol && Math.abs(e1.b[1] - e2.a[1]) <= tol) {
              skipEdge.add(i); skipEdge.add(j);
              break;
            }
          }
        }
        // Subdivide long sidewalls (<= 2 µm) so painter sorting stays correct at grazing angles
        for (let i = 0; i < allEdges.length; i++) {
          if (skipEdge.has(i)) continue;
          const e = allEdges[i];
          const nx = e.dy / e.len, ny = -e.dx / e.len;
          const segs = Math.max(1, Math.ceil(e.len / 2.0));
          for (let k = 0; k < segs; k++) {
            const t0 = k / segs, t1 = (k + 1) / segs;
            const ax = e.a[0] + e.dx * t0, ay = e.a[1] + e.dy * t0;
            const bx = e.a[0] + e.dx * t1, by = e.a[1] + e.dy * t1;
            entry.faces.push({
              p: [[ax, ay, z0], [bx, by, z0], [bx, by, z1], [ax, ay, z1]],
              n: [nx, ny, 0],
            });
          }
        }
        out.push(entry);
      });
      this._mesh = { key, out };
      return out;
    }

    zRange() {
      const s = this.scene;
      if (!s || !(s.stack || []).length) return [-0.5, 0.5];
      return [Math.min.apply(null, s.stack.map(L => +L.z[0])), Math.max.apply(null, s.stack.map(L => +L.z[1]))];
    }

    rot() {
      const v = this.v, ca = Math.cos(v.yaw), sa = Math.sin(v.yaw), cp = Math.cos(v.pitch), sp = Math.sin(v.pitch);
      return (x, y, z) => {
        const zz = z * v.ez, x1 = x * ca - y * sa, y1 = x * sa + y * ca;
        return [x1, y1 * sp + zz * cp, y1 * cp - zz * sp];
      };
    }

    fit(W, H) {
      const s = this.scene;
      if (!s) return;
      const R = this.rot(), [z0, z1] = this.zRange();
      const o = s.origin || [0, 0];
      const bb = (s.layout && s.layout.bbox) || [-1, -1, 1, 1];
      const b = s.domain ? { x: s.domain.x, y: s.domain.y }
        : { x: [bb[0] + o[0], bb[2] + o[0]], y: [bb[1] + o[1], bb[3] + o[1]] };
      let a = [1e9, -1e9, 1e9, -1e9];
      [b.x[0], b.x[1]].forEach(x => [b.y[0], b.y[1]].forEach(y => [z0, z1 + 0.4].forEach(z => {
        const [u, w] = R(x, y, z);
        a = [Math.min(a[0], u), Math.max(a[1], u), Math.min(a[2], w), Math.max(a[3], w)];
      })));
      const v = this.v;
      v.k = Math.min(Math.max(10, W - 84) / Math.max(1e-6, a[1] - a[0]), Math.max(10, H - 64) / Math.max(1e-6, a[3] - a[2]));
      v.ox = -v.k * (a[0] + a[1]) / 2;
      v.oy = v.k * (a[2] + a[3]) / 2;
      this._k0 = v.k;
      this._fitted = W > 10 && H > 10;
    }

    draw() {
      const c = this.canvas;
      if (!c || !c.getContext) return;
      const { c: ctx, W, H } = NF.fitCanvas(c);
      const s = this.scene;
      // Read all theme colors once per frame to avoid repeated getComputedStyle during fast drags
      const pal = {
        font: '11px ' + cssv('--font'),
        mono: '600 11px ' + (cssv('--mono') || 'monospace'),
        dim: cssv('--dim'), mut: cssv('--mut'), box: cssv('--box'), line: cssv('--line'),
        port: cssv('--port'), panel: cssv('--panel') || '#ffffff',
        layers: [
          rgbOf(cssv('--wg') || '#3b74dc'),
          rgbOf(cssv('--wg2') || '#7aa3ea'),
          rgbOf(cssv('--s3') || '#8250d6'),
          rgbOf(cssv('--s4') || '#c03b8f'),
        ],
      };
      if (!s) { ctx.fillStyle = pal.dim; ctx.font = pal.font; ctx.fillText(NF.t('ui.stage.no_layout'), 12, 20); return; }
      if (!this.v.k || (!this._fitted && W > 10 && H > 10)) this.fit(W, H);
      const v = this.v, R = this.rot();
      const T = (x, y, z) => { const [u, w, d] = R(x, y, z); return [W / 2 + v.ox + v.k * u, H / 2 + v.oy - v.k * w, d]; };
      const dm = s.domain, [z0, z1] = this.zRange();
      const bx = dm ? [[dm.x[0], dm.y[0], z0], [dm.x[1], dm.y[0], z0], [dm.x[1], dm.y[1], z0], [dm.x[0], dm.y[1], z0]]
        : null;

      const ca = Math.cos(v.yaw), sa = Math.sin(v.yaw), cp = Math.cos(v.pitch), sp = Math.sin(v.pitch);
      const fromAbove = sp >= 0;

      // Domain floor (drawn underneath when viewed from above; outline only from below so it does not occlude)
      if (bx) {
        const pr = bx.map(p => T(...p));
        ctx.beginPath(); pr.forEach(([a, b], i) => i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)); ctx.closePath();
        if (fromAbove) { ctx.fillStyle = pal.box; ctx.fill(); }
        ctx.strokeStyle = pal.line; ctx.stroke();
      }
      // Render layers strictly in z order (bottom-up from above, top-down from below);
      // within a layer draw depth-sorted visible sidewalls first, then top/bottom caps — eliminates occlusion artifacts for concave polygons, rings and multi-layer stacks
      const layers = this.mesh().slice().sort((a, b) => fromAbove ? (a.z[0] - b.z[0]) : (b.z[1] - a.z[1]));
      const shade = (col, nd) => {
        const lit = clamp(0.55 + 0.5 * (-nd), 0.4, 1.1);
        return `rgb(${clamp(col[0] * lit, 0, 255) | 0},${clamp(col[1] * lit, 0, 255) | 0},${clamp(col[2] * lit, 0, 255) | 0})`;
      };
      layers.forEach(entry => {
        const col = pal.layers[entry.idx % pal.layers.length];
        const walls = [], caps = [];
        entry.faces.forEach(f => {
          const nd = (f.n[0] * sa + f.n[1] * ca) * cp - f.n[2] * sp;
          if (nd >= 0) return;
          const pr = f.p.map(p => T(...p));
          let dep = 0;
          pr.forEach(p => { dep += p[2]; });
          dep /= pr.length;
          const item = { pr, dep, col: shade(col, nd), cap: !!(f.top || f.bot) };
          if (item.cap) caps.push(item); else walls.push(item);
        });
        walls.sort((a, b) => b.dep - a.dep);
        walls.forEach(f => {
          ctx.beginPath(); f.pr.forEach(([a, b], i) => i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)); ctx.closePath();
          ctx.fillStyle = f.col; ctx.fill(); ctx.strokeStyle = f.col; ctx.lineWidth = .6; ctx.stroke();
        });
        caps.forEach(f => {
          ctx.beginPath(); f.pr.forEach(([a, b], i) => i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)); ctx.closePath();
          ctx.fillStyle = f.col; ctx.fill('evenodd'); ctx.strokeStyle = f.col; ctx.lineWidth = .6; ctx.stroke();
        });
      });

      // Port faces
      if (this.ports) {
        (s.ports || []).forEach(p => {
          const w = portWindow(p, s);
          const zlo = p.window && p.window.auto === false && p.window.lo ? +p.window.lo.z : z0;
          const zhi = p.window && p.window.auto === false && p.window.hi ? +p.window.hi.z : z1;
          let q;
          if (p.axis === 'x') q = [[p.pos, w.lo, zlo], [p.pos, w.hi, zlo], [p.pos, w.hi, zhi], [p.pos, w.lo, zhi]];
          else q = [[w.lo, p.pos, zlo], [w.hi, p.pos, zlo], [w.hi, p.pos, zhi], [w.lo, p.pos, zhi]];
          const pr = q.map(v2 => T(...v2));
          ctx.beginPath(); pr.forEach(([a, b], i) => i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)); ctx.closePath();
          ctx.fillStyle = pal.port; ctx.globalAlpha = .18; ctx.fill(); ctx.globalAlpha = 1;
          ctx.strokeStyle = pal.port; ctx.lineWidth = 1.2;
          if (w.auto) ctx.setLineDash([4, 3]);
          ctx.stroke(); ctx.setLineDash([]);
          const mid = pr.reduce((acc, p2) => [acc[0] + p2[0] / 4, acc[1] + p2[1] / 4], [0, 0]);
          label(ctx, p.id, mid[0], mid[1] - 10, p.enabled === false ? pal.dim : pal.port, 'center');
        });
      }
      // Layer names
      const names = this.mesh().map(e => `${e.layer}/${e.datatype} z ${e.z[0].toFixed(2)}…${e.z[1].toFixed(2)}`);
      if (names.length) {
        ctx.font = pal.font; ctx.fillStyle = pal.mut; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
        ctx.fillText('z ×' + v.ez.toFixed(Math.abs(v.ez - Math.round(v.ez)) < 1e-3 ? 0 : 1), 12, H - 8);
      }
      // XYZ orientation gizmo in the top-left corner (rotates with the current yaw/pitch)
      this._drawAxes(ctx, W, H, pal);
    }

    _drawAxes(ctx, W, H, pal) {
      if (W < 140 || H < 140) return;
      const v = this.v;
      const ca = Math.cos(v.yaw), sa = Math.sin(v.yaw), cp = Math.cos(v.pitch), sp = Math.sin(v.pitch);
      const cx = 50, cy = 50, L = 26, R = 38;
      const proj = (dx, dy, dz) => {
        const x1 = dx * ca - dy * sa, y1 = dx * sa + dy * ca;
        return { u: x1, w: y1 * sp + dz * cp, d: y1 * cp - dz * sp };
      };
      const axes = [
        { k: 'X', col: '#d93838', ...proj(1, 0, 0) },
        { k: 'Y', col: '#1d9a52', ...proj(0, 1, 0) },
        { k: 'Z', col: '#2563d9', ...proj(0, 0, 1) },
      ].sort((a, b) => b.d - a.d);

      ctx.save();
      ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.fillStyle = (pal && pal.panel) || '#ffffff'; ctx.globalAlpha = 0.84; ctx.fill();
      ctx.globalAlpha = 1; ctx.strokeStyle = (pal && pal.line) || '#dde2ea'; ctx.lineWidth = 1; ctx.stroke();

      axes.forEach(a => {
        const ex = cx + a.u * L, ey = cy - a.w * L;
        const len = Math.hypot(ex - cx, ey - cy);
        ctx.globalAlpha = a.d > 0.35 ? 0.55 : 1;
        ctx.strokeStyle = a.col; ctx.fillStyle = a.col; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(ex, ey); ctx.stroke();
        if (len > 6) {
          const ux = (ex - cx) / len, uy = (ey - cy) / len;
          const ah = 5.5, aw = 2.8;
          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - ux * ah - uy * aw, ey - uy * ah + ux * aw);
          ctx.lineTo(ex - ux * ah + uy * aw, ey - uy * ah - ux * aw);
          ctx.closePath(); ctx.fill();
        }
        const lx = len > 2 ? cx + a.u * (L + 9) : cx + 8;
        const ly = len > 2 ? cy - a.w * (L + 9) : cy - 8;
        ctx.font = (pal && pal.mono) || '600 11px monospace';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(a.k, lx, ly);
      });
      ctx.globalAlpha = 1;
      ctx.fillStyle = (pal && pal.mut) || '#566072';
      ctx.beginPath(); ctx.arc(cx, cy, 2.2, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }

    _bind() {
      const c = this.canvas;
      if (!c || !c.addEventListener) return;
      let drag = null;
      const nowMs = () => (global.performance && global.performance.now) ? global.performance.now() : Date.now();
      c.addEventListener('contextmenu', e => { if (this._ok()) e.preventDefault(); });
      c.addEventListener('pointerdown', e => {
        if (!this._ok()) return;
        this._anim = null;
        this._vel.yaw = 0; this._vel.pitch = 0;
        const mode = (e.button === 2 || e.button === 1 || e.shiftKey) ? 'pan' : 'rot';
        drag = {
          mode, pid: e.pointerId,
          lx: e.clientX, ly: e.clientY, lt: nowMs(),
          ox: this.v.ox, oy: this.v.oy, sx: e.clientX, sy: e.clientY,
          vyaw: 0, vpitch: 0,
        };
        if (c.setPointerCapture && e.pointerId != null) { try { c.setPointerCapture(e.pointerId); } catch (_) {} }
        if (c.style) c.style.cursor = mode === 'pan' ? 'move' : 'grabbing';
      });
      c.addEventListener('pointermove', e => {
        if (!this._ok() || !drag) return;
        const dx = e.clientX - drag.lx, dy = e.clientY - drag.ly;
        const t = nowMs(), dt = Math.max(4, t - drag.lt);
        drag.lx = e.clientX; drag.ly = e.clientY; drag.lt = t;
        if (drag.mode === 'pan') {
          this.v.ox += dx;
          this.v.oy += dy;
          this._schedule();
          return;
        }
        const dyaw = dx * 0.0075;
        const dpitch = dy * 0.0065;
        this.v.yaw += dyaw;
        this.v.pitch = clamp(this.v.pitch + dpitch, -1.45, 1.45);
        // Smooth angular-velocity estimate for inertial coasting after release
        const scale = 16.67 / dt;
        drag.vyaw = drag.vyaw * 0.65 + clamp(dyaw * scale, -0.18, 0.18) * 0.35;
        drag.vpitch = drag.vpitch * 0.65 + clamp(dpitch * scale, -0.12, 0.12) * 0.35;
        if (this.activePreset != null) {
          this.activePreset = null;
          if (this.onViewChange) this.onViewChange();
        }
        this._schedule();
      });
      const up = e => {
        if (drag) {
          const idle = nowMs() - drag.lt;
          if (drag.mode === 'rot' && idle < 90 && (Math.abs(drag.vyaw) > 0.002 || Math.abs(drag.vpitch) > 0.002)) {
            this._vel.yaw = drag.vyaw;
            this._vel.pitch = drag.vpitch;
            this._schedule();
          }
          if (c.releasePointerCapture && drag.pid != null) { try { c.releasePointerCapture(drag.pid); } catch (_) {} }
          drag = null;
        }
        if (this._ok() && c.style) c.style.cursor = 'grab';
      };
      c.addEventListener('pointerup', up);
      c.addEventListener('pointercancel', up);
      // Wheel zooms smoothly about the canvas center without shifting the view or changing z stretch (z is controlled by the toolbar ×1/×4/×10)
      c.addEventListener('wheel', e => {
        if (!this._ok() || !this.scene || !e.deltaY) return;
        e.preventDefault();
        const W = c.clientWidth || 500, H = c.clientHeight || 300;
        if (!this.v.k || !this._fitted) this.fit(W, H);
        const v = this.v, k0 = this._k0 || v.k;
        const f = Math.exp(-clamp(e.deltaY, -120, 120) * 0.0014);
        const baseK = this._targetK != null ? this._targetK : v.k;
        const nextK = clamp(baseK * f, k0 * 0.25, k0 * 8);
        if (typeof global.requestAnimationFrame !== 'function') {
          const actualF = nextK / v.k;
          v.k = nextK; v.ox *= actualF; v.oy *= actualF;
          this.draw();
        } else {
          this._targetK = nextK;
          this._schedule();
        }
      }, { passive: false });
      c.addEventListener('dblclick', () => { if (this._ok()) this.reset(); });
    }

    _animateTo(yaw1, pitch1, ez1) {
      this._vel.yaw = 0; this._vel.pitch = 0; this._targetK = null;
      if (typeof global.requestAnimationFrame !== 'function') {
        this.v.yaw = yaw1; this.v.pitch = pitch1;
        if (ez1 != null) this.v.ez = ez1;
        this.v.k = 0; this.draw();
        return;
      }
      // Pick the shortest angular path so transitions do not take the long way after a 360° spin
      let dYaw = (yaw1 - this.v.yaw) % (Math.PI * 2);
      if (dYaw > Math.PI) dYaw -= Math.PI * 2;
      if (dYaw < -Math.PI) dYaw += Math.PI * 2;
      const now = (global.performance && global.performance.now) ? global.performance.now() : Date.now();
      this._anim = {
        t0: now, dur: 220,
        yaw0: this.v.yaw, yaw1: this.v.yaw + dYaw,
        pitch0: this.v.pitch, pitch1,
        ez0: this.v.ez, ez1: ez1 != null ? ez1 : null,
      };
      this._schedule();
    }

    preset(name) {
      if (name === 'top') { this.activePreset = 'top'; this._animateTo(0, 1.35, null); }
      else if (name === 'end') { this.activePreset = 'end'; this._animateTo(0, 0.12, null); }
      else { this.activePreset = 'iso'; this._animateTo(-0.62, 0.62, null); }
    }
    setZoom(z) { this.v.ez = z; this._schedule(); }
    reset() { this.activePreset = 'iso'; if (this.onViewChange) this.onViewChange(); this._animateTo(-0.62, 0.62, 4); }
  }

  function portWindow(p, s) {
    if (NF.portWindow) return NF.portWindow(p, s);
    return { lo: +p.center - 0.5, hi: +p.center + 0.5, auto: true };
  }

  NF.View3D = View3D;
})(window);
