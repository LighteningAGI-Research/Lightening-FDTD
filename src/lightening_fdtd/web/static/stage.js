/* Viewport Stage: owns one canvas and switches between 2D / 3D / three-view sections.
 * Consumes only the scene (contract §3.2), issues no requests; writes toolbar, legend and status bar into its three containers.
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};
  const cssv = NF.cssv, esc = NF.esc;

  class Stage {
    constructor(canvas, opt) {
      this.canvas = canvas;
      this.opt = opt || {};
      this.scene = null;
      this.mode = '2d';
      this.highlight = null;
      this.ev = NF.emitter();
      this.v2 = NF.View2D ? new NF.View2D(canvas) : null;
      this.v3 = NF.View3D ? new NF.View3D(canvas) : null;
      this.sec = NF.SectionView ? new NF.SectionView(canvas) : null;
      if (this.v2) {
        this.v2.onPortClick = (id, xy) => this.ev.emit('portclick', id, xy);
        this.v2.onHover = id => this.ev.emit('porthover', id);
        this.v2.onTip = w => this.statusTip(w);
      }
      if (this.v3) {
        this.v3.onViewChange = () => this.renderTools();
      }
      if (this.sec) {
        this.sec.onChange = (x, y) => { if (this.v2) this.v2.setCuts(x, y); this.renderTools(); this.draw(); };
      }
      this._bind();
      this._syncActive();
    }

    // All three views share one canvas; only the active mode receives events.
    _syncActive() {
      if (this.v2) this.v2.enabled = () => this.mode === '2d';
      if (this.v3) this.v3.enabled = () => this.mode === '3d';
      if (this.sec) this.sec.enabled = () => this.mode === 'sec';
      if (this.canvas && this.canvas.style) this.canvas.style.cursor = (this.mode === '2d' || this.mode === '3d') ? 'grab' : 'default';
    }

    on(ev, fn) { return this.ev.on(ev, fn); }

    setScene(s) {
      this.scene = s || null;
      if (this.v2) this.v2.setScene(this.scene);
      if (this.v3) this.v3.setScene(this.scene);
      if (this.sec) this.sec.setScene(this.scene);
      this.renderTools(); this.renderLegend();
      this.draw();
    }

    setMode(m) {
      if (['2d', '3d', 'sec'].indexOf(m) < 0) return;
      if (this.v3 && this.v3._stopAnim && m !== '3d') this.v3._stopAnim();
      this.mode = m;
      this._syncActive();
      this.renderTools(); this.renderLegend();
      this.draw();
      this.ev.emit('mode', m);
    }

    highlightPort(id) { this.highlight = id; if (this.v2) this.v2.highlight = id; this.draw(); }

    redraw() { this.draw(); }

    draw() {
      if (!this.canvas) return;
      const hint = this.opt.hint;
      const v = this.mode === '2d' ? this.v2 : this.mode === '3d' ? this.v3 : this.sec;
      if (!v) {
        if (hint) hint.classList.remove('hide');
        return;
      }
      if (hint) hint.classList.add('hide');
      try { v.draw(); } catch (e) { console.error(e); }
      this.statusTip(null);
    }

    statusTip(w) {
      const st = this.opt.status;
      if (!st) return;
      if (!w) { st.innerHTML = this._baseStatus(); return; }
      const s = this.scene || {};
      const d = s.domain;
      const bits = [`x ${w.x.toFixed(3)} · y ${w.y.toFixed(3)} µm`];
      if (d && w.x >= d.x[0] && w.x <= d.x[1] && w.y >= d.y[0] && w.y <= d.y[1]) bits.push(NF.t('ui.stage.in_domain'));
      const L = this.layerAt(w);
      if (L) bits.push(NF.t('ui.stage.layer', { layer: L.layer + '/' + L.datatype }));
      st.innerHTML = bits.map(esc).join(' · ');
    }

    _baseStatus() {
      const s = this.scene;
      if (!s) return NF.t('ui.stage.no_layout');
      const lay = s.layout || {};
      if (lay.decimated) return NF.t('ui.stage.decimated', { shown: lay.shown_polys || lay.shown || '?', total: lay.total_polys || lay.count || '?' });
      if (this.mode === '2d') return NF.t('ui.stage.hint2d');
      if (this.mode === '3d') return NF.t('ui.stage.hint3d');
      return NF.t('ui.stage.hintsec');
    }

    layerAt(w) {
      const s = this.scene;
      if (!s || !s.layout) return null;
      const o = s.origin || [0, 0];
      for (const g of s.layout.groups || []) {
        const stack = (s.stack || []).find(L => L.layer === g.layer && (L.datatype | 0) === (g.datatype | 0));
        if (!stack) continue;
        for (const poly of g.polygons || []) {
          if (inPoly(w.x - o[0], w.y - o[1], poly)) return g;
        }
      }
      return null;
    }

    renderTools() {
      const t = this.opt.tools;
      if (!t) return;
      let html = '';
      if (this.mode === '2d') {
        html = `<div class="seg"><button data-act="fit">${esc(NF.t('ui.stage.fit'))}</button>
          <button data-act="measure" class="${this.v2 && this.v2.tool === 'measure' ? 'on' : ''}">${esc(NF.t('ui.stage.measure'))}</button></div>`;
      } else if (this.mode === '3d') {
        const ez = this.v3 ? this.v3.v.ez : 4;
        const vp = this.v3 ? this.v3.activePreset : 'iso';
        html = `<div class="seg">${[1, 4, 10].map(z => `<button data-ez="${z}" class="${Math.abs(ez - z) < 1e-6 ? 'on' : ''}">z ×${z}</button>`).join('')}</div>
          <div class="seg"><button data-view="iso" class="${vp === 'iso' ? 'on' : ''}">${esc(NF.t('ui.stage.iso'))}</button><button data-view="top" class="${vp === 'top' ? 'on' : ''}">${esc(NF.t('ui.stage.top'))}</button><button data-view="end" class="${vp === 'end' ? 'on' : ''}">${esc(NF.t('ui.stage.end'))}</button></div>`;
      } else {
        const x = this.sec ? this.sec.x : 0, y = this.sec ? this.sec.y : 0;
        const cp = this.sec ? this.sec.activePreset : 'center';
        html = `<div class="seg"><button data-cut="center" class="${cp === 'center' ? 'on' : ''}">${esc(NF.t('ui.stage.center'))}</button><button data-cut="first" class="${cp === 'first' ? 'on' : ''}">${esc(NF.t('ui.stage.first_port'))}</button><button data-cut="last" class="${cp === 'last' ? 'on' : ''}">${esc(NF.t('ui.stage.last_port'))}</button></div>
          <span class="tag">x ${x.toFixed(2)} · y ${y.toFixed(2)}</span>`;
      }
      t.innerHTML = html;
      t.querySelectorAll('[data-act]').forEach(b => b.onclick = () => {
        if (b.dataset.act === 'fit' && this.v2) { this.v2.fit(); this.v2.draw(); }
        if (b.dataset.act === 'measure' && this.v2) {
          this.v2.tool = this.v2.tool === 'measure' ? 'pan' : 'measure';
          this.v2.measure = null; this.v2.snap = null;
          this.renderTools(); this.v2.draw();
        }
      });
      t.querySelectorAll('[data-ez]').forEach(b => b.onclick = () => { this.v3.setZoom(+b.dataset.ez); this.renderTools(); });
      t.querySelectorAll('[data-view]').forEach(b => b.onclick = () => { this.v3.preset(b.dataset.view); this.renderTools(); });
      t.querySelectorAll('[data-cut]').forEach(b => b.onclick = () => {
        this.sec.preset(b.dataset.cut);
        if (this.sec) this.v2 && this.v2.setCuts(this.sec.x, this.sec.y);
        this.renderTools(); this.draw();
      });
    }

    renderLegend() {
      const l = this.opt.legend;
      if (!l) return;
      const s = this.scene;
      if (!s) { l.innerHTML = ''; return; }
      const stack = (s.stack || []).map((L, i) => `<span class="legend-i"><span class="sw" style="border-color:${cssv(i === 1 ? '--wg2' : i > 1 ? '--s' + ((i % 4) + 1) : '--wg')}"></span>${esc(L.layer)}/${esc(L.datatype)} · z ${(+L.z[0]).toFixed(2)}…${(+L.z[1]).toFixed(2)}</span>`).join('');
      const other = ((s.layout && s.layout.groups) || []).some(g => !(s.stack || []).some(L => L.layer === g.layer && (L.datatype | 0) === (g.datatype | 0)));
      l.innerHTML = stack + (other ? `<span class="legend-i" style="color:var(--dim)">${esc(NF.t('ui.stage.legend_other'))}</span>` : '');
    }

    _bind() {
      const c = this.canvas;
      if (!c || !c.addEventListener || !global.addEventListener) return;
      global.addEventListener('keydown', e => {
        const tag = e.target && e.target.tagName;
        if (tag && /input|select|textarea/i.test(tag)) return;
        if (!this.canvas.offsetParent) return;          // ignore keys while the page is hidden
        if (e.key === '1') this.setMode('2d');
        if (e.key === '2') this.setMode('3d');
        if (e.key === '3') this.setMode('sec');
        if (e.key === 'm' || e.key === 'M') {
          if (this.v2) { this.v2.tool = this.v2.tool === 'measure' ? 'pan' : 'measure'; this.v2.measure = null; this.renderTools(); this.v2.draw(); }
        }
        if (e.key === 'Escape' && this.v2) { this.v2.measure = null; this.v2.tool = 'pan'; this.renderTools(); this.v2.draw(); }
      });
    }
  }

  function inPoly(x, y, poly) {
    let inside = false;
    const n = poly.length / 2;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const xi = poly[2 * i], yi = poly[2 * i + 1], xj = poly[2 * j], yj = poly[2 * j + 1];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  NF.Stage = Stage;
})(window);
