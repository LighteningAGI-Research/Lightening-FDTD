/* Results page NF.Results: generates all DOM inside #pgResult and fetches /v1/jobs/{id}/result, /fields, /artifacts itself.
 * Contract: /v1/* OpenAPI (bundled data/openapi.json); metrics always come from the backend, the frontend only computes |S|² and unit conversions.
 * Artifact downloads carry the Authorization header (NF.download); the token never goes into the URL.
 * i18n: static skeleton text uses data-i18n; badges render reason_code + params, metrics render label_key/note_key
 * with fallback to the canonical English text, so language switches re-render instantly without refetching.
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};

  const STYLE = [
    '.nf-results{display:flex;flex-direction:column;gap:12px}',
    '.nf-status{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:12px;color:var(--mut,#888)}',
    '.nf-status b{color:var(--txt,#eee)}',
    '.nf-stale{border:1px solid var(--warn,#b8860b);background:var(--warnbg,rgba(184,134,11,.12));border-radius:6px;padding:10px 12px;font-size:12px}',
    '.nf-stale ul{margin:4px 0 8px 18px;padding:0}',
    '.nf-srcwrap{display:flex;gap:8px;align-items:center;margin-bottom:8px;font-size:12px;color:var(--mut,#888)}',
    '.nf-hero{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:8px}',
    '.nf-cell{border:1px solid var(--line,#333);border-radius:6px;background:var(--panel2,#181818);padding:10px 12px;min-width:0}',
    '.nf-cell .k{font-size:11px;color:var(--mut,#888);line-height:1.4}',
    '.nf-cell .v{font-size:19px;font-weight:650;margin-top:4px;font-variant-numeric:tabular-nums;word-break:break-word}',
    '.nf-cell .v small{font-size:11px;font-weight:500;color:var(--mut,#888);margin-left:3px}',
    '.nf-cell .sub{font-size:11px;color:var(--dim,#777);margin-top:4px;line-height:1.45}',
    '.nf-cursor{font-family:var(--mono,monospace);font-size:12px;color:var(--txt,#eee);margin:8px 0 2px}',
    '.nf-diag{margin-top:10px}.nf-diag summary{cursor:pointer;font-size:12px;color:var(--mut,#888)}',
    '.nf-badges{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;margin-top:8px}',
    '.nf-badge{border:1px solid var(--line,#333);border-radius:6px;padding:8px 10px;background:var(--panel2,#181818);font-size:11px}',
    '.nf-badge .bk{color:var(--mut,#888)}.nf-badge .bv{font-size:14px;font-weight:600;margin:3px 0}',
    '.nf-badge .bw{color:var(--dim,#777);line-height:1.5}',
    '.nf-tools{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:0 0 8px}',
    '.nf-seg{display:inline-flex;border:1px solid var(--line,#333);border-radius:5px;overflow:hidden}',
    '.nf-seg button{border:0;background:var(--panel2,#181818);color:var(--mut,#888);font:inherit;font-size:11px;padding:4px 9px;cursor:pointer}',
    '.nf-seg button.on{background:var(--accbg,rgba(59,130,246,.25));color:var(--txt,#eee)}',
    '.nf-chk{font-size:11px;color:var(--mut,#888);display:inline-flex;gap:4px;align-items:center}',
    '.nf-note{font-size:11px;line-height:1.5;color:var(--dim,#777);margin:4px 0 8px}',
    '.nf-fine{font-size:10px;color:var(--dim,#666);margin-left:8px}',
    '.nf-empty{padding:18px;text-align:center;color:var(--dim,#777);font-size:12px;border:1px dashed var(--line,#333);border-radius:6px}',
    '.nf-smat{width:100%;border-collapse:collapse;font-family:var(--mono,monospace);font-size:11px}',
    '.nf-smat th,.nf-smat td{border:1px solid var(--line,#333);padding:5px 7px;text-align:right;white-space:nowrap}',
    '.nf-smat th{color:var(--mut,#888);font-weight:500;background:var(--panel2,#181818)}',
    '.nf-smat .nf-rowh{text-align:left;color:var(--txt,#eee)}',
    '.nf-smat .nf-na{text-align:center;color:var(--dim,#777);background:repeating-linear-gradient(135deg,transparent 0 5px,rgba(128,128,128,.08) 5px 10px)}',
    '.nf-smat .nf-cell{color:#f5f5f5;text-shadow:0 1px 2px rgba(0,0,0,.55)}',
    '.nf-smat .nf-lt{color:#111;text-shadow:none}',
    '.nf-lg{display:inline-flex;align-items:center;gap:4px;margin:0 10px 4px 0;font-size:11px;color:var(--mut,#888)}',
    '#nfResChart{display:block;width:100%;height:300px}',
    '#nfResPortStats{display:block;width:100%;height:190px;margin-top:8px}',
    '.nf-planes{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px}',
    '.nf-plane{border:1px solid var(--line,#333);border-radius:6px;padding:6px;background:var(--panel2,#181818);min-width:0}',
    '.nf-plane-hd{font-size:11px;color:var(--mut,#888);display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:2px 2px 6px}',
    '.nf-plane-hd b{color:var(--txt,#eee)}',
    '.nf-plane canvas{display:block;width:100%;height:220px}',
    '.nf-fread{margin-left:auto;font-family:var(--mono,monospace);color:var(--txt,#eee)}',
    '#nfModeCv{display:block;width:100%;height:240px}',
    '.nf-kv{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:4px 14px;font-size:11px;line-height:1.55}',
    '.nf-kv .k{color:var(--mut,#888)}.nf-kv .v{color:var(--txt,#eee);word-break:break-word}',
    '.nf-hash{font-size:10px;word-break:break-all;color:var(--txt,#eee)}',
    '.nf-err{border:1px solid var(--bad,#c33);background:var(--badbg,rgba(204,51,51,.1));border-radius:6px;padding:10px 12px;font-size:12px;line-height:1.55}',
    '.nf-err pre{max-height:220px;overflow:auto;font-size:10px;line-height:1.45;white-space:pre-wrap;margin:8px 0 0}',
    '.nf-files{display:flex;flex-direction:column;gap:3px;font-size:11px}',
    '.nf-files a{color:var(--acc,#5aa9e6);text-decoration:none}.nf-files a:hover{text-decoration:underline}',
  ].join('\n');

  let styleInjected = false;
  function injectStyle() {
    if (styleInjected) return;
    styleInjected = true;
    const d = global.document;
    if (!d || !d.createElement) return;
    const head = d.head || d.documentElement;
    if (!head || !head.appendChild) return;
    const s = d.createElement('style');
    s.id = 'nf-results-style';
    s.textContent = STYLE;
    head.appendChild(s);
  }

  const SKELETON = [
    '<div class="nf-results" id="nfResWrap">',
    '<div class="nf-status" id="nfResStatus"></div>',
    '<div class="nf-stale" id="nfResStale"></div>',
    '<div id="nfResErr"></div>',
    '<div class="card"><div class="card-hd"><span data-i18n="ui.res.overview">Results overview</span> <span class="nf-fine" id="nfResBasis"></span></div><div class="card-bd">',
    '<div class="nf-srcwrap" id="nfResSrcWrap"></div>',
    '<div class="nf-hero" id="nfResHero"></div>',
    '<div class="nf-cursor" id="nfResCursor"></div>',
    '<details class="card nf-diag" id="nfResDiag"><summary data-i18n="ui.res.diag">Trust diagnostics (expand to see how each item is computed)</summary><div class="nf-badges" id="nfResBadges"></div></details>',
    '</div></div>',
    '<div class="card"><div class="card-hd" data-i18n="ui.res.spectrum">|S|² spectrum</div><div class="card-bd">',
    '<div class="nf-tools"><span class="nf-seg seg" id="nfResXSeg">',
    '<button class="on" data-nf="x" data-v="nm">λ nm</button><button data-nf="x" data-v="thz">THz</button></span>',
    '<span class="nf-seg seg" id="nfResYSeg"><button class="on" data-nf="y" data-v="db">dB</button>',
    '<button data-nf="y" data-v="lin" data-i18n="ui.linear">Linear</button></span></div>',
    '<canvas id="nfResChart"></canvas><div id="nfResLegend"></div>',
    '</div></div>',
    '<div class="card"><div class="card-hd"><span data-i18n="ui.res.matrix">S-matrix</span> <span class="nf-fine" data-i18n="ui.res.matrix.sub">columns = injected ports; at the current cursor frequency</span></div><div class="card-bd" id="nfResMatrix"></div></div>',
    '<div class="card"><div class="card-hd" data-i18n="ui.res.fields">Field plots</div><div class="card-bd" id="nfResField"></div></div>',
    '<div class="card"><div class="card-hd" data-i18n="ui.res.modes">Port modes</div><div class="card-bd"><div id="nfResMode"></div><canvas id="nfResPortStats"></canvas></div></div>',
    '<div class="card"><div class="card-hd" data-i18n="ui.res.readings">All readings &amp; run info</div><div class="card-bd" id="nfResRead"></div></div>',
    '<div class="card"><div class="card-hd" data-i18n="ui.res.export">Export &amp; files</div><div class="card-bd">',
    '<div class="nf-tools"><button class="btn pri" id="nfResExport" data-nf="export" data-i18n="ui.res.export_btn">Export Touchstone / CSV</button><span class="nf-fine" id="nfResExportMsg"></span></div>',
    '<div class="nf-files" id="nfResFiles"></div>',
    '</div></div>',
    '</div>',
  ].join('');

  const COLORS = ['#3b82f6', '#ef4444', '#22c55e', '#f59e0b', '#a855f7', '#06b6d4'];

  // Catalog lookups with graceful fallbacks (NF.t returns the key itself when missing).
  function tOr(key, params, fb) {
    if (!key) return fb == null ? '' : fb;
    const v = NF.t(key, params);
    return v === key ? (fb == null ? '' : fb) : v;
  }
  function stateTxt(st) {
    if (st == null) return '';
    return tOr('ui.state.' + st, null, String(st));
  }
  function badgeName(k) { return tOr('ui.badge.' + k, null, k); }
  function gradeTxt(g) { return tOr('ui.grade.' + String(g).toLowerCase(), null, String(g)); }

  function cssv(name, fb) {
    try { return NF.cssv(name) || fb; } catch (e) { return fb; }
  }
  function arr(x) { return Array.isArray(x) ? x : []; }
  function safe(v) { return v == null ? '' : String(v); }
  function fmtVal(v, unit) {
    if (v == null) return '—';
    if (typeof v !== 'number') v = Number(v);
    if (!isFinite(v)) return '—';
    const a = Math.abs(v);
    let s;
    if (unit === '%') s = a >= 10 ? v.toFixed(1) : v.toFixed(2);
    else if (a >= 1000) s = v.toFixed(0);
    else if (a >= 100) s = v.toFixed(1);
    else if (a >= 10) s = v.toFixed(2);
    else if (a >= 1) s = v.toFixed(3);
    else if (a > 0) s = v.toPrecision(3);
    else s = '0';
    return s;
  }
  function dbStr(p) { return (p == null || !isFinite(p)) ? '—' : NF.db10(p).toFixed(1); }
  function secStr(v) {
    if (v == null || !isFinite(v)) return '—';
    return (Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3)) + ' s';
  }
  function gradeOf(g) { return g === 'FAIL' ? 'bad' : g === 'WARN' ? 'warn' : 'ok'; }

  class Results {
    constructor(root) {
      if (!root) throw new Error('NF.Results requires a root element');
      this.root = root;
      this.ev = NF.emitter();
      this.job = null;
      this.payload = null;
      this.result = null;
      this.metrics = null;
      this.matrix = null;
      this.fields = null;
      this.files = [];
      this.source = null;
      this.idx = 0;
      this.xmode = 'nm';
      this.ymode = 'db';
      this.stale = [];
      this.staleCbs = null;
      this.error = null;
      this._chart = null;
      this._fieldView = null;
      this._modeView = null;
      this._portStats = null;
      this._idxInit = false;
      this._seq = 0;
      this._lastJobId = null;
      injectStyle();
      root.classList.add('nf-results');
      root.innerHTML = SKELETON;
      NF.applyDom(root);
      this._bind();
      this.setStale([]);
      this._renderAll();
    }

    el(id) { return this.root.querySelector('#' + id); }
    on(ev, fn) { return this.ev.on(ev, fn); }
    _emitCursor() {
      const fr = this._freqs();
      const f = fr[this.idx];
      this.ev.emit('cursor', f == null ? null : NF.nmOf(f));
    }

    // ------------------------------------------------------------ interface
    setJob(job) {
      job = job || {};
      const prev = this.job && this.job.id;
      this.job = Object.assign({}, job);
      if (job.id !== prev) {
        this.payload = null; this.result = null; this.metrics = null; this.matrix = null;
        this.fields = null; this.files = []; this.error = null; this.idx = 0;
        this._idxInit = false; this._lastJobId = job.id;
      }
      if (!this.source || (job.id !== prev && job.id != null)) {
        const done = arr(this.job.done_ports), inj = arr(this.job.inject_ids);
        this.source = done[0] || inj[0] || null;
      }
      this._renderStatus();
      this._renderStale();
      this._renderError();
      this._renderSource();
      this._renderHero();
      this._renderCursor();
      if (this.result) this._renderFields();
    }

    async refresh() {
      const job = this.job;
      if (!job || !job.id) { this._renderStatus(); return; }
      const id = job.id;
      const port = this.source || arr(job.done_ports)[0] || arr(job.inject_ids)[0];
      if (!port) { this._renderStatus(); return; }
      this.source = port;
      if (!arr(job.done_ports).length && !this.result && job.state && job.state !== 'done') {
        this.error = null;
        this._renderAll();
        return;
      }
      const seq = ++this._seq;
      try {
        const r = await NF.api(`/v1/jobs/${id}/result`, { query: { port: port } });
        if (seq !== this._seq || !this.job || this.job.id !== id) return;
        this.payload = r || {};
        this.result = this.payload.result || null;
        this.metrics = this.payload.metrics || null;
        this.matrix = this.payload.matrix || null;
        if (arr(this.payload.done_ports).length) this.job.done_ports = arr(this.payload.done_ports);
        this.error = null;
        this._initIdx();
        await this._loadExtras(id, port, seq);
        if (seq !== this._seq) return;
        this._renderAll();
      } catch (e) {
        if (seq !== this._seq || !this.job || this.job.id !== id) return;
        const err = e || new Error(NF.t('ui.res.load_fail'));
        if (!e) err.uiKey = 'ui.res.load_fail';
        this.error = err;
        if (!this.result) { this.metrics = null; this.matrix = null; this.fields = null; }
        this._renderAll();
      }
    }

    async _loadExtras(id, port, seq) {
      const [f, files] = await Promise.all([
        NF.api(`/v1/jobs/${id}/fields`, { query: { port: port } }).catch(() => null),
        NF.api(`/v1/jobs/${id}/artifacts`).catch(() => null),
      ]);
      if (seq !== this._seq) return;
      this.fields = f || { planes: {}, mode: null, t_snap: null };
      this.files = files && Array.isArray(files.files) ? files.files : [];
    }

    setStale(diffs, cbs) {
      this.stale = arr(diffs).filter(Boolean);
      this.staleCbs = cbs || this.staleCbs;
      this._renderStale();
    }

    redraw() {
      this._renderChart();
      this._renderFields();
      this._renderMode();
      this._renderPortStats();
    }

    // Re-render every piece of text in the current language from cached data; no refetch.
    relocalize() {
      NF.applyDom(this.root);
      this._renderAll();
    }

    // ------------------------------------------------------------ data
    _freqs() { return this.result && Array.isArray(this.result.freqs) ? this.result.freqs : []; }
    _lam(i) {
      const fr = this._freqs();
      return fr[i] == null ? null : NF.nmOf(fr[i]);
    }
    _initIdx() {
      const fr = this._freqs();
      if (!fr.length) { this.idx = 0; return; }
      if (!this._idxInit) {
        let best = 0, bd = Infinity;
        for (let i = 0; i < fr.length; i++) {
          const d = Math.abs(NF.nmOf(fr[i]) - 1550);
          if (d < bd) { bd = d; best = i; }
        }
        this.idx = best;
        this._idxInit = true;
      }
      this.idx = NF.clamp(this.idx | 0, 0, fr.length - 1);
    }
    _setIdx(i, fromChart) {
      const fr = this._freqs();
      if (!fr.length) return;
      const n = fr.length;
      const v = NF.clamp((i | 0), 0, n - 1);
      const changed = v !== this.idx;
      this.idx = v;
      if (this._chart && !fromChart) this._chart.setIdx(v);
      this._renderCursor();
      this._renderHero();
      this._renderMatrix();
      this._renderPortStats();
      if (changed) this._emitCursor();
    }
    _doneCount() {
      const done = arr(this.job && this.job.done_ports);
      const total = arr(this.job && this.job.inject_ids).length;
      return { k: done.length, n: total || done.length };
    }

    // ------------------------------------------------------------ rendering
    _renderAll() {
      this._renderStatus();
      this._renderStale();
      this._renderError();
      this._renderSource();
      this._renderHero();
      this._renderCursor();
      this._renderDiagnostics();
      this._renderMatrix();
      this._renderChart();
      this._renderFields();
      this._renderMode();
      this._renderPortStats();
      this._renderReadings();
      this._renderFiles();
    }

    _renderStatus() {
      const el = this.el('nfResStatus');
      if (!el) return;
      if (!this.job || !this.job.id) { el.innerHTML = '<span>' + NF.esc(NF.t('ui.res.nojob')) + '</span>'; return; }
      const st = this.job.state || '—';
      const g = st === 'failed' ? 'bad' : st === 'running' ? 'warn' : 'ok';
      const name = stateTxt(st);
      const { k, n } = this._doneCount();
      const parts = [];
      parts.push(NF.esc(NF.t('ui.res.job_label')) + ' <b>' + NF.esc(this.job.id) + '</b>');
      parts.push('<span class="st ' + g + '">' + NF.esc(name) + '</span>');
      if (n) parts.push(NF.esc(NF.t('ui.res.inject_ports')) + ' ' + NF.esc(arr(this.job.inject_ids).join(' ')));
      if (n) parts.push(NF.esc(NF.t('ui.res.done_count', { k, n })));
      el.innerHTML = parts.join(' · ');
    }

    _renderStale() {
      const el = this.el('nfResStale');
      if (!el) return;
      const has = this.stale.length > 0;
      el.style.display = has ? '' : 'none';
      if (!has) { el.innerHTML = ''; return; }
      const cbs = this.staleCbs || {};
      let h = '<b>' + NF.esc(NF.t('ui.res.stale')) + '</b><ul>' + this.stale.map(d => '<li>' + NF.esc(d) + '</li>').join('') + '</ul>';
      if (typeof cbs.onRestore === 'function') h += '<button class="btn sm" data-nf="stale-restore">' + NF.esc(NF.t('ui.res.restore')) + '</button> ';
      if (typeof cbs.onRerun === 'function') h += '<button class="btn sm pri" data-nf="stale-rerun">' + NF.esc(NF.t('ui.res.rerun')) + '</button>';
      el.innerHTML = h;
    }

    _renderError() {
      const el = this.el('nfResErr');
      if (!el) return;
      const job = this.job || {};
      const blocks = [];
      if (job.state === 'failed' || (job.error && !this.error)) {
        const err = job.error || {};
        const code = typeof err === 'string' ? err : (err.code || err.status || 'failed');
        const msg = typeof err === 'string' ? err : (err.message || err.error || NF.t('ui.res.job_failed'));
        const hint = typeof err === 'object' ? (err.hint || '') : '';
        let h = '<div class="nf-err"><b>' + NF.esc(NF.t('ui.res.job_failed')) + '</b> · ' + NF.esc(NF.t('ui.res.err_code')) + ' <code>' + NF.esc(code) + '</code><br>' + NF.esc(msg);
        if (hint) h += '<br>' + NF.esc(NF.t('ui.res.hint')) + NF.esc(hint);
        const log = Array.isArray(job.log) ? job.log.slice(-40).join('\n') : safe(job.log);
        if (log) h += '<details class="more" open><summary>' + NF.esc(NF.t('ui.res.log_tail')) + '</summary><pre>' + NF.esc(log) + '</pre></details>';
        h += '</div>';
        blocks.push(h);
      }
      if (this.error) {
        const e = this.error;
        let h = '<div class="nf-err"><b>' + NF.esc(NF.t('ui.res.load_fail')) + '</b>';
        if (e.status) h += ' · HTTP ' + NF.esc(e.status);
        if (e.code) h += ' · ' + NF.esc(NF.t('ui.res.err_code')) + ' <code>' + NF.esc(e.code) + '</code>';
        h += '<br>' + NF.esc(e.uiKey ? NF.t(e.uiKey) : (e.message || String(e)));
        if (e.hint) h += '<br>' + NF.esc(NF.t('ui.res.hint')) + NF.esc(e.hint);
        h += '</div>';
        blocks.push(h);
      }
      el.innerHTML = blocks.join('');
    }

    _renderSource() {
      const el = this.el('nfResSrcWrap');
      if (!el) return;
      const inj = arr(this.job && this.job.inject_ids);
      if (!inj.length) { el.innerHTML = ''; return; }
      const done = arr(this.job && this.job.done_ports);
      el.innerHTML = '<label>' + NF.esc(NF.t('ui.res.inject_ports')) + ' <select id="nfResSrc">' + inj.map(p =>
        '<option value="' + NF.esc(p) + '"' + (p === this.source ? ' selected' : '') +
        (done.length && done.indexOf(p) < 0 ? ' disabled' : '') + '>' + NF.esc(p) +
        (done.length && done.indexOf(p) < 0 ? NF.esc(NF.t('ui.res.not_done')) : '') + '</option>').join('') + '</select></label>' +
        '<span class="nf-fine">' + NF.esc(NF.t('ui.res.source_note')) + '</span>';
    }

    _renderHero() {
      const el = this.el('nfResHero');
      if (!el) return;
      const r = this.result;
      const b = r && r.badges;
      const { k, n } = this._doneCount();
      const basis = n ? NF.t('ui.res.basis', { k, n }) : '';
      const basisEl = this.el('nfResBasis');
      if (basisEl) basisEl.textContent = basis;
      const inj = (this.metrics && this.metrics.injected) || (r && r.injected) || arr(this.job && this.job.inject_ids)[0] || '—';

      let worst = 'ok', notes = 0;
      if (b) {
        const keys = Object.keys(b).filter(x => x !== 'overall');
        keys.forEach(x => {
          const g = b[x] && b[x].grade;
          if (g === 'FAIL') worst = 'bad';
          else if (g === 'WARN') { notes++; if (worst !== 'bad') worst = 'warn'; }
        });
      }
      const trustTxt = !b ? NF.t('ui.res.trust.none') : worst === 'bad' ? NF.t('ui.res.trust.bad')
        : worst === 'warn' ? NF.t('ui.res.trust.warn', { n: notes }) : NF.t('ui.res.trust.ok');
      let cells = [];
      cells.push('<div class="nf-cell"><div class="k">' + NF.esc(NF.t('ui.res.trust')) + '</div><div class="v"><span class="st ' + worst + '">' +
        NF.esc(trustTxt) + '</span></div><div class="sub">' + NF.esc(NF.t('ui.res.injected_sub', { id: inj })) +
        (basis ? ' · ' + NF.esc(basis) : '') + '</div></div>');

      if (this.metrics && Array.isArray(this.metrics.scalars)) {
        this.metrics.scalars.forEach(it => {
          if (!it) return;
          const label = NF.esc(tOr(it.label_key, it.label_params, it.label || it.key || ''));
          const note = tOr(it.note_key, it.label_params, it.note || '');
          if (it.kind === 'gap') {
            // A capability gap never shows a number, even if the backend mistakenly sends a value.
            cells.push('<div class="nf-cell"><div class="k">' + label +
              '</div><div class="v"><span class="st bad src gap">' + NF.esc(NF.t('ui.src.gap')) + '</span></div><div class="sub">' +
              NF.esc(note) + '</div></div>');
            return;
          }
          const v = it.value == null ? '—' : fmtVal(it.value, it.unit);
          const src = NF.srcHtml('der');
          cells.push('<div class="nf-cell"><div class="k">' + label + '</div><div class="v">' + NF.esc(v) +
            (it.unit && v !== '—' ? '<small>' + NF.esc(it.unit) + '</small>' : '') +
            '</div><div class="sub">' + src + (note ? ' · ' + NF.esc(note) : '') + '</div></div>');
        });
      } else {
        const g = this._genericReadings();
        cells.push('<div class="nf-cell"><div class="k">' + NF.esc(NF.t('ui.res.inject_port')) + '</div><div class="v">' + NF.esc(inj) +
          '</div><div class="sub">' + NF.esc(basis) + '</div></div>');
        cells.push('<div class="nf-cell"><div class="k">' + NF.esc(NF.t('ui.res.max_out')) + '</div><div class="v">' + NF.esc(g.max) +
          '<small>dB</small></div><div class="sub">' + NF.esc(NF.t('ui.res.max_out_sub')) + '</div></div>');
        cells.push('<div class="nf-cell"><div class="k">' + NF.esc(NF.t('ui.res.reflection')) + '</div><div class="v">' + NF.esc(g.refl) +
          '<small>dB</small></div><div class="sub">S(' + NF.esc(inj) + ',' + NF.esc(inj) + ')</div></div>');
      }

      if (this.metrics && this.metrics.per_freq) {
        const pf = this.metrics.per_freq;
        Object.keys(pf).forEach(k2 => {
          const it = pf[k2];
          if (!it) return;
          const vals = arr(it.values);
          const v = vals[this.idx];
          cells.push('<div class="nf-cell"><div class="k">' + NF.esc(tOr(it.label_key, it.label_params, it.label || k2)) +
            '</div><div class="v">' + NF.esc(v == null ? '—' : fmtVal(v, it.unit)) +
            (it.unit && v != null ? '<small>' + NF.esc(it.unit) + '</small>' : '') +
            '</div><div class="sub">' + NF.srcHtml('der') + ' · ' + NF.esc(NF.t('ui.res.at_cursor')) + '</div></div>');
        });
      }

      if (!r) {
        cells.push('<div class="nf-cell"><div class="k">' + NF.esc(NF.t('ui.res.result')) + '</div><div class="v">' + NF.esc(NF.t('ui.res.waiting')) + '</div><div class="sub">' +
          NF.esc(this.job && this.job.state === 'failed' ? NF.t('ui.res.wait_failed') : NF.t('ui.res.wait_ports')) + '</div></div>');
      }
      el.innerHTML = cells.join('');
    }

    _genericReadings() {
      const r = this.result;
      if (!r || !r.S) return { max: '—', refl: '—' };
      const S = r.S, ids = r.S_ids || {};
      const inj = this.metrics && this.metrics.injected || r.injected;
      const i = this.idx;
      let max = -Infinity, refl = null;
      Object.keys(S).forEach(key => {
        const pair = ids[key] || [];
        const out = pair[0] || key, inp = pair[1] || inj;
        const re = S[key][0] && S[key][0][i], im = S[key][1] && S[key][1][i];
        if (re == null || im == null) return;
        const p = NF.abs2(re, im);
        if (out === inp) { if (out === inj) refl = p; return; }
        if (out === inj) return;
        if (p > max) max = p;
      });
      return { max: max === -Infinity ? '—' : dbStr(max), refl: dbStr(refl) };
    }

    _renderCursor() {
      const el = this.el('nfResCursor');
      if (!el) return;
      const fr = this._freqs();
      const f = fr[this.idx];
      if (f == null) { el.innerHTML = NF.esc(NF.t('ui.res.no_data')); return; }
      el.innerHTML = 'λ ' + NF.nmOf(f).toFixed(1) + ' nm · ' + NF.thzOf(f).toFixed(2) + ' THz' +
        NF.esc(NF.t('ui.res.freq_idx', { i: this.idx + 1, n: fr.length })) +
        NF.esc(NF.t('ui.res.injected', { id: this.source || (this.result && this.result.injected) || '—' }));
    }

    _renderDiagnostics() {
      const el = this.el('nfResBadges');
      if (!el) return;
      const b = this.result && this.result.badges;
      if (!b) { el.innerHTML = '<div class="nf-empty">' + NF.esc(NF.t('ui.res.diag_empty')) + '</div>'; return; }
      const keys = Object.keys(b).filter(x => x !== 'overall');
      el.innerHTML = keys.map(k => {
        const it = b[k] || {};
        const g = it.grade || 'PASS';
        let v = '';
        if (k === 'phase' && it.value && typeof it.value === 'object') {
          v = (it.value.rad_per_lam == null ? '—' : Number(it.value.rad_per_lam).toPrecision(3)) + ' rad/λ';
        } else if (typeof it.value === 'number') {
          v = Number(it.value).toPrecision(3);
        } else {
          v = it.value == null ? '—' : String(it.value);
        }
        const why = tOr(it.reason_code, it.params, it.why || '');
        return '<div class="nf-badge"><div class="bk">' + NF.esc(badgeName(k)) + '</div>' +
          '<div class="bv"><span class="st ' + gradeOf(g) + '">' + NF.esc(gradeTxt(g)) + '</span> ' + NF.esc(v) + '</div>' +
          '<div class="bw">' + NF.esc(why) + '</div></div>';
      }).join('');
    }

    _matrixOf() {
      if (this.matrix) return this.matrix;
      const r = this.result;
      if (!r || !r.S) return null;
      const ids = r.S_ids || {};
      const S = {};
      Object.keys(r.S).forEach(key => {
        const pair = ids[key] || [key, r.injected];
        const out = pair[0], inp = pair[1];
        (S[out] = S[out] || {})[inp] = r.S[key];
      });
      return {
        freqs: r.freqs, injected: [r.injected], rows: Object.keys(S).sort(), S: S,
      };
    }

    _renderMatrix() {
      const el = this.el('nfResMatrix');
      if (!el) return;
      if (!this.result && !this.matrix) { el.innerHTML = '<div class="nf-empty">' + NF.esc(NF.t('ui.res.matrix_empty')) + '</div>'; return; }
      if (!NF.matrixHtml) { el.innerHTML = '<div class="nf-empty">' + NF.esc(NF.t('ui.res.chart_missing')) + '</div>'; return; }
      const m = this._matrixOf();
      const ports = arr(this.job && this.job.port_ids);
      el.innerHTML = NF.matrixHtml(m, this.idx, ports.length ? ports : null);
    }

    _renderChart() {
      const cv = this.el('nfResChart');
      if (!cv) return;
      const r = this.result;
      let series = [], freqs = [];
      if (r) {
        freqs = arr(r.freqs);
        const S = r.S || {}, ids = r.S_ids || {}, P = r.P || {};
        const keys = Object.keys(S);
        keys.forEach((key, i) => {
          const pair = ids[key] || [key, r.injected || ''];
          let vals = P[key];
          if (!Array.isArray(vals)) {
            const re = (S[key] && S[key][0]) || [], im = (S[key] && S[key][1]) || [];
            vals = re.map((x, j) => NF.abs2(x, im[j]));
          }
          series.push({
            key: key, name: 'S(' + pair[0] + ',' + pair[1] + ')', values: vals,
            color: cssv('--s' + (i % 4 + 1), COLORS[i % COLORS.length]),
            dash: [], visible: true,
          });
        });
        let sum = r.sumP_modes;
        if (!Array.isArray(sum)) {
          sum = freqs.map((_, j) => keys.reduce((a, key) => {
            const vals = (series.find(s => s.key === key) || {}).values || [];
            const v = vals[j];
            return a + (v == null || !isFinite(v) ? 0 : v);
          }, 0));
        }
        // Show Σ|S|² honestly; do not clamp to 1 even in linear mode.
        series.push({ key: 'sum', name: 'Σ|S|²', values: sum, color: cssv('--sum', '#e2e8f0'), dash: [10, 4], visible: true });
      }
      if (!this._chart && NF.SChart) {
        this._chart = new NF.SChart(cv, {
          legend: this.el('nfResLegend'),
          onCursor: i => this._setIdx(i, true),
        });
      }
      if (this._chart) {
        this._chart.setData({ freqs: freqs, series: series, idx: this.idx, xmode: this.xmode, ymode: this.ymode });
      }
    }

    _renderFields() {
      const el = this.el('nfResField');
      if (!el) return;
      if (!this._fieldView && NF.FieldView) this._fieldView = new NF.FieldView(el);
      if (this._fieldView) {
        this._fieldView.set(this.fields || { planes: {}, mode: null, t_snap: null }, {
          source: this.source, outline: this.job && this.job.outline,
        });
      }
    }

    _renderMode() {
      const el = this.el('nfResMode');
      if (!el) return;
      if (!this._modeView && NF.ModeView) this._modeView = new NF.ModeView(el);
      if (this._modeView) {
        this._modeView.set(this.fields && this.fields.mode, { source: this.source });
      }
    }

    _renderPortStats() {
      const cv = this.el('nfResPortStats');
      if (!cv) return;
      if (!this._portStats && NF.PortStats) this._portStats = new NF.PortStats(cv);
      if (this._portStats) {
        this._portStats.set(this.result && this.result.ports, this._freqs(), this.idx);
      }
    }

    _renderReadings() {
      const el = this.el('nfResRead');
      if (!el) return;
      const r = this.result;
      if (!r) { el.innerHTML = '<div class="nf-empty">' + NF.esc(NF.t('ui.res.read_empty')) + '</div>'; return; }
      const rows = [];
      const add = (k, v, mono) => { if (v != null && v !== '') rows.push([k, v, !!mono]); };
      add(NF.t('ui.res.k.job'), this.job && this.job.id);
      add(NF.t('ui.res.k.state'), stateTxt(this.job && this.job.state));
      add(NF.t('ui.res.inject_ports'), r.injected);
      add(NF.t('ui.res.k.freq_unit'), NF.t('ui.res.freq_unit'));
      add(NF.t('ui.res.k.freqs'), this._freqs().length);
      if (this._freqs().length) {
        add(NF.t('ui.res.k.band'), NF.nmOf(this._freqs()[0]).toFixed(1) + ' – ' +
          NF.nmOf(this._freqs()[this._freqs().length - 1]).toFixed(1) + ' nm');
      }
      add(NF.t('ui.res.k.n'), Array.isArray(r.N) ? r.N.join(' × ') : r.N);
      add(NF.t('ui.res.k.cells'), r.cells);
      add(NF.t('ui.res.k.steps'), r.steps);
      add('dt', r.dt == null ? null : Number(r.dt).toPrecision(6) + ' s');
      add(NF.t('ui.res.k.res'), r.res);
      const run = r.run || {};
      add(NF.t('ui.res.k.backend'), run.backend);
      add('nproc / threads', [run.nproc, run.threads].filter(x => x != null).join(' / '));
      add('t_end', run.t_end);
      add('t_after', run.t_after);
      add(NF.t('ui.res.k.source_nodes'), run.source_nodes);
      add(NF.t('ui.res.k.gpu_dtype'), run.gpu_dtype);
      const wall = r.wall || {};
      add(NF.t('ui.res.k.wall'),
        [wall.setup, wall.run, wall.modes, wall.total].map(secStr).join(' / ') +
        (wall.total != null ? NF.t('ui.res.wall_dur', { dur: NF.fmtDur(wall.total) }) : ''));
      const st = r.stability || {};
      add(NF.t('ui.res.k.decay'), [st.final_absE, st.peak_absE].map(v => v == null ? '—' : Number(v).toPrecision(3)).join(' / '));
      add(NF.t('ui.res.k.decay_ratio'), st.decay_ratio == null ? null : Number(st.decay_ratio).toPrecision(3));
      if (r.box_net_rel != null) {
        const vals = arr(r.box_net_rel).map(v => Math.abs(v));
        add(NF.t('ui.res.k.box'), vals.length ? Math.max.apply(null, vals).toExponential(2) : null);
      }
      if (r.sumP_modes != null) {
        const vals = arr(r.sumP_modes);
        if (vals.length) add(NF.t('ui.res.k.sum_range'), Number(Math.min.apply(null, vals)).toFixed(4) + ' – ' + Number(Math.max.apply(null, vals)).toFixed(4));
      }
      const model = r.model || {};
      if (model.band) add(NF.t('ui.res.k.model_band'), arr(model.band).map(v => Number(v).toPrecision(6)).join(' – '));
      add('n_max', model.n_max);
      const prov = r.provenance || {};
      add('provenance', prov.when ? (NF.t('ui.res.prov_when', { when: prov.when }) + (prov.res != null ? ' · res ' + prov.res : '')) : null);
      add('project SHA-256', prov.project_sha256, true);
      add('GDS SHA-256', prov.gds_sha256, true);
      add(NF.t('ui.res.k.fit_sha'), prov.fit_sha256, true);
      add('numpy', prov.numpy);
      if (prov.kernels != null) {
        if (typeof prov.kernels === 'string') add(NF.t('ui.res.k.kernels'), prov.kernels, true);
        else if (typeof prov.kernels === 'object') {
          Object.keys(prov.kernels).forEach(k => {
            const v = prov.kernels[k];
            add(NF.t('ui.res.k.kernel', { k }), typeof v === 'object' && v ? (v.sha256 || v.hash || JSON.stringify(v)) : v, true);
          });
        }
      }
      el.innerHTML = '<div class="nf-kv">' + rows.map(([k, v, mono]) => {
        return '<span class="k">' + NF.esc(k) + '</span><span class="v">' +
          (mono ? '<code class="nf-hash">' : '') + NF.esc(v) + (mono ? '</code>' : '') + '</span>';
      }).join('') + '</div>' +
        (arr(this.payload && this.payload.show).length
          ? '<details class="more"><summary>' + NF.esc(NF.t('ui.res.show_summary')) + '</summary><pre>' +
            NF.esc(arr(this.payload.show).join('\n')) + '</pre></details>'
          : '');
    }

    _artifactUrl(rel) {
      const id = this.job && this.job.id || '';
      return `/v1/jobs/${id}/artifacts/${rel}`;
    }

    _renderFiles() {
      const el = this.el('nfResFiles');
      if (!el) return;
      let h = '';
      const ex = this._exportInfo;
      if (ex && ex.touchstone) h += '<div>' + NF.esc(NF.t('ui.res.exported')) + '<a href="#" data-rel="' + NF.esc(ex.touchstone) + '">' +
        NF.esc(ex.touchstone) + '</a> · <a href="#" data-rel="' + NF.esc(ex.csv) + '">' + NF.esc(ex.csv) + '</a>' +
        NF.esc(NF.t('ui.res.export_ports', { n: ex.n })) + '</div>';
      if (!this.files.length) {
        h += '<div class="nf-empty">' + NF.esc(NF.t('ui.res.files_empty')) + '</div>';
      } else {
        h += this.files.map(f => '<a href="#" data-rel="' + NF.esc(f.rel) + '">' + NF.esc(f.rel) +
          '</a> <span class="nf-fine">' + NF.esc(fmtSize(f.size)) + '</span>').join('');
      }
      el.innerHTML = h;
      // Downloads carry the Authorization header (NF.download); the token stays out of the URL.
      el.querySelectorAll('a[data-rel]').forEach(a => {
        a.onclick = e => {
          e.preventDefault();
          const rel = a.getAttribute('data-rel');
          const name = rel.split('/').pop();
          NF.download(this._artifactUrl(rel), name).catch(err => {
            const msg = this.el('nfResExportMsg');
            if (msg) msg.textContent = NF.t('ui.res.download_fail', { detail: err.message || err });
          });
        };
      });
    }

    async _export() {
      const btn = this.el('nfResExport');
      const msg = this.el('nfResExportMsg');
      if (!this.job || !this.job.id) return;
      if (btn) btn.disabled = true;
      if (msg) msg.textContent = NF.t('ui.res.exporting');
      try {
        // The server already produced Touchstone/CSV artifacts when the job finished; refresh the list and identify them.
        const f = await NF.api(`/v1/jobs/${this.job.id}/artifacts`).catch(() => null);
        if (f && Array.isArray(f.files)) this.files = f.files;
        const ts = this.files.find(x => /\.s\d+p$/.test(x.rel));
        const csv = this.files.find(x => /S_parameters\.csv$/.test(x.rel));
        if (ts && csv) {
          this._exportInfo = { touchstone: ts.rel, csv: csv.rel, n: (ts.rel.match(/\.s(\d+)p$/) || [])[1] || '' };
          if (msg) msg.textContent = NF.t('ui.res.exported_ok', { n: this._exportInfo.n });
        } else if (msg) {
          msg.textContent = NF.t('ui.res.export_none');
        }
        this._renderFiles();
      } catch (e) {
        if (msg) msg.textContent = NF.t('ui.res.export_fail', { detail: e.message || e });
      } finally {
        if (btn) btn.disabled = false;
      }
    }

    _bind() {
      const root = this.root;
      if (root.addEventListener) {
        root.addEventListener('click', e => {
          const t = e.target;
          const b = t && t.closest ? t.closest('[data-nf]') : null;
          if (!b) return;
          const act = b.getAttribute('data-nf');
          if (act === 'x') {
            this.xmode = b.getAttribute('data-v') || 'nm';
            this._seg('nfResXSeg', this.xmode);
            this._renderChart();
          } else if (act === 'y') {
            this.ymode = b.getAttribute('data-v') || 'db';
            this._seg('nfResYSeg', this.ymode);
            if (this._chart) this._chart.setModes(null, this.ymode);
          } else if (act === 'export') {
            this._export();
          } else if (act === 'stale-restore') {
            const cb = this.staleCbs && this.staleCbs.onRestore;
            if (typeof cb === 'function') cb();
          } else if (act === 'stale-rerun') {
            const cb = this.staleCbs && this.staleCbs.onRerun;
            if (typeof cb === 'function') cb();
          }
        });
        root.addEventListener('change', e => {
          const t = e.target;
          if (!t) return;
          if (t.id === 'nfResSrc') {
            this.source = t.value;
            this._idxInit = false;
            this.refresh();
          }
        });
      }
      if (global.document && global.document.addEventListener) {
        global.document.addEventListener('keydown', e => {
          if (!this.job || !this._freqs().length) return;
          if (e.key !== '[' && e.key !== ']') return;
          const ae = global.document.activeElement;
          const tag = ae && ae.tagName ? String(ae.tagName).toLowerCase() : '';
          if (tag === 'input' || tag === 'select' || tag === 'textarea' || (ae && ae.isContentEditable)) return;
          if (this.root.classList && this.root.classList.contains('hide')) return;
          this._setIdx(this.idx + (e.key === ']' ? 1 : -1), false);
          if (e.preventDefault) e.preventDefault();
        });
      }
    }

    _seg(id, v) {
      const el = this.el(id);
      if (!el || !el.querySelectorAll) return;
      const btns = el.querySelectorAll('button');
      for (let i = 0; i < btns.length; i++) {
        const b = btns[i];
        const on = b.getAttribute('data-v') === v;
        if (b.classList) b.classList.toggle('on', on);
      }
    }
  }

  function fmtSize(n) {
    if (n == null || !isFinite(n)) return '';
    if (n >= 1048576) return (n / 1048576).toFixed(1) + ' MB';
    if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
    return n + ' B';
  }

  NF.Results = Results;
})(window);
