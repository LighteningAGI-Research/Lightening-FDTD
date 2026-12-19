/* Page shell: routing, home page, model-page rail, run status.
 * The viewport belongs to NF.Stage (stage.js), the results page to NF.Results (results.js); this file draws nothing.
 * All modeling data comes from POST /v1/scaffold; capabilities/materials/engines from GET /v1/capabilities.
 * Auth: token lives in sessionStorage; every /v1/* request carries Authorization: Bearer (never in the URL).
 * i18n: NF.init() loads the locale pack before the first render; "lfdtd:langchange" re-renders dynamic text.
 */
(function () {
  'use strict';

  const NF = window.NF || {};
  const $ = NF.$ || (id => document.getElementById(id));
  const esc = NF.esc || (s => String(s == null ? '' : s));
  const api = NF.api, post = NF.post;
  const fmtDur = NF.fmtDur || (s => s + ' s');

  const LAST = 'lfdtd.lastJob', THEME = 'lfdtd.theme', ENG = 'lfdtd.engine';
  // State/side labels resolve through the catalog; machine enums stay invariant.
  const stateTxt = st => {
    if (st == null) return '';
    const k = 'ui.state.' + st, v = NF.t(k);
    return v === k ? '' : v;
  };
  const sideTxt = s => { const k = 'ui.side.' + s, v = NF.t(k); return v === k ? s : v; };
  const CORE_Z = [-0.11, 0.11], SLAB_Z = [-0.12, -0.02];
  // Server state → page wording (done/cancelled keep the legacy render branches)
  const uiState = st => st === 'succeeded' ? 'done' : st === 'canceled' ? 'cancelled' : st;

  const S = {
    asset: null, job: null, name: '', cell: '', layers: [], layout: null,
    sel: { layer: 1, datatype: 0 },
    roles: {},
    stack: [], bg: '', band: [1.5, 1.6],
    nf: null, tAfter: null, tMax: null,
    modes: {}, gauss: null,
    adv: { pml: 1, clear: 1, clear_z: 0.9, margin: 1.5 },
    enabled: {}, inject: null,
    design: null, res: null, resAuto: true, cand: null,
    engines: [], engine: localStorage.getItem(ENG) || 'local-cpu', precision: '', precUser: false,
    threads: null, parallel: 1,
    materials: [], defaultMaterial: '', defaultBackground: '',
    plots: ['s_parameters', 'fields', 'port_mode'],
    page: 'home', status: null, timer: null, running: false,
    frozen: null, stage: null, results: null, resultReady: false,
    caps: null, sseCtrl: null,
  };

  let designTimer = null, designSeq = 0, pollTimer = null;
  let topStateRaw = '';

  // ---------------------------------------------------------------- basics
  function toast(msg, ok) {
    const t = $('toast');
    t.textContent = msg;
    t.className = 'toast on' + (ok ? ' ok' : '');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { t.className = 'toast'; }, ok ? 2400 : 7000);
  }

  function setState(st) {
    S.status = S.status || {};
    topStateRaw = st;
    const el = $('topState');
    const u = uiState(st);
    const g = u === 'done' ? 'ok' : u === 'failed' || u === 'cancelled' || u === 'partial_failed' ? 'bad'
      : u === 'running' || u === 'queued' || u === 'canceling' ? 'warn' : '';
    el.className = 'st' + (g ? ' ' + g : '');
    el.textContent = stateTxt(st) || stateTxt(u) || st || '';
    $('tabDot').classList.toggle('hide', !S.resultReady);
  }

  function cap(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

  function route(page) {
    S.page = page;
    ['home', 'model', 'result'].forEach(p => $('pg' + cap(p)).classList.toggle('hide', p !== page));
    $('tabs').querySelectorAll('.tab').forEach(b => b.classList.toggle('on', b.dataset.page === page));
    const qs = new URLSearchParams(location.search);
    if (S.job) qs.set('job', S.job); else qs.delete('job');
    qs.set('page', page);
    history.replaceState(null, '', '?' + qs.toString());
    if (page === 'model') { ensureStage(); refreshStage(); }
    if (page === 'result') showResults();
  }

  // ---------------------------------------------------------------- token gate
  function showTokenGate(msg) {
    $('tokenGate').classList.remove('hide');
    const e = $('tokenErr');
    e.classList.toggle('hide', !msg);
    e.textContent = msg || '';
    $('tokenInput').focus();
  }
  function hideTokenGate() { $('tokenGate').classList.add('hide'); }
  function bindTokenGate() {
    const submit = () => {
      const t = $('tokenInput').value.trim();
      if (!t) { showTokenGate(NF.t('ui.token.required')); return; }
      NF.setToken(t);
      hideTokenGate();
      boot(true);
    };
    $('tokenSave').onclick = submit;
    $('tokenInput').onkeydown = e => { if (e.key === 'Enter') submit(); };
    $('tokenBtn').onclick = () => { $('tokenInput').value = NF.getToken(); showTokenGate(); };
  }

  // ---------------------------------------------------------------- language selector
  function populateLangSelect() {
    const sel = $('langSelect');
    if (!sel) return;
    sel.innerHTML = NF.locales.map(l => `<option value="${esc(l.code)}">${esc(l.label)}</option>`).join('');
    sel.value = NF.lang;
    sel.onchange = () => NF.setLang(sel.value);
  }

  // ---------------------------------------------------------------- capabilities / materials / engines
  async function loadCapabilities() {
    try {
      const c = await api('/v1/capabilities');
      S.caps = c;
      NF.setLocales(c.locales);
      populateLangSelect();
      S.materials = c.materials || [];
      S.defaultMaterial = c.default_material || (S.materials[0] || '');
      S.defaultBackground = c.default_background || S.defaultMaterial;
      if (!S.bg) S.bg = S.defaultBackground;
      // Store translation keys, not rendered strings: display names must follow
      // the language selector at draw time (lfdtd:langchange), not freeze at load.
      S.engines = (c.backends || []).map(b => ({
        id: b.id, nameKey: b.id === 'local-cpu' ? 'ui.engine.cpu' : 'ui.engine.gpu',
        where: 'local', backend: b.id === 'local-gpu' ? 'gpu' : 'cpu',
        available: b.available, why: b.why, precision: b.precision || ['float64'],
        threads: !!b.threads, parallel: !!b.parallel,
        cores: b.cores, max_threads: b.max_threads, mem_gb: b.mem_gb,
        disabled: !b.available,
      }));
      if (!S.engines.some(e => e.id === S.engine && !e.disabled)) {
        const ok = S.engines.find(e => !e.disabled);
        S.engine = ok ? ok.id : 'local-cpu';
      }
      renderStack(); renderEngines();
    } catch (e) {
      if (e.tokenExpired) { showTokenGate(NF.t('ui.token.expired_restart')); return; }
      toast(NF.t('ui.toast.caps', { detail: e.message }));
    }
  }

  // ---------------------------------------------------------------- loading
  async function upload(file) {
    if (!file) return;
    if (!/\.gds$/i.test(file.name)) { toast(NF.t('ui.toast.gds_only')); return; }
    try {
      const j = await NF.upload('/v1/assets', file, file.name);
      await adoptAsset(j);
      route('model');
      toast(NF.t('ui.toast.loaded', { n: (j.inspect && j.inspect.layers || []).length }), true);
    } catch (e) {
      if (e.tokenExpired) { showTokenGate(NF.t('ui.token.expired')); return; }
      toast(NF.t('ui.toast.load_fail', { detail: e.message }));
    }
  }

  async function adoptAsset(j) {
    clearTimeout(S.timer); clearTimeout(pollTimer);
    if (S.sseCtrl) { S.sseCtrl.abort(); S.sseCtrl = null; }
    S.asset = j.asset_id; S.job = null; S.name = j.name || 'device.gds';
    S.cell = (j.inspect && j.inspect.cell) || '';
    S.layers = ((j.inspect && j.inspect.layers) || []).map(L => Object.assign({}, L));
    S.layout = null; S.design = null; S.status = null; S.resultReady = false;
    S.res = null; S.resAuto = true; S.cand = null; S.frozen = null;
    S.enabled = {}; S.inject = null; S.nf = null; S.tAfter = null; S.tMax = null;
    S.modes = {}; S.gauss = null;

    S.stack = [];
    const first = S.layers.slice().sort((a, b) => b.polygons - a.polygons)[0];
    S.sel = first ? { layer: first.layer, datatype: first.datatype } : { layer: 1, datatype: 0 };
    if (first) S.stack = [{ id: 'core', layer: first.layer, datatype: first.datatype, z: CORE_Z.slice(), material: S.defaultMaterial }];
    S.roles = rolesFromStack();
    if (S.stack.length) {
      const top = S.stack.slice().sort((a, b) => b.z[1] - a.z[1])[0];
      S.sel = { layer: top.layer, datatype: top.datatype | 0 };
    }
    $('fileName').textContent = S.name;
    $('fileMeta').textContent = S.cell ? ' · ' + S.cell : '';
    setState('queued');
    syncInputs(); renderLayers(); renderStack(); renderDev();
    try { await loadLayout(); } catch (e) { toast(NF.t('ui.toast.layout_fail', { detail: e.message })); }
    requestDesign(0);
  }

  async function openJob(id) {
    try {
      const st = await api(`/v1/jobs/${id}`);
      S.job = id;
      localStorage.setItem(LAST, id);
      S.resultReady = st.result_ready || st.state === 'succeeded';
      S.status = st;
      if (S.resultReady) { setState(st.state); await refreshStatus(); route('result'); }
      else if (st.state === 'running' || st.state === 'queued' || st.state === 'canceling') {
        setState(st.state); renderProgress(st); route('model'); poll();
      } else { setState(st.state); route('result'); }
      toast(NF.t('ui.toast.reopened'), true);
    } catch (e) {
      if (e.tokenExpired) { showTokenGate(NF.t('ui.token.expired')); return; }
      localStorage.removeItem(LAST);
      toast(NF.t('ui.toast.job_gone', { detail: e.message }));
    }
  }

  async function loadLayout() {
    if (!S.asset) return;
    S.layout = await api(`/v1/assets/${S.asset}/layout`);
    // Merge the layout colors into the layer table
    const colorOf = {};
    for (const g of S.layout.groups || []) colorOf[g.layer + '/' + (g.datatype | 0)] = g.color;
    S.layers.forEach(L => { L.color = colorOf[L.layer + '/' + (L.datatype | 0)] || L.color; });
    refreshStage();
  }

  // ---------------------------------------------------------------- layers & stack
  const keyOf = (layer, dt) => layer + '/' + (dt | 0);

  function rolesFromStack() {
    const out = {};
    for (const L of S.stack) {
      const k = keyOf(L.layer, L.datatype);
      out[k] = out[k] || ((+L.z[1] >= 0) ? 'core' : 'slab');
    }
    return out;
  }

  function setRole(layer, dt, role) {
    const k = keyOf(layer, dt);
    S.roles[k] = role;
    S.stack = S.stack.filter(L => keyOf(L.layer, L.datatype) !== k);
    if (role === 'core') {
      const hasSlab = S.stack.some(L => +L.z[1] <= 0);
      S.stack.push({ id: 'core', layer, datatype: dt, z: hasSlab ? [-0.02, 0.11] : CORE_Z.slice(),
                     material: S.defaultMaterial });
      S.sel = { layer, datatype: dt };
    } else if (role === 'slab') {
      S.stack.push({ id: 'slab', layer, datatype: dt, z: SLAB_Z.slice(), material: S.defaultMaterial });
      S.stack.forEach(L => { if (+L.z[0] < -0.02 && +L.z[1] > -0.02) L.z[0] = -0.02; });
    }
    S.stack.sort((a, b) => a.z[0] - b.z[0]);
    renderLayers(); renderStack(); refreshStage(); requestDesign(0);
  }

  function renderLayers() {
    const rows = S.layers.map(L => {
      const k = keyOf(L.layer, L.datatype);
      const role = S.roles[k] || 'ignore';
      const sel = ['core', 'slab', 'ignore'].map(r =>
        `<option value="${r}"${r === role ? ' selected' : ''}>${esc(NF.t('ui.role.' + r))}</option>`).join('');
      const on = L.layer === S.sel.layer && (L.datatype | 0) === (S.sel.datatype | 0);
      return `<span class="sw" style="display:inline-block;width:12px;height:0;border-top:2px solid;border-color:${esc(L.color || 'var(--s1)')}"></span>
        <span style="font-weight:${on ? 600 : 400}">${L.layer}/${L.datatype} · ${esc(NF.t('ui.layer.polys', { n: L.polygons }))}</span>
        <select data-layer="${L.layer}" data-dt="${L.datatype}" style="width:78px">${sel}</select>`;
    }).join('');
    $('layerRows').innerHTML = rows || `<span class="fine">${esc(NF.t('ui.layer.empty'))}</span>`;
    $('layerRows').querySelectorAll('select').forEach(s => {
      s.onchange = () => setRole(+s.dataset.layer, +s.dataset.dt, s.value);
    });
    $('layerSum').textContent = NF.t('ui.layer.count', { n: S.layers.length });
    const opts = S.layers.map(L => {
      const k = keyOf(L.layer, L.datatype), on = k === keyOf(S.sel.layer, S.sel.datatype);
      return `<option value="${k}"${on ? ' selected' : ''}>${L.layer}/${L.datatype}${S.roles[k] === 'ignore' ? esc(NF.t('ui.layer.unmodeled')) : ''}</option>`;
    }).join('');
    $('portLayer').innerHTML = opts || '<option value="">—</option>';
    $('portLayer').onchange = () => {
      const [a, b] = $('portLayer').value.split('/');
      if (!a) return;
      S.sel = { layer: +a, datatype: +(b || 0) };
      renderLayers(); refreshStage(); requestDesign(0);
    };
  }

  function renderStack() {
    const mats = S.materials.length ? S.materials : (S.defaultMaterial ? [S.defaultMaterial] : []);
    const layerOpts = S.layers.map(L => `${L.layer}/${L.datatype}`);
    const rows = S.stack.map((L, i) => {
      const key = keyOf(L.layer, L.datatype);
      const opts = layerOpts.map(k => `<option${k === key ? ' selected' : ''}>${k}</option>`).join('');
      const mopts = mats.map(m => `<option${m === L.material ? ' selected' : ''}>${esc(m)}</option>`).join('');
      return `<tr data-i="${i}"><td><select data-k="layer" style="width:88px">${opts}</select></td>
        <td class="num"><input type="number" step="0.01" data-k="z0" value="${(+L.z[0]).toFixed(3)}" style="width:66px"></td>
        <td class="num"><input type="number" step="0.01" data-k="z1" value="${(+L.z[1]).toFixed(3)}" style="width:66px"></td>
        <td><select data-k="mat" style="width:150px">${mopts}</select></td>
        <td>${S.stack.length > 1 ? `<button class="btn link" data-k="del" title="${esc(NF.t('ui.stack.del'))}">×</button>` : ''}</td></tr>`;
    }).join('');
    const tb = $('stackTbl').querySelector('tbody');
    tb.innerHTML = rows || `<tr><td colspan="5" class="fine">${esc(NF.t('ui.stack.empty'))}</td></tr>`;
    tb.querySelectorAll('tr[data-i]').forEach(tr => {
      const L = S.stack[+tr.dataset.i];
      tr.querySelectorAll('[data-k]').forEach(el => {
        el.onchange = () => {
          const k = el.dataset.k;
          if (k === 'layer') { const [a, b] = el.value.split('/'); L.layer = +a; L.datatype = +b; }
          if (k === 'z0') L.z[0] = +el.value;
          if (k === 'z1') L.z[1] = +el.value;
          if (k === 'mat') L.material = el.value;
          if (k === 'del') { S.stack.splice(+tr.dataset.i, 1); }
          S.roles = rolesFromStack();
          renderStack(); renderLayers(); refreshStage(); requestDesign(0);
        };
      });
    });
    $('stackChip').textContent = NF.t('ui.stack.user');
    $('stackChip').className = 'src fact';
    $('stackNote').innerHTML = stackProblem() ? `<span class="st bad">${esc(stackProblem())}</span>`
      : esc(NF.t('ui.stack.note'));
    const bgs = S.materials.map(m =>
      `<option${m === S.bg ? ' selected' : ''}>${esc(m)}</option>`).join('');
    $('bgSel').innerHTML = bgs;
    $('bgSel').onchange = () => { S.bg = $('bgSel').value; requestDesign(0); };
  }

  function stackProblem() {
    for (const L of S.stack) if (!(+L.z[1] > +L.z[0])) return NF.t('ui.stack.bad_z', { layer: L.layer + '/' + L.datatype });
    const s = S.stack.slice().sort((a, b) => a.z[0] - b.z[0]);
    for (let i = 1; i < s.length; i++) {
      const same = +s[i].z[0] === +s[i - 1].z[0] && +s[i].z[1] === +s[i - 1].z[1];
      if (!same && +s[i].z[0] < +s[i - 1].z[1] - 1e-9) {
        return NF.t('ui.stack.overlap', { a: s[i - 1].layer + '/' + s[i - 1].datatype, b: s[i].layer + '/' + s[i].datatype });
      }
    }
    return '';
  }

  function renderDev() {
    const c = S.cand;
    $('devTitle').textContent = S.asset ? (S.name || S.asset.slice(0, 12)) : '—';
    const n = c ? c.ports.filter(p => p.enabled !== false).length : 0;
    $('devCap').innerHTML = c ? NF.stHtml('ok', NF.t('ui.dev.ports', { n })) : '';
    const parts = [];
    if (S.layers.length) parts.push(NF.t('ui.dev.summary', { n: S.layers.length, layer: S.sel.layer + '/' + S.sel.datatype }));
    if (c && c.ports.length) parts.push(NF.t('ui.dev.portlist', { ids: c.ports.filter(p => p.enabled !== false).map(p => p.id).join(' ') }));
    $('devWhy').textContent = parts.join(' · ');
  }

  // ---------------------------------------------------------------- scaffold request
  function selectedPorts() { return (S.cand && S.cand.ports) || []; }
  function portOn(id) { return S.enabled[id] !== false; }
  function injectIds() {
    const on = selectedPorts().filter(p => portOn(p.id)).map(p => p.id);
    const inj = (S.inject || []).filter(id => on.indexOf(id) >= 0);
    return inj.length ? inj : on;
  }

  function scaffoldBody() {
    return {
      asset_id: S.asset, layer: S.sel.layer, datatype: S.sel.datatype,
      stack: S.stack, background: S.bg, band: S.band, t_after: S.tAfter, nf: S.nf,
      pml: S.adv.pml, clear: S.adv.clear, clear_z: S.adv.clear_z, margin: S.adv.margin,
      enabled: S.enabled, inject: S.inject, backend: S.engine,
      threads: S.threads, parallel: S.parallel, precision: S.precision,
      modes: Object.keys(S.modes).length ? S.modes : null, gauss: S.gauss, t_max: S.tMax,
      res: S.resAuto ? null : S.res,
    };
  }

  function requestDesign(delay) {
    if (!S.asset) return;
    clearTimeout(designTimer);
    designTimer = setTimeout(doDesign, delay == null ? 250 : delay);
  }

  async function doDesign() {
    if (!S.asset) return;
    const seq = ++designSeq;
    $('estSub').textContent = NF.t('ui.est.computing');
    let d;
    try { d = await post('/v1/scaffold', scaffoldBody()); }
    catch (e) {
      if (seq === designSeq) {
        if (e.tokenExpired) { showTokenGate(NF.t('ui.token.expired')); return; }
        toast(NF.t('ui.toast.scaffold_fail', { detail: e.message })); $('estBig').textContent = '—';
      }
      return;
    }
    if (seq !== designSeq) return;
    S.design = d;
    if (!S.resAuto && !d.cands.some(c => c.res === S.res)) S.resAuto = true;
    S.cand = currentCand();
    renderDev(); renderRes(); renderPorts(); renderEstimate(); renderWarnings();
    refreshStage(); markStale();
    $('nf').placeholder = d.nf != null ? String(d.nf) : NF.t('ui.auto');
    $('tAfter').placeholder = d.t_after != null ? String(d.t_after) : NF.t('ui.auto');
  }

  function currentCand() {
    const cands = (S.design && S.design.cands) || [];
    if (!cands.length) return null;
    if (S.resAuto) {
      const ok = cands.filter(c => c.minutes <= 60);
      if (ok.length) return ok.slice().sort((a, b) => b.res - a.res)[0];
      return cands.slice().sort((a, b) => a.minutes - b.minutes)[0];
    }
    return cands.find(c => c.res === S.res) || cands[0];
  }

  function renderRes() {
    const cands = (S.design && S.design.cands) || [];
    const auto = currentCand();
    $('resSel').innerHTML = (cands.length
      ? `<option value="auto">${esc(NF.t('ui.res.auto', { res: auto ? auto.res : '?' }))}</option>` +
        cands.map(c => `<option value="${c.res}">${esc(NF.t('ui.res.cand', { res: c.res, n: (c.N || []).join('×'), dur: fmtDur(c.minutes * 60) }))}</option>`).join('')
      : `<option>${esc(NF.t('ui.res.none'))}</option>`);
    $('resSel').value = S.resAuto ? 'auto' : String(S.res);
    $('resSel').onchange = () => {
      S.resAuto = $('resSel').value === 'auto';
      if (!S.resAuto) S.res = +$('resSel').value;
      S.cand = currentCand();
      renderRes(); renderPorts(); renderEstimate(); renderWarnings(); refreshStage(); markStale();
    };
    const c = currentCand();
    if (!c) {
      const why = (S.design && S.design.why) || {};
      $('resNote').innerHTML = Object.keys(why).length
        ? `<span class="st bad">${esc(NF.t('ui.res.none'))}</span> ` + esc(Object.entries(why).map(([r, w]) => NF.t('ui.res.why_item', { res: r, why: w })).join(NF.t('ui.sep')))
        : '';
      return;
    }
    const h = 1 / c.res, dm = c.domain || { x: [0, 0], y: [0, 0], z: [0, 0] };
    $('resNote').textContent = NF.t('ui.res.domain', {
      x0: dm.x[0].toFixed(1), x1: dm.x[1].toFixed(1),
      y0: dm.y[0].toFixed(1), y1: dm.y[1].toFixed(1),
      z: dm.z[1].toFixed(1), h: h.toFixed(3),
    });
  }

  function renderPorts() {
    const c = S.cand, tb = $('portTbl').querySelector('tbody');
    if (!c) { tb.innerHTML = `<tr><td colspan="6" class="fine">${esc(NF.t('ui.ports.empty'))}</td></tr>`; $('portSum').textContent = ''; return; }
    const inj = new Set(injectIds());
    const rows = c.ports.map(p => {
      const on = portOn(p.id);
      const win = p.window && p.window.auto === false
        ? `<span class="pill" title="${esc(NF.t('ui.ports.win_title') + (p.clipped ? NF.t('ui.ports.clipped') : ''))}">${esc(NF.t('ui.ports.explicit'))}${p.clipped ? ' ▲' : ''}</span>`
        : `<span class="pill">${esc(NF.t('ui.ports.win_auto'))}</span>`;
      return `<tr data-p="${esc(p.id)}" class="${on ? '' : 'off'}">
        <td><input type="checkbox" data-k="on"${on ? ' checked' : ''}></td>
        <td><b>${esc(p.id)}</b>${injectIds()[0] === p.id ? ` <span class="pill">${esc(NF.t('ui.ports.src'))}</span>` : ''}</td>
        <td>${esc(sideTxt(p.side))} · ${esc(p.axis)}${p.sign > 0 ? '+' : '−'}</td>
        <td>${win}</td>
        <td><input type="text" data-k="modes" value="${esc(S.modes[p.id] || 'TE0')}" style="width:74px"
          title="${esc(NF.t('ui.ports.modes.title'))}"${on ? '' : ' disabled'}></td>
        <td><input type="checkbox" data-k="inj"${inj.has(p.id) ? ' checked' : ''}${on && !S.gauss ? '' : ' disabled'}></td></tr>`;
    }).join('');
    tb.innerHTML = rows;
    tb.querySelectorAll('tr[data-p]').forEach(tr => {
      const id = tr.dataset.p;
      tr.querySelector('[data-k=on]').onchange = e => {
        S.enabled[id] = e.target.checked;
        if (!selectedPorts().some(p => portOn(p.id))) { S.enabled[id] = true; e.target.checked = true; toast(NF.t('ui.toast.keep_port')); return; }
        requestDesign(0);
      };
      tr.querySelector('[data-k=modes]').onchange = e => {
        const v = e.target.value.trim().toUpperCase().replace(/\s+/g, '');
        if (v && !/^(TE|TM|ANY)\d+(,(TE|TM|ANY)\d+)*$/.test(v)) { toast(NF.t('ui.toast.modes_fmt')); e.target.value = S.modes[id] || 'TE0'; return; }
        if (!v || v === 'TE0') delete S.modes[id]; else S.modes[id] = v;
        renderPorts(); renderEstimate(); markStale();
      };
      tr.querySelector('[data-k=inj]').onchange = () => {
        const sel = Array.from(tb.querySelectorAll('tr[data-p]'))
          .filter(r => r.querySelector('[data-k=inj]').checked).map(r => r.dataset.p);
        if (!sel.length) { toast(NF.t('ui.toast.keep_inject')); renderPorts(); return; }
        const all = selectedPorts().filter(p => portOn(p.id)).map(p => p.id);
        S.inject = sel.length === all.length ? null : sel;
        requestDesign(0);
      };
      tr.onmouseenter = () => { S.stage && S.stage.highlightPort && S.stage.highlightPort(id); tr.classList.add('hl'); };
      tr.onmouseleave = () => { S.stage && S.stage.highlightPort && S.stage.highlightPort(null); tr.classList.remove('hl'); };
    });
    const n = selectedPorts().filter(p => portOn(p.id)).length;
    $('portSum').textContent = NF.t('ui.ports.sum', { n, total: c.ports.length, k: injectIds().length });
    $('portNote').textContent = NF.t('ui.ports.note') +
      ((c.notes || []).length ? ' ' + c.notes.join(NF.t('ui.sep')) : '');
  }

  function renderEstimate() {
    const c = S.cand;
    if (!c) { $('estBig').textContent = '—'; $('estSub').textContent = ''; $('estWhy').textContent = ''; return; }
    const e = c.estimate || {};
    const nInj = injectIds().length;
    $('estBig').textContent = e.total != null ? fmtDur(e.total) : fmtDur(c.minutes * 60);
    const eng = S.engines.find(x => x.id === S.engine);
    const mem = e.mem_gb;
    const memTxt = mem == null ? '' : (mem < 1 ? NF.t('ui.est.mem_mb', { n: Math.round(mem * 1024) }) : NF.t('ui.est.mem_gb', { n: mem.toFixed(1) }));
    $('estSub').textContent = NF.t('ui.est.runs', { n: nInj, dur: fmtDur(e.per_port != null ? e.per_port : c.minutes * 60) }) +
      (e.parallel > 1 ? NF.t('ui.est.parallel', { n: e.parallel }) : '') +
      NF.t('ui.est.grid', { n: (c.N || []).join('×'), steps: Math.round(c.steps || 0).toLocaleString() }) +
      (memTxt ? ' · ' + memTxt : '');
    if (mem != null && eng && eng.mem_gb && mem > 0.9 * eng.mem_gb) {
      $('estSub').innerHTML += ` · <span class="st bad">${esc(NF.t('ui.est.vram', { mem: mem.toFixed(1), cap: eng.mem_gb.toFixed(0) }))}</span>`;
    }
    $('estWhy').textContent = NF.t('ui.est.why');
    $('runBtn').disabled = false;
  }

  function renderWarnings() {
    const list = [];
    const c = S.cand;
    for (const t of (c && c.notes) || []) list.push(['warn', NF.t('ui.warn.cat.ports'), t]);
    const bad = stackProblem();
    if (bad) list.push(['bad', NF.t('ui.warn.cat.stack'), bad]);
    const e = c && c.estimate;
    const eng = S.engines.find(x => x.id === S.engine);
    if (e && e.mem_gb != null && eng && eng.mem_gb && e.mem_gb > 0.9 * eng.mem_gb) {
      list.push(['warn', NF.t('ui.warn.cat.vram'), NF.t('ui.warn.vram', { mem: e.mem_gb.toFixed(1), cap: eng.mem_gb.toFixed(0) })]);
    }
    if (c && c.minutes > 30) list.push(['warn', NF.t('ui.warn.cat.time'), NF.t('ui.warn.time', { dur: fmtDur(c.minutes * 60) })]);
    $('warnCount').textContent = list.length ? NF.t('ui.warn.count', { n: list.length }) : '';
    if ($('warnDot')) $('warnDot').classList.toggle('hide', !list.length);
    $('warns').innerHTML = list.length ? list.map(([g, k, v]) =>
      `<div class="w"><b class="st ${g}">${esc(k)}</b><span>${esc(v)}</span></div>`).join('')
      : `<span class="fine">${esc(NF.t('ui.warn.none'))}</span>`;
  }

  // ---------------------------------------------------------------- engines
  function renderEngines() {
    const opts = S.engines.map(e => {
      const st = e.disabled ? NF.t('ui.engine.tag_off') : NF.t('ui.engine.tag_on');
      return `<option value="${esc(e.id)}"${e.disabled ? ' disabled' : ''}>${esc(NF.t(e.nameKey))}${esc(st)}</option>`;
    }).join('');
    $('engSel').innerHTML = opts || `<option>${esc(NF.t('ui.engine.cpu'))}</option>`;
    $('engSel').value = S.engine;
    $('engSel').onchange = () => {
      S.engine = $('engSel').value;
      localStorage.setItem(ENG, S.engine);
      S.threads = null; S.parallel = 1;
      renderEngines(); requestDesign(0);
    };
    const e = S.engines.find(x => x.id === S.engine);
    const precs = (e && e.precision && e.precision.length) ? e.precision : ['float64'];
    if (!S.precUser || precs.indexOf(S.precision) < 0) S.precision = precs[0];
    $('precSel').innerHTML = precs.map(p => `<option value="${p}"${p === S.precision ? ' selected' : ''}>` +
      esc(p === 'float32' ? NF.t('ui.prec.f32') : NF.t('ui.prec.f64')) + '</option>').join('');
    $('precSel').onchange = () => { S.precision = $('precSel').value; S.precUser = true; requestDesign(0); };
    const th = $('threads'), par = $('parallel');
    th.max = (e && e.max_threads) || 64;
    th.disabled = !(e && e.threads);
    par.disabled = !(e && e.parallel);
  }

  // ---------------------------------------------------------------- input sync
  function syncInputs() {
    $('band0').value = S.band[0]; $('band1').value = S.band[1];
    $('pml').value = S.adv.pml; $('clear').value = S.adv.clear; $('clearZ').value = S.adv.clear_z;
    $('margin').value = S.adv.margin;
    $('nf').value = S.nf == null ? '' : S.nf;
    $('tAfter').value = S.tAfter == null ? '' : S.tAfter;
    $('tMax').value = S.tMax == null ? '' : S.tMax;
    $('srcKind').value = S.gauss ? 'gauss' : 'mode';
    $('gaussRow').classList.toggle('hide', !S.gauss);
    const g = S.gauss || {};
    $('gWaist').value = g.waist != null ? g.waist : '';
    $('gSide').value = g.side || 'x-';
    $('gPol').value = g.pol || 'b';
    $('threads').value = S.threads == null ? '' : S.threads;
    $('parallel').value = S.parallel || 1;
  }

  function bindConfig() {
    const num = id => { const v = $(id).value; return v === '' ? null : +v; };
    $('band0').onchange = $('band1').onchange = () => {
      const a = num('band0'), b = num('band1');
      if (!(a > 0) || !(b > a)) { toast(NF.t('ui.toast.band')); return; }
      S.band = [a, b]; requestDesign();
    };
    [['pml', 'pml'], ['clear', 'clear'], ['clearZ', 'clear_z'], ['margin', 'margin']].forEach(([id, k]) => {
      $(id).onchange = () => { S.adv[k] = num(id); requestDesign(); };
    });
    $('nf').onchange = () => { S.nf = num('nf'); requestDesign(); };
    $('tAfter').onchange = () => { S.tAfter = num('tAfter'); requestDesign(); };
    $('tMax').onchange = () => { S.tMax = num('tMax'); requestDesign(); };
    const readGauss = () => {
      if ($('srcKind').value !== 'gauss') { S.gauss = null; }
      else {
        const w = num('gWaist');
        if (w != null && !(w > 0)) { toast(NF.t('ui.toast.waist')); return; }
        S.gauss = { side: $('gSide').value, pol: $('gPol').value };
        if (w != null) S.gauss.waist = w;
      }
      $('gaussRow').classList.toggle('hide', !S.gauss);
      renderPorts(); requestDesign(0);
    };
    ['srcKind', 'gWaist', 'gSide', 'gPol'].forEach(id => { $(id).onchange = readGauss; });
    $('threads').onchange = () => { S.threads = num('threads'); requestDesign(); };
    $('parallel').onchange = () => { S.parallel = Math.max(1, num('parallel') || 1); requestDesign(); };
    $('stackAddBtn').onclick = () => {
      const top = Math.max.apply(null, S.stack.map(L => +L.z[1]).concat([0]));
      const other = S.layers.find(L => !S.stack.some(s => keyOf(s.layer, s.datatype) === keyOf(L.layer, L.datatype))) || S.layers[0];
      if (!other) return;
      S.stack.push({ id: 'L' + (S.stack.length + 1), layer: other.layer, datatype: other.datatype,
                     z: [+top.toFixed(3), +(top + 0.1).toFixed(3)], material: S.defaultMaterial });
      S.roles = rolesFromStack();
      renderStack(); renderLayers(); refreshStage(); requestDesign(0);
    };
    $('runBtn').onclick = startRun;
    $('cancelBtn').onclick = cancelRun;
    $('gotoResultBtn').onclick = () => route('result');
    $('errLogBtn').onclick = () => { const l = $('errLog'); l.classList.toggle('hide'); if (!l.classList.contains('hide')) l.scrollTop = l.scrollHeight; };
  }

  // ---------------------------------------------------------------- viewport
  function ensureStage() {
    if (S.stage || !NF.Stage || !$('cv')) return;
    S.stage = new NF.Stage($('cv'), { tools: $('ovTools'), legend: $('ovLegend'), status: $('ovStatus') });
    S.stage.on('portclick', (id, xy) => showPortPop(id, xy));
    const syncVSeg = m => $('vSeg').querySelectorAll('button').forEach(x => x.classList.toggle('on', x.dataset.v === m));
    S.stage.on('mode', syncVSeg);
    $('vSeg').querySelectorAll('button').forEach(b => b.onclick = e => {
      e.stopPropagation();
      syncVSeg(b.dataset.v);
      S.stage.setMode(b.dataset.v);
    });
  }

  function scene() {
    const c = S.cand;
    return {
      layout: S.layout || { groups: [], total_polys: 0, shown_polys: 0, decimated: false },
      origin: (S.design && S.design.info && S.design.info.origin) || [0, 0],
      stack: S.stack.map(L => ({ id: L.id, layer: +L.layer, datatype: +L.datatype || 0, z: [+L.z[0], +L.z[1]],
                                 material: L.material, source: L.source || 'user' })),
      background: S.bg,
      domain: c ? { x: c.domain.x.slice(), y: c.domain.y.slice(), z: c.domain.z.slice(), pml: S.adv.pml } : null,
      ports: c ? c.ports.map(p => ({
        id: p.id, axis: p.axis, sign: p.sign, pos: p.pos, side: p.side, center: p.center, width: p.width,
        window: p.window, clipped: !!p.clipped, enabled: portOn(p.id),
        inject: injectIds().indexOf(p.id) >= 0, src: injectIds()[0] === p.id,
      })) : [],
    };
  }

  function refreshStage() {
    if (!S.stage) return;
    try { S.stage.setScene(scene()); } catch (e) { console.error(e); }
  }

  function showPortPop(id, xy) {
    const pop = $('portPop'), c = S.cand;
    const p = c && c.ports.find(q => q.id === id);
    if (!p) return;
    pop.innerHTML = `<div class="hd"><b>${esc(p.id)}</b><span class="fine">${esc(sideTxt(p.side))} · ${esc(p.axis)}${p.sign > 0 ? '+' : '−'}</span>
      <button class="x" id="popClose">×</button></div>
      <dl><dt>${esc(NF.t('ui.pop.pos'))}</dt><dd>${(p.pos).toFixed(3)} µm</dd>
      <dt>${esc(NF.t('ui.pop.center'))}</dt><dd>${(p.center).toFixed(3)} µm</dd>
      <dt>${esc(NF.t('ui.pop.width'))}</dt><dd>${(p.width).toFixed(3)} µm</dd>
      <dt>${esc(NF.t('ui.pop.win'))}</dt><dd>${esc(p.window && p.window.auto === false ? NF.t('ui.ports.explicit') + (p.clipped ? NF.t('ui.pop.clipped') : '') : NF.t('ui.pop.win_auto'))}</dd>
      <dt>neff / TE%</dt><dd>${esc(NF.t('ui.pop.after_run'))}</dd></dl>
      <div class="row"><label class="fine"><input type="checkbox" id="popOn"${portOn(p.id) ? ' checked' : ''}> ${esc(NF.t('ui.pop.on'))}</label>
      <label class="fine"><input type="checkbox" id="popInj"${injectIds().indexOf(p.id) >= 0 ? ' checked' : ''}${portOn(p.id) ? '' : ' disabled'}> ${esc(NF.t('ui.pop.inj'))}</label></div>`;
    pop.classList.remove('hide');
    pop.style.left = Math.max(6, Math.min(xy[0] - 20, (pop.parentElement.clientWidth || 400) - 280)) + 'px';
    pop.style.top = Math.max(6, xy[1] + 12) + 'px';
    $('popClose').onclick = () => pop.classList.add('hide');
    $('popOn').onchange = e => {
      S.enabled[id] = e.target.checked;
      if (!selectedPorts().some(q => portOn(q.id))) { S.enabled[id] = true; e.target.checked = true; toast(NF.t('ui.toast.keep_port')); return; }
      requestDesign(0);
    };
    $('popInj').onchange = e => {
      const on = selectedPorts().filter(q => portOn(q.id)).map(q => q.id);
      const cur = new Set(injectIds());
      if (e.target.checked) cur.add(id); else cur.delete(id);
      if (!cur.size) { e.target.checked = true; toast(NF.t('ui.toast.keep_inject')); return; }
      S.inject = on.every(x => cur.has(x)) ? null : Array.from(cur);
      requestDesign(0);
    };
  }

  // ---------------------------------------------------------------- run
  function buildJobRequest() {
    const c = S.cand;
    const spec = JSON.parse(JSON.stringify(c.spec));
    spec.numerics = spec.numerics || {};
    spec.numerics.precision = S.precision || 'float64';
    const inj = injectIds();
    if (!S.gauss && inj.length) spec.excitation.source.port = inj[0];
    const plots = Array.from(new Set(S.plots.concat(['conservation'])));
    const backend = S.engine === 'local-gpu' ? 'gpu' : 'cpu';
    return {
      spec,
      execution_request: {
        backend, threads: S.threads, port_parallel: S.parallel || 1,
        ports: S.gauss ? null : inj, plots, allow_unconverged: false,
      },
    };
  }

  async function startRun() {
    if (!S.asset) { toast(NF.t('ui.toast.need_gds')); route('home'); return; }
    if (S.running) return;
    const bad = stackProblem();
    if (bad) { toast(bad); return; }
    const c = S.cand;
    if (!c || !c.spec) { toast(NF.t('ui.toast.no_res')); return; }
    if (c.minutes > 30 && !confirm(NF.t('ui.confirm.long', { dur: fmtDur(c.minutes * 60) }))) return;
    S.running = true;
    $('runBtn').disabled = true;
    $('runBtn').textContent = NF.t('ui.run.starting');
    $('errBox').classList.add('hide');
    try {
      const body = buildJobRequest();
      S.frozen = JSON.parse(JSON.stringify(scaffoldBody()));
      const st = await post('/v1/jobs', body);
      S.job = st.id;
      localStorage.setItem(LAST, st.id);
      S.status = st;
      S.resultReady = false;
      setState(st.state);
      $('prog').classList.remove('hide');
      $('cancelBtn').classList.remove('hide');
      $('gotoResultBtn').classList.add('hide');
      streamProgress(st.id);
    } catch (e) {
      if (e.tokenExpired) { showTokenGate(NF.t('ui.token.expired')); finishRun(); return; }
      showError(e.envelope || { message: e.message });
      finishRun();
      toast(NF.t('ui.toast.start_fail', { detail: e.message }));
    }
  }

  function streamProgress(jid) {
    if (S.sseCtrl) S.sseCtrl.abort();
    S.sseCtrl = NF.sse(`/v1/jobs/${jid}/events`, st => {
      S.status = st;
      renderProgress(st);
      const done = (st.ports || []).filter(p => p.state === 'done').map(p => p.id);
      if (done.length) {
        S.resultReady = true;
        if (S.page === 'result' || S.results) resultsRefresh();
      }
      const u = uiState(st.state);
      if (u === 'done' || u === 'failed' || u === 'cancelled' || st.state === 'partial_failed') {
        finishRun(); setState(st.state);
        if (st.state === 'succeeded') { S.resultReady = true; toast(NF.t('ui.toast.done'), true); refreshStatus().then(() => route('result')); }
        else if (st.state === 'failed' || st.state === 'partial_failed') showError(st.error || { message: NF.t('ui.run.failed') });
      } else setState(st.state);
    }, err => {
      if (err) { toast(NF.t('ui.toast.sse', { detail: err.message })); poll(); }
    });
  }

  async function cancelRun() {
    if (!S.job) return;
    try { await post(`/v1/jobs/${S.job}/cancel`, {}); toast(NF.t('ui.toast.cancel_req')); }
    catch (e) { toast(NF.t('ui.toast.cancel_fail', { detail: e.message })); }
  }

  function finishRun() {
    S.running = false;
    $('runBtn').disabled = false;
    $('runBtn').textContent = NF.t('ui.run.start');
    $('cancelBtn').classList.add('hide');
  }

  async function poll() {
    clearTimeout(pollTimer);
    if (!S.job) return;
    try {
      const st = await api(`/v1/jobs/${S.job}`);
      S.status = st;
      renderProgress(st);
      const u = uiState(st.state);
      if (u === 'done' || u === 'failed' || u === 'cancelled' || st.state === 'partial_failed') {
        finishRun(); setState(st.state);
        if (st.result_ready) { S.resultReady = true; if (S.page === 'result') resultsRefresh(); }
        if (st.state === 'failed' || st.state === 'partial_failed') showError(st.error || { message: NF.t('ui.run.failed') });
        return;
      }
      setState(st.state);
    } catch (e) {
      if (e.tokenExpired) { showTokenGate(NF.t('ui.token.expired')); finishRun(); return; }
      toast(NF.t('ui.toast.status_fail', { detail: e.message }));
    }
    pollTimer = setTimeout(poll, 1500);
  }

  async function refreshStatus() {
    try { S.status = await api(`/v1/jobs/${S.job}`); renderProgress(S.status); }
    catch (e) { /* a failed status read must not break the results page */ }
  }

  function renderProgress(st) {
    const pct = Math.round((st.progress || 0) * 100);
    $('progBar').style.width = pct + '%';
    const eng = S.engines.find(e => e.id === (st.backend === 'gpu' ? 'local-gpu' : 'local-cpu'));
    $('progState').textContent = `${stateTxt(st.state) || st.state} · ${pct}%` +
      (eng ? ' · ' + NF.t(eng.nameKey) : '') + (st.elapsed ? NF.t('ui.prog.elapsed', { dur: fmtDur(st.elapsed) }) : '');
    $('portCards').innerHTML = (st.ports || []).map(p => {
      const f = p.total ? Math.min(1, p.step / p.total) : (p.state === 'done' ? 1 : 0);
      const eta = p.eta_s != null && p.state === 'running' ? NF.t('ui.prog.eta', { dur: fmtDur(p.eta_s) }) : '';
      const meta = p.state === 'done' ? NF.t('ui.prog.done', { dur: fmtDur(p.elapsed || 0) })
        : p.total ? NF.t('ui.prog.steps', { step: p.step.toLocaleString(), total: p.total.toLocaleString(), eta }) : NF.t('ui.port.waiting');
      return `<div class="portcard"><div class="hd"><span class="pid">${esc(NF.t('ui.prog.inject', { id: p.id }))}</span>
        <span class="pst ${esc(p.state)}">${esc(stateTxt(p.state) || p.state)}</span></div>
        <div class="pbar"><i style="width:${Math.round(f * 100)}%"></i></div>
        <div class="pmeta">${esc(meta)}</div></div>`;
    }).join('') || `<span class="fine">${esc(NF.t('ui.prog.wait_first'))}</span>`;
  }

  function showError(st) {
    const box = $('errBox');
    box.classList.remove('hide');
    st = st || {};
    const code = st.code || '';
    $('errCode').textContent = code ? String(code) : NF.t('ui.run.failed');
    $('errMsg').textContent = st.message || st.hint || NF.t('ui.err.unknown');
    $('errLog').textContent = st.suggested_fix || st.hint || '';
  }

  // ---------------------------------------------------------------- results page
  function ensureResults() {
    if (S.results || !NF.Results || !$('pgResult')) return;
    S.results = new NF.Results($('pgResult'));
  }

  function outlineOf() {
    const c = S.cand;
    if (!S.layout || !c) return null;
    const o = (S.design && S.design.info && S.design.info.origin) || [0, 0];
    const polys = [];
    for (const g of S.layout.groups || []) {
      if ((S.roles[keyOf(g.layer, g.datatype)] || 'core') === 'ignore') continue;
      for (const p of g.polygons || []) {
        const q = new Array(p.length);
        for (let i = 0; i < p.length; i += 2) { q[i] = p[i] + o[0]; q[i + 1] = p[i + 1] + o[1]; }
        polys.push(q);
      }
    }
    return { polys, domain: c.domain };
  }

  function resultsJob() {
    const st = S.status || {};
    const done = (st.ports || []).filter(p => p.state === 'done').map(p => p.id);
    return {
      id: S.job,
      state: uiState(st.state) || (S.resultReady ? 'done' : 'idle'),
      port_ids: selectedPorts().map(p => p.id),
      inject_ids: injectIds(),
      done_ports: done,
      error: st.error || null,
      log: '',
      outline: outlineOf(),
    };
  }

  function resultsRefresh() {
    if (!S.job) return;
    ensureResults();
    if (!S.results) return;
    S.results.setJob(resultsJob());
    S.results.refresh();
  }

  function showResults() {
    if (!S.resultReady) {
      S.results = null;
      $('pgResult').innerHTML = `<div class="card res-empty-card">
        <b>${esc(NF.t('ui.results.empty.title'))}</b>
        <span class="fine">${esc(S.job ? NF.t('ui.results.empty.running') : NF.t('ui.results.empty.nojob'))}</span>
        <button class="btn pri sm" id="emptyBackBtn">${esc(S.job ? NF.t('ui.results.empty.back_model') : NF.t('ui.results.empty.back_home'))}</button>
      </div>`;
      $('emptyBackBtn').onclick = () => route(S.asset ? 'model' : 'home');
      return;
    }
    ensureResults();
    if (!S.results) {
      $('pgResult').innerHTML = `<div class="card"><div class="card-bd fine">${esc(NF.t('ui.results.missing'))}</div></div>`;
      return;
    }
    resultsRefresh();
    S.results.setStale(configDiffs(), { onRestore: restoreFrozen, onRerun: () => { route('model'); startRun(); } });
  }

  // ---------------------------------------------------------------- staleness
  function configDiffs() {
    if (!S.resultReady || !S.frozen) return [];
    const now = scaffoldBody();
    const f = S.frozen, out = [];
    const j = v => JSON.stringify(v);
    const stk = a => j((a || []).map(L => [+L.layer, +(L.datatype || 0),
      +(+L.z[0]).toFixed(6), +(+L.z[1]).toFixed(6), String(L.material || '')]));
    if (f.band && S.band && j(f.band) !== j(S.band)) out.push(NF.t('ui.diff.band', { old: f.band[0] + '–' + f.band[1], new: S.band[0] + '–' + S.band[1] }));
    if (f.stack != null && stk(f.stack) !== stk(S.stack)) out.push(NF.t('ui.diff.stack'));
    if (f.engine !== S.engine) out.push(NF.t('ui.diff.engine', { old: f.engine, new: S.engine }));
    if (f.layer !== S.sel.layer) out.push(NF.t('ui.diff.layer'));
    if (j(f.enabled || {}) !== j(S.enabled)) out.push(NF.t('ui.diff.enabled'));
    if (j(f.inject || null) !== j(S.inject || null)) out.push(NF.t('ui.diff.inject'));
    return out;
  }

  function markStale() {
    if (!S.results || !S.resultReady) return;
    S.results.setStale(configDiffs(), { onRestore: restoreFrozen, onRerun: () => { route('model'); startRun(); } });
  }

  function restoreFrozen() {
    if (!S.frozen) return;
    const o = S.frozen;
    if (o.stack && o.stack.length) S.stack = o.stack.map(L => Object.assign({}, L, { z: L.z.slice() }));
    if (o.background) S.bg = o.background;
    if (o.band) S.band = o.band.slice();
    S.nf = o.nf || null; S.tAfter = o.t_after || null; S.tMax = o.t_max != null ? +o.t_max : null;
    S.modes = Object.assign({}, o.modes || {});
    S.gauss = o.gauss ? Object.assign({}, o.gauss) : null;
    for (const k of Object.keys(S.adv)) if (o[k] != null) S.adv[k] = +o[k];
    S.enabled = o.enabled || {};
    S.inject = o.inject || null;
    if (o.engine) S.engine = o.engine;
    S.roles = rolesFromStack();
    renderLayers(); renderStack(); renderDev();
    requestDesign(0);
    toast(NF.t('ui.toast.restored'), true);
  }

  // ---------------------------------------------------------------- recent jobs
  async function refreshRecent() {
    try {
      const j = await api('/v1/jobs', { query: { limit: 12 } });
      const recent = j.jobs || [];
      $('recentList').innerHTML = recent.length ? recent.map(x => {
        const t = x.created ? new Date(x.created * 1000).toLocaleString(NF.lang || 'en',
          { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }) : '';
        return `<button class="item" data-id="${esc(x.id)}">
          <div class="t"><span>${esc(x.title || x.id)}</span><span class="fine">${esc(stateTxt(x.state) || x.state)}</span></div>
          <div class="s">${esc(t)}${x.ports ? ' · ' + esc(NF.t('ui.recent.ports', { n: x.ports })) : ''}${x.res ? ' · res ' + x.res : ''}</div>
        </button>`;
      }).join('') : `<span class="fine">${esc(NF.t('ui.recent.empty'))}</span>`;
      $('recentList').querySelectorAll('.item').forEach(b => b.onclick = () => openJob(b.dataset.id));
    } catch (e) { $('recentList').innerHTML = `<span class="fine">${esc(NF.t('ui.recent.fail'))}</span>`; }
  }

  // ---------------------------------------------------------------- chrome & navigation
  const ICON_MOON = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M16 11.8A6.5 6.5 0 1 1 8.2 4a5.2 5.2 0 0 0 7.8 7.8z"/></svg>';
  const ICON_SUN = '<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="10" cy="10" r="3.4"/><path d="M10 2.5v2M10 15.5v2M2.5 10h2M15.5 10h2M4.7 4.7l1.4 1.4M13.9 13.9l1.4 1.4M15.3 4.7l-1.4 1.4M6.1 13.9l-1.4 1.4"/></svg>';

  function applyTheme(t) {
    document.documentElement.setAttribute('data-theme', t);
    $('themeBtn').innerHTML = t === 'dark' ? ICON_SUN : ICON_MOON;
    $('themeBtn').title = t === 'dark' ? NF.t('ui.theme.light') : NF.t('ui.theme.dark');
    localStorage.setItem(THEME, t);
    if (S.stage) S.stage.redraw();
    if (S.results) S.results.redraw();
  }

  function bindChrome() {
    document.querySelectorAll('#tabs .tab').forEach(b => b.onclick = () => {
      if (b.dataset.page === 'model' && !S.asset) { toast(NF.t('ui.toast.need_gds')); return; }
      route(b.dataset.page);
    });
    if ($('railTabs')) {
      $('railTabs').querySelectorAll('.rtab').forEach(b => b.onclick = () => {
        const k = b.dataset.rtab;
        $('railTabs').querySelectorAll('.rtab').forEach(x => x.classList.toggle('on', x === b));
        document.querySelectorAll('.rail-pane').forEach(p => p.classList.toggle('hide', p.dataset.rp !== k));
      });
    }
    if ($('railToggle')) {
      $('railToggle').onclick = () => {
        const collapsed = $('mwrap').classList.toggle('collapsed');
        $('railToggle').classList.toggle('on', collapsed);
        setTimeout(() => {
          if (S.stage) {
            if (S.stage.v2) S.stage.v2.fit();
            if (S.stage.v3) S.stage.v3.v.k = 0;
            S.stage.redraw();
          }
        }, 200);
      };
    }
    const drop = $('drop');
    const pick = () => $('fileInput').click();
    drop.onclick = e => { if (e.target.tagName !== 'BUTTON') pick(); };
    $('pickBtn').onclick = e => { e.preventDefault(); e.stopPropagation(); pick(); };
    $('fileInput').onchange = () => upload($('fileInput').files[0]);
    ['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
    ['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
    drop.addEventListener('drop', e => upload(e.dataTransfer.files[0]));
    $('themeBtn').onclick = () => applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
    window.addEventListener('resize', () => {
      if (S.page === 'model' && S.stage) S.stage.redraw();
      if (S.page === 'result' && S.results) S.results.redraw();
    });
    window.addEventListener('popstate', () => boot(true));
  }

  // ---------------------------------------------------------------- language switching
  // Re-render the active view's dynamic text from cached state; no refetch.
  function onLangChange() {
    document.title = NF.t('ui.title');
    const sel = $('langSelect');
    if (sel) sel.value = NF.lang;
    // Restore header text that NF.applyDom reset to the static fallbacks.
    $('fileName').textContent = S.asset ? S.name : NF.t('ui.file.none');
    $('fileMeta').textContent = S.cell ? ' · ' + S.cell : '';
    if (topStateRaw) setState(topStateRaw);
    applyTheme(document.documentElement.getAttribute('data-theme') || 'light');
    if (S.running) $('runBtn').textContent = NF.t('ui.run.starting');
    if (S.design) {
      $('nf').placeholder = S.design.nf != null ? String(S.design.nf) : NF.t('ui.auto');
      $('tAfter').placeholder = S.design.t_after != null ? String(S.design.t_after) : NF.t('ui.auto');
    }
    // Server-rendered scaffold notes / res reasons arrive in the request language:
    // re-request the design so they re-render in the new locale without a reload.
    if (S.asset && S.design) requestDesign(0);
    if (S.page === 'home') refreshRecent();
    if (S.page === 'model') {
      renderLayers(); renderStack(); renderDev(); renderEngines();
      renderRes(); renderPorts(); renderEstimate(); renderWarnings();
      if (S.status) renderProgress(S.status);
      if (S.stage) { S.stage.renderTools(); S.stage.renderLegend(); S.stage.redraw(); }
    }
    if (S.page === 'result') {
      if (S.resultReady && S.results) { S.results.relocalize(); markStale(); }
      else showResults();
    } else if (S.results) {
      S.results.relocalize();
    }
  }

  // ---------------------------------------------------------------- bootstrap
  async function boot(silent, qsIn) {
    if (!NF.getToken()) { showTokenGate(); return; }
    hideTokenGate();
    const qs = qsIn || new URLSearchParams(location.search);
    const page = qs.get('page') || (qs.get('job') ? 'result' : 'home');
    const job = qs.get('job') || localStorage.getItem(LAST);
    await loadCapabilities();
    refreshRecent();
    ensureStage();
    if (job) { await openJob(job); if (!silent) return; }
    if (!job) route('home');
    else if (!silent || page === 'result' || page === 'model') route(page);
  }

  bindTokenGate();
  bindChrome();
  bindConfig();
  syncInputs();
  applyTheme(localStorage.getItem(THEME) || 'light');
  document.addEventListener('lfdtd:langchange', onLangChange);
  const QS0 = new URLSearchParams(location.search);
  // Load the locale pack before the first render so all dynamic text starts localized.
  NF.init().then(() => {
    applyTheme(localStorage.getItem(THEME) || 'light');
    populateLangSelect();
    document.title = NF.t('ui.title');
    boot(false, QS0);
  });
})();
