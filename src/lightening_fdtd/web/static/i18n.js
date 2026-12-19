/* Native zero-framework i18n for the Web UI. Extends window.NF (see util.js).
 * Priority: URL ?lang= > localStorage["lfdtd.lang"] > navigator.languages > 'en'.
 * Locale packs are fetched from GET /v1/i18n/{locale} (public read); the selector
 * options come from GET /v1/capabilities "locales" (drop-in third locales work
 * without any HTML/CSS/JS change). Emits "lfdtd:langchange" on document so views
 * re-render dynamic text. Machine contracts (DOM ids, classes, /v1 paths, state
 * enums) never change with language.
 */
(function (global) {
  'use strict';
  const NF = global.NF = global.NF || {};
  const LANG_KEY = 'lfdtd.lang';
  NF.lang = 'en';
  NF.messages = {};
  NF.fallback = {};
  NF.locales = [{ code: 'en', label: 'English', direction: 'ltr' }];

  function fmt(tpl, params) {
    return String(tpl).replace(/\{(\w+)\}/g, (m, k) =>
      (params && params[k] !== undefined && params[k] !== null) ? String(params[k]) : m);
  }

  NF.t = function (key, params) {
    const v = NF.messages[key] !== undefined ? NF.messages[key] : NF.fallback[key];
    return v === undefined ? key : fmt(v, params);
  };

  // Best installed pack for one BCP-47-ish tag, or null (mirrors Python normalize).
  function match(raw) {
    if (!raw) return null;
    const s = String(raw).trim().replace(/_/g, '-').split('.')[0].split('@')[0].toLowerCase();
    if (!s || s === 'c' || s === 'posix') return null;
    const parts = s.split('-');
    for (let i = parts.length; i > 0; i--) {
      const cand = parts.slice(0, i).join('-');
      const hit = NF.locales.find(l => l.code.toLowerCase() === cand);
      if (hit) return hit.code;
    }
    if (parts[0] === 'zh' && !parts.some(p => ['hant', 'tw', 'hk', 'mo'].includes(p))) {
      const hit = NF.locales.find(l => l.code.toLowerCase().startsWith('zh'));
      if (hit) return hit.code;
    }
    return null;
  }
  NF.normalize = raw => match(raw) || 'en';

  function stored() { try { return global.localStorage.getItem(LANG_KEY); } catch (e) { return null; } }
  function detect() {
    const url = new URLSearchParams(global.location.search).get('lang');
    const nav = navigator.languages || [navigator.language || 'en'];
    return match(url) || match(stored()) || nav.map(match).find(Boolean) || 'en';
  }

  async function load(code) {
    const enc = encodeURIComponent(code);
    try {
      const r = await fetch(`/v1/i18n/${enc}`);
      if (r.ok) {
        const d = await r.json();
        // The public bundle carries the installed-pack list: boot resolution must
        // run against real packs, not the pre-capabilities default ([en] only).
        if (Array.isArray(d.locales) && d.locales.length) NF.locales = d.locales;
        NF.messages = d.messages || {};
        NF.lang = d.locale || code;
        if (NF.lang === 'en') NF.fallback = d.messages || {};
      }
    } catch (e) { /* offline / pre-auth: keep current messages */ }
    if (!Object.keys(NF.fallback).length) {
      try {
        const r = await fetch(`/v1/i18n/en`);
        if (r.ok) NF.fallback = (await r.json()).messages || {};
      } catch (e) { /* keep empty fallback */ }
    }
  }

  NF.applyDom = function (root) {
    const scope = root || document;
    scope.querySelectorAll('[data-i18n]').forEach(el => {
      el.textContent = NF.t(el.getAttribute('data-i18n'));
    });
    scope.querySelectorAll('[data-i18n-title]').forEach(el => {
      const txt = NF.t(el.getAttribute('data-i18n-title'));
      el.setAttribute('title', txt);
      el.setAttribute('aria-label', txt);
    });
    scope.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
      el.setAttribute('placeholder', NF.t(el.getAttribute('data-i18n-placeholder')));
    });
  };

  NF.setLocales = function (locales) {
    if (Array.isArray(locales) && locales.length) NF.locales = locales;
  };

  NF.setLang = async function (code) {
    const next = NF.normalize(code);
    try { global.localStorage.setItem(LANG_KEY, next); } catch (e) { /* private mode */ }
    await load(next);
    document.documentElement.lang = NF.lang;
    NF.applyDom();
    document.dispatchEvent(new CustomEvent('lfdtd:langchange', { detail: { lang: NF.lang } }));
  };

  NF.init = async function () {
    // Public bootstrap: fetch the en bundle first (no auth needed) to learn the
    // installed packs + fallback, THEN resolve the priority chain. An unsupported
    // candidate (e.g. ?lang=fr) falls through to the saved choice / browser lang.
    await load('en');
    const code = detect();
    if (code !== NF.lang) await load(code);
    document.documentElement.lang = NF.lang;
    NF.applyDom();
    return NF.lang;
  };
})(window);
