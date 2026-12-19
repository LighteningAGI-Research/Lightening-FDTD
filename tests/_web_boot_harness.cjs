/* Executable boot-resolution harness for web/static/i18n.js (run under Node).
 * Usage: node _web_boot_harness.cjs <i18n.js> <scenario.json> <catalogs.json>
 * Stubs the browser globals, serves the real locale catalogs through a fake
 * fetch that mirrors the server's normalization, runs NF.init() and prints
 * {lang, fetched} so tests can assert the boot priority chain end-to-end.
 */
'use strict';
const fs = require('fs');
const [, , i18nPath, scenarioJson, catalogsPath] = process.argv;
const scenario = JSON.parse(scenarioJson);
const catalogs = JSON.parse(fs.readFileSync(catalogsPath, 'utf8'));
const fetched = [];

function stub(name, value) {
  Object.defineProperty(global, name, { value, configurable: true, writable: true });
}
stub('window', global);
stub('localStorage', {
  getItem: () => (scenario.saved === undefined ? null : scenario.saved),
  setItem: () => {},
});
stub('location', { search: scenario.url || '' });
stub('navigator', { languages: scenario.nav || ['en'], language: (scenario.nav || ['en'])[0] });
stub('document', {
  documentElement: {},
  querySelectorAll: () => [],
  dispatchEvent: () => {},
});
stub('CustomEvent', class {
  constructor(type, opts) { this.type = type; this.detail = opts && opts.detail; }
});
stub('fetch', async (url) => {
  fetched.push(url);
  const m = url.match(/\/v1\/i18n\/(.+)$/);
  if (!m) return { ok: false, json: async () => ({}) };
  const raw = decodeURIComponent(m[1]).toLowerCase().replace(/_/g, '-').split('.')[0];
  let resolved = 'en';
  const exact = catalogs.locales.find((l) => l.code.toLowerCase() === raw);
  if (exact) resolved = exact.code;
  else if (raw.split('-')[0] === 'zh' && !['hant', 'tw', 'hk', 'mo'].some((p) => raw.split('-').includes(p))) {
    const zh = catalogs.locales.find((l) => l.code.toLowerCase().startsWith('zh'));
    if (zh) resolved = zh.code;
  }
  return {
    ok: true,
    json: async () => ({
      locale: resolved,
      fallback: 'en',
      messages: catalogs[resolved] || catalogs.en,
      locales: catalogs.locales,
    }),
  };
});

eval(fs.readFileSync(i18nPath, 'utf8'));
global.NF.init().then((lang) => {
  process.stdout.write(JSON.stringify({ lang, fetched }));
});