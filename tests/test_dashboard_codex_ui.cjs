// Codex 模型可见性子页：离线 DOM/HTTP 夹具。Author: Zeno Ren.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../dashboard.html'), 'utf8');
const POLICY = {state: 'loaded', backend: 'mysql', tenants: 1};
function section(from, to) {
  assert.ok(html.includes(from) && html.includes(to), `Missing script section ${from}`);
  return html.slice(html.indexOf(from), html.indexOf(to));
}
const row = (model, overrides = {}) => ({model, reason: null, in_seed: true, routable: true,
  entry_points: ['/v1/responses'], rule: null, source: null, inferred_metadata: false, ...overrides});
const PAYLOAD = {
  models: [
    row('gpt-6.2-sol'),
    row('gpt-6.1-sol', {reason: 'hidden_by_operator', rule: {shown: false, template: null}, source: 'overlay'}),
    row('grok-4.7', {reason: 'not_in_seed', in_seed: false}),
    row('mai-code-1.1-flash', {reason: null, in_seed: false, inferred_metadata: true,
      rule: {shown: true, template: 'gpt-6.2-sol'}, source: 'config'}),
    row('gemini-4-neon', {reason: 'no_responses_entry', in_seed: false, entry_points: ['/v1/chat/completions']}),
    row('gpt-6-luna', {reason: 'not_routable', routable: false, entry_points: []}),
    row('<img onerror=bad>', {reason: 'not_in_seed', in_seed: false}),
  ],
  templates: ['gpt-6.1-sol', 'gpt-6.2-sol'],
  reasons: ['claude_excluded', 'not_routable', 'no_responses_entry', 'not_in_seed',
            'hidden_by_operator', 'client_version_too_low'],
  client_version: null, policy: POLICY,
};

const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, {id, textContent: '', innerHTML: '', value: '', hidden: false,
    dataset: {}, classList: {add() {}, remove() {}, toggle() {}}, setAttribute(k, v) {this[k] = v;},
    removeAttribute(k) {delete this[k];}, addEventListener() {}, focus() {}, scrollIntoView() {},
    querySelector() {return null;}, querySelectorAll() {return [];}});
  return elements.get(id);
}
let nodes = [];
const requests = [];
let respond = () => undefined;
const context = {URL, AbortController, setTimeout, clearTimeout, console,
  historyLoaded: false, loadHistory: async () => {}, confirm: () => true,
  alert: () => {throw Error('Use inline feedback');},
  document: {getElementById: element,
    querySelectorAll(selector) {return nodes.filter(n => selector.includes(n.selector));},
    querySelector(selector) {return this.querySelectorAll(selector)[0] || null;}}};
const ok = body => ({ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(body))});
context.fetch = async (url, options = {}) => {
  const method = (options.method || 'GET').toUpperCase();
  requests.push({url, method, options});
  const custom = respond(url, method, options);
  if (custom !== undefined) return custom;
  if (url === '/admin/codex-models') return ok(PAYLOAD);
  if (url.startsWith('/admin/codex-models/')) return ok({...row(decodeURIComponent(url.split('/').pop())), policy: POLICY});
  return {ok: false, status: 404, json: async () => ({detail: {error: {code: 'no_fixture'}}})};
};
vm.createContext(context);
vm.runInContext(section('// ---------- Formatters', '// ---------- Number Ticker')
  + section('// ---------- Release identity', '// ---------- Refresh ----------'), context);
vm.runInContext('panelSession = {authenticated:true, expiresAt:Date.now()+1800000, '
  + 'passwordConfigured:true,passwordSource:"env"}', context);

(async () => {
  // ---- 结构：一个子 Tab、一个容器、一条反馈、一次解锁即读取 ----
  assert.match(html, /id="sub-nav-codex"[^>]*data-subtab="codex"/, 'the Codex sub-tab must exist');
  assert.match(html, /id="sub-codex"[^>]*role="tabpanel"/);
  assert.match(html, /id="codexContent"/);
  assert.match(html, /id="codexFeedback"/, 'feedback lives inside its own section');
  assert.match(html, /const SUBTABS = \[[^\]]*'codex'/, 'switchSubtab must know the new tab');
  assert.match(html, /url: '\/admin\/codex-models'/, 'unlocking must read this section like the others');
  assert.match(html, /推断/, 'the inferred-metadata caveat must be stated on the page');

  context.renderPolicyState({state: 'loaded', backend: 'mysql', codex_visibility: 2});
  assert.match(element('keysPolicyState').innerHTML, /Codex 可见性 2/, 'stored rule count must be visible');

  // ---- 渲染：每一行都说清在不在、为什么 ----
  context.renderCodexModels(PAYLOAD);
  const table = element('codexContent').innerHTML;
  for (const model of ['gpt-6.2-sol', 'gpt-6.1-sol', 'grok-4.7', 'mai-code-1.1-flash', 'gemini-4-neon']) {
    assert.match(table, new RegExp(model.replace(/\./g, '\\.')), model + ' must be listed');
  }
  assert.doesNotMatch(table, /<img onerror/, 'model names must be escaped');
  assert.match(table, /运维隐藏/, 'hidden_by_operator has a human wording');
  assert.match(table, /无 Responses 入口/, 'no_responses_entry has a human wording');
  assert.doesNotMatch(table, /仅 Chat/, 'image/decision models are not chat models');
  assert.match(table, /网关当前不可路由/, 'not_routable has a human wording');
  assert.match(table, /元数据推断自 gpt-6\.2-sol/, 'a templated row names its template');
  assert.match(table, /ConfigMap/, 'a config-sourced rule must say where it lives');
  // 不能显示的行没有开关：给一个按了也没用的按钮比没有更糟。
  assert.doesNotMatch(table, /data-codex-show="gemini-4-neon"/);
  assert.doesNotMatch(table, /data-codex-show="gpt-6-luna"/);
  assert.match(table, /data-codex-hide="gpt-6\.2-sol"/);
  assert.match(table, /data-codex-show="gpt-6\.1-sol"/);
  assert.match(table, /data-codex-template="grok-4\.7"/, 'a not-in-seed row offers a template picker');
  assert.match(table, /<option value="gpt-6\.2-sol"/);
  assert.match(table, /data-codex-reset="gpt-6\.1-sol"/, 'an overlay rule can be cleared');
  assert.doesNotMatch(table, /data-codex-reset="mai-code-1\.1-flash"/,
    'a ConfigMap rule cannot be cleared from the page — there is no row to delete');

  // ---- 写入：隐藏 ----
  requests.length = 0;
  await context.saveCodexVisibility('gpt-6.2-sol', {shown: false});
  const put = requests.find(r => r.method === 'PUT');
  assert.equal(put.url, '/admin/codex-models/gpt-6.2-sol');
  assert.deepEqual(JSON.parse(put.options.body), {shown: false});
  assert.ok(requests.some(r => r.url === '/admin/codex-models' && r.method === 'GET'),
    'a write re-reads the list so every reason stays server-derived');
  assert.match(element('codexFeedback').textContent, /已隐藏/);

  // ---- 写入：种子外模型必须先选模板，本地拦下 ----
  requests.length = 0;
  nodes = [{selector: '[data-codex-template]', dataset: {codexTemplate: 'grok-4.7'}, value: ''}];
  await context.showWithTemplate('grok-4.7');
  assert.equal(requests.length, 0, 'showing without a template must not reach the server');
  assert.match(element('codexFeedback').textContent, /模板/);
  nodes = [{selector: '[data-codex-template]', dataset: {codexTemplate: 'grok-4.7'}, value: 'gpt-6.2-sol'}];
  await context.showWithTemplate('grok-4.7');
  assert.deepEqual(JSON.parse(requests.find(r => r.method === 'PUT').options.body),
    {shown: true, template: 'gpt-6.2-sol'});
  nodes = [];

  // ---- 写入失败如实报告 ----
  respond = (url, method) => method === 'PUT'
    ? {ok: false, status: 400, json: async () => ({detail: {error: {code: 'invalid_codex_visibility',
        message: 'grok-4.7: template must be one of the seed slugs'}}})} : undefined;
  await context.saveCodexVisibility('grok-4.7', {shown: true, template: 'nope'});
  assert.match(element('codexFeedback').textContent, /template must be one of the seed slugs/);
  assert.doesNotMatch(element('codexFeedback').textContent, /已显示/);
  respond = () => undefined;

  // ---- 清除 overlay ----
  requests.length = 0;
  await context.resetCodexVisibility('gpt-6.1-sol');
  assert.equal(requests[0].method, 'DELETE');
  assert.equal(requests[0].url, '/admin/codex-models/gpt-6.1-sol');

  console.log('Codex visibility UI: tab wiring, per-row reasons, template guard, honest failures passed.');
})().catch(error => {console.error(error); process.exitCode = 1;});
