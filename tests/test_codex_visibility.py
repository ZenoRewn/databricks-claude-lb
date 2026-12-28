"""运维控制 Codex 选择器里能看到哪些模型。Author: Zeno Ren.

Codex App 只能选 `/models` 的 `models` 数组里显式列出的条目，而那份数组原先只由
种子决定 —— 种子外的可路由模型（grok-4.7、mai-code-1.1-flash……）在 Codex 里
永远选不到，种子内的也没法隐藏。这里加的是一层运维意图：

- 种子内的模型可以**隐藏**（只做减法，元数据仍是真的）；
- 种子外的模型可以**以某个种子条目为模板显示**（元数据是推断的，必须显式选模板）；
- 「为什么不在 Codex 里」是闭集原因，与 `build()` 是同一份判断。
"""
import asyncio
import io
import tempfile
import unittest
from unittest.mock import patch

from starlette.testclient import TestClient

import codex_catalog
import key_policy
import main

R = main.RESPONSES_ENTRY_POINT
C = main.CHAT_ENTRY_POINT
KEY = 'lb-admin-key-0123456789'


def slugs(entries):
    return [e['slug'] for e in entries]


class RuleParsingTests(unittest.TestCase):
    def test_hiding_a_seeded_model(self):
        self.assertEqual(codex_catalog.parse_visibility({'gpt-6.1-sol': {'shown': False}}),
                         {'gpt-6.1-sol': {'shown': False, 'template': None}})

    def test_showing_an_unseeded_model_needs_a_template(self):
        with self.assertRaisesRegex(ValueError, 'template'):
            codex_catalog.parse_visibility({'grok-4.7': {'shown': True}})
        self.assertEqual(codex_catalog.parse_visibility(
            {'grok-4.7': {'shown': True, 'template': 'gpt-6.2-sol'}}),
            {'grok-4.7': {'shown': True, 'template': 'gpt-6.2-sol'}})

    def test_template_must_be_a_seed_entry(self):
        with self.assertRaisesRegex(ValueError, 'template'):
            codex_catalog.parse_visibility({'grok-4.7': {'shown': True, 'template': 'grok-4.6'}})

    def test_a_seeded_model_cannot_take_a_template(self):
        # 它有真实元数据，套模板只会把真的换成推断的。
        with self.assertRaisesRegex(ValueError, 'seed'):
            codex_catalog.parse_visibility({'gpt-6.1-sol': {'shown': True, 'template': 'gpt-6.2-sol'}})

    def test_claude_is_rejected_in_every_spelling(self):
        for model in ('claude-opus-5.5', 'databricks-claude-opus-5-5', 'claude-opus-5-5'):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, 'Claude'):
                codex_catalog.parse_visibility({model: {'shown': True, 'template': 'gpt-6.2-sol'}})

    def test_shape_errors_are_rejected(self):
        for bad in ([], {'': {'shown': True}}, {'gpt-6.1-sol': {'shown': 'no'}},
                    {'gpt-6.1-sol': {'shown': False, 'extra': 1}}, {'gpt-6.1-sol': True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                codex_catalog.parse_visibility(bad)

    def test_absent_section_is_empty(self):
        self.assertEqual(codex_catalog.parse_visibility(None), {})


class BuildTests(unittest.TestCase):
    ROUTABLE = {'gpt-6.1-sol': (R,), 'gpt-6.2-sol': (R,), 'grok-4.7': (R,),
                'gpt-4o': (C,), 'kimi-k3': ()}

    def test_no_rules_keeps_todays_behaviour(self):
        self.assertEqual(slugs(codex_catalog.build(self.ROUTABLE, None)),
                         slugs(codex_catalog.build(set(self.ROUTABLE), None)))
        self.assertEqual(sorted(slugs(codex_catalog.build(self.ROUTABLE, None))),
                         ['gpt-6.1-sol', 'gpt-6.2-sol'])

    def test_a_hidden_seeded_model_drops_out(self):
        rules = codex_catalog.parse_visibility({'gpt-6.1-sol': {'shown': False}})
        self.assertEqual(slugs(codex_catalog.build(self.ROUTABLE, None, rules)), ['gpt-6.2-sol'])

    def test_a_templated_model_appears_with_its_own_slug(self):
        rules = codex_catalog.parse_visibility({'grok-4.7': {'shown': True, 'template': 'gpt-6.2-sol'}})
        entries = {e['slug']: e for e in codex_catalog.build(self.ROUTABLE, None, rules)}
        self.assertIn('grok-4.7', entries)
        entry = entries['grok-4.7']
        self.assertEqual(entry['display_name'], 'grok-4.7')
        self.assertIn('gpt-6.2-sol', entry['description'])
        # 覆盖规则同样适用；模板本身不被就地修改
        self.assertIs(entry['prefer_websockets'], False)
        self.assertEqual(codex_catalog._seed()['gpt-6.2-sol']['slug'], 'gpt-6.2-sol')
        # 推断条目的字段集合与种子一致 —— 不发明 Codex 不认识的键
        self.assertEqual(set(entry), set(codex_catalog._seed()['gpt-6.2-sol']))

    def test_rules_cannot_add_what_the_gateway_cannot_route(self):
        rules = codex_catalog.parse_visibility({'mai-code-1.1-flash': {'shown': True, 'template': 'gpt-6.2-sol'}})
        self.assertNotIn('mai-code-1.1-flash', slugs(codex_catalog.build(self.ROUTABLE, None, rules)))

    def test_image_and_decision_models_are_not_called_chat(self):
        routable = {'gpt-image-2.5-flare': ('/v1/images/generations', '/v1/images/edits'),
                    'MAI-Decision-1.1': ('/v1/decision',)}
        for model in routable:
            self.assertEqual(codex_catalog.exclusion_reason(model, routable, None, {}), 'no_responses_entry')

    def test_a_no_responses_entry_model_never_enters_even_with_a_template(self):
        rules = codex_catalog.parse_visibility({'gpt-4o': {'shown': True, 'template': 'gpt-6.2-sol'}})
        self.assertNotIn('gpt-4o', slugs(codex_catalog.build(self.ROUTABLE, None, rules)))

    def test_a_templated_model_inherits_the_templates_minimum_version(self):
        rules = codex_catalog.parse_visibility({'grok-4.7': {'shown': True, 'template': 'gpt-6.2-sol'}})
        self.assertNotIn('grok-4.7', slugs(codex_catalog.build(self.ROUTABLE, '0.150.0', rules)))


class ReasonTests(unittest.TestCase):
    ROUTABLE = BuildTests.ROUTABLE

    def reason(self, model, rules=None, version=None):
        return codex_catalog.exclusion_reason(model, self.ROUTABLE, version, rules or {})

    def test_every_reason_is_in_the_closed_set(self):
        rules = codex_catalog.parse_visibility({'gpt-6.1-sol': {'shown': False}})
        cases = {
            'gpt-6.2-sol': None,
            'gpt-6.1-sol': 'hidden_by_operator',
            'grok-4.7': 'not_in_seed',
            'gpt-4o': 'no_responses_entry',
            'mai-code-1.1-flash': 'not_routable',
            'claude-opus-5.5': 'claude_excluded',
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                got = codex_catalog.exclusion_reason(model, self.ROUTABLE, None, rules)
                self.assertEqual(got, expected)
                self.assertTrue(got is None or got in codex_catalog.EXCLUSION_REASONS)
        self.assertEqual(self.reason('gpt-6.2-sol', version='0.150.0'), 'client_version_too_low')

    def test_build_and_reason_agree(self):
        rules = codex_catalog.parse_visibility({
            'gpt-6.1-sol': {'shown': False},
            'grok-4.7': {'shown': True, 'template': 'gpt-6.2-sol'},
            'gpt-4o': {'shown': True, 'template': 'gpt-6.2-sol'}})
        universe = set(self.ROUTABLE) | set(codex_catalog._seed()) | set(rules)
        for version in (None, '0.150.0', '0.176.0'):
            built = set(slugs(codex_catalog.build(self.ROUTABLE, version, rules)))
            derived = {m for m in universe
                       if codex_catalog.exclusion_reason(m, self.ROUTABLE, version, rules) is None}
            self.assertEqual(built, derived, version)


class StoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_overlay_wins_and_clearing_falls_back_to_the_baseline(self):
        baseline = codex_catalog.parse_visibility({'gpt-6.1-sol': {'shown': False}})
        store = key_policy.KeyPolicyStore(None, codex_baseline=baseline)
        await store.start()
        self.assertEqual(store.codex_visibility_resolution('gpt-6.1-sol'),
                         ({'shown': False, 'template': None}, 'config'))
        await store.set_codex_visibility('gpt-6.1-sol', shown=True)
        self.assertEqual(store.codex_visibility()['gpt-6.1-sol']['shown'], True)
        self.assertEqual(store.codex_visibility_resolution('gpt-6.1-sol')[1], 'overlay')
        await store.clear_codex_visibility('gpt-6.1-sol')
        self.assertEqual(store.codex_visibility_resolution('gpt-6.1-sol')[1], 'config')
        self.assertEqual(store.codex_visibility_resolution('gpt-6.2-sol'), (None, None))

    async def test_invalid_write_is_rejected_before_storage(self):
        store = key_policy.KeyPolicyStore(None)
        await store.start()
        with self.assertRaises(ValueError):
            await store.set_codex_visibility('grok-4.7', shown=True)
        self.assertEqual(store.codex_visibility(), {})

    async def test_unavailable_store_serves_the_baseline_only(self):
        baseline = codex_catalog.parse_visibility({'gpt-6.1-sol': {'shown': False}})
        store = key_policy.KeyPolicyStore(None, codex_baseline=baseline)
        store._codex_visibility = {'gpt-6.2-sol': {'shown': False, 'template': None}}
        # 从未加载成功：overlay 不可信，只剩基线
        self.assertEqual(store.codex_visibility(), baseline)

    async def test_status_counts_this_layer(self):
        store = key_policy.KeyPolicyStore(None)
        await store.start()
        await store.set_codex_visibility('gpt-6.1-sol', shown=False)
        self.assertEqual(store.status()['codex_visibility'], 1)

    async def test_the_json_backend_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = key_policy.KeyPolicyStore({'type': 'json', 'path': tmp})
            await store.start()
            await store.set_codex_visibility('grok-4.7', shown=True, template='gpt-6.2-sol')
            reopened = key_policy.KeyPolicyStore({'type': 'json', 'path': tmp})
            await reopened.start()
            self.assertEqual(reopened.codex_visibility(),
                             {'grok-4.7': {'shown': True, 'template': 'gpt-6.2-sol'}})
            await reopened.clear_codex_visibility('grok-4.7')
            again = key_policy.KeyPolicyStore({'type': 'json', 'path': tmp})
            await again.start()
            self.assertEqual(again.codex_visibility(), {})


class ConfigBaselineTests(unittest.TestCase):
    ADB = ('endpoints:\n'
           '  - name: synthetic-adb\n'
           '    api_base: https://fixture.invalid\n'
           '    token: inline-token\n')

    def setUp(self):
        for attr, value in (('MODEL_ROUTING_BASELINE', {}), ('CODEX_VISIBILITY_BASELINE', {})):
            p = patch.object(main, attr, value)
            p.start()
            self.addCleanup(p.stop)

    def _load(self, extra):
        with patch('builtins.open', return_value=io.StringIO(self.ADB + extra)):
            return main.load_config('synthetic.yaml')

    def test_the_section_is_parsed(self):
        self._load('codex_models:\n  gpt-6.1-sol: {shown: false}\n')
        self.assertEqual(main.CODEX_VISIBILITY_BASELINE,
                         {'gpt-6.1-sol': {'shown': False, 'template': None}})

    def test_a_bad_section_refuses_to_start(self):
        with self.assertRaises(ValueError):
            self._load('codex_models:\n  grok-4.7: {shown: true}\n')


class _Stub:
    api_key = KEY

    def verify_api_key(self, key):
        return bool(key) and key == self.api_key


class AdminEndpointTests(unittest.TestCase):
    def setUp(self):
        main.API_KEY_TO_TENANT.clear()
        main.API_KEY_TO_TENANT[KEY] = 'default'
        self.addCleanup(main.API_KEY_TO_TENANT.clear)
        p = patch.object(main, 'proxy', _Stub())
        p.start()
        self.addCleanup(p.stop)
        self.store = key_policy.KeyPolicyStore(None)
        asyncio.run(self.store.start())
        p = patch.object(main, 'key_policy_store', self.store)
        p.start()
        self.addCleanup(p.stop)
        catalog = {'gpt-6.1-sol': (R,), 'gpt-6.2-sol': (R,), 'grok-4.7': (R,), 'gpt-4o': (C,)}
        p = patch.object(main, '_collect_model_catalog', lambda *a, **k: dict(catalog))
        p.start()
        self.addCleanup(p.stop)
        self.client = TestClient(main.app, raise_server_exceptions=False)
        self.h = {'x-api-key': KEY}

    def rows(self, **params):
        r = self.client.get('/admin/codex-models', headers=self.h, params=params)
        self.assertEqual(r.status_code, 200, r.text)
        return {row['model']: row for row in r.json()['models']}, r.json()

    def test_requires_auth(self):
        self.assertEqual(self.client.get('/admin/codex-models').status_code, 401)
        self.assertEqual(self.client.put('/admin/codex-models/gpt-6.1-sol', json={'shown': False}).status_code, 401)

    def test_listing_explains_every_row(self):
        rows, body = self.rows()
        self.assertIsNone(rows['gpt-6.1-sol']['reason'])
        self.assertTrue(rows['gpt-6.1-sol']['in_seed'])
        self.assertEqual(rows['grok-4.7']['reason'], 'not_in_seed')
        self.assertEqual(rows['gpt-4o']['reason'], 'no_responses_entry')
        self.assertIn('gpt-6.2-sol', body['templates'])
        self.assertEqual(set(body['reasons']), set(codex_catalog.EXCLUSION_REASONS))

    def test_hide_then_show_then_reset(self):
        r = self.client.put('/admin/codex-models/gpt-6.1-sol', headers=self.h, json={'shown': False})
        self.assertEqual(r.status_code, 200, r.text)
        rows, _ = self.rows()
        self.assertEqual(rows['gpt-6.1-sol']['reason'], 'hidden_by_operator')
        self.assertEqual(rows['gpt-6.1-sol']['source'], 'overlay')
        payload = main._build_openai_models_payload(client_version='0.176.0')
        self.assertNotIn('gpt-6.1-sol', slugs(payload['models']))
        self.assertEqual(self.client.delete('/admin/codex-models/gpt-6.1-sol', headers=self.h).status_code, 200)
        rows, _ = self.rows()
        self.assertIsNone(rows['gpt-6.1-sol']['reason'])
        self.assertIsNone(rows['gpt-6.1-sol']['source'])

    def test_templated_model_reaches_the_codex_catalog(self):
        r = self.client.put('/admin/codex-models/grok-4.7', headers=self.h,
                            json={'shown': True, 'template': 'gpt-6.2-sol'})
        self.assertEqual(r.status_code, 200, r.text)
        rows, _ = self.rows()
        self.assertIsNone(rows['grok-4.7']['reason'])
        self.assertTrue(rows['grok-4.7']['inferred_metadata'])
        payload = main._build_openai_models_payload(client_version='0.176.0')
        self.assertIn('grok-4.7', slugs(payload['models']))

    def test_invalid_rules_are_400_and_change_nothing(self):
        for model, body in (('grok-4.7', {'shown': True}),
                            ('grok-4.7', {'shown': True, 'template': 'nope'}),
                            ('claude-opus-5.5', {'shown': True, 'template': 'gpt-6.2-sol'}),
                            ('gpt-6.1-sol', {}),
                            # 2026-12-18 线上：gemini-4-neon（当时仅 chat）的这条规则曾以 200 落库，
                            # 却永远不会生效。gemini 现在有桥了，用同样仅 chat 的 gpt-4o 钉住这条。
                            ('gpt-4o', {'shown': True, 'template': 'gpt-6.2-sol'})):
            with self.subTest(model=model, body=body):
                r = self.client.put('/admin/codex-models/' + model, headers=self.h, json=body)
                self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(self.store.codex_visibility(), {})

    def test_client_version_is_honoured_in_the_listing(self):
        rows, _ = self.rows(client_version='0.150.0')
        self.assertEqual(rows['gpt-6.2-sol']['reason'], 'client_version_too_low')

    def test_no_store_is_503(self):
        with patch.object(main, 'key_policy_store', None):
            r = self.client.put('/admin/codex-models/gpt-6.1-sol', headers=self.h, json={'shown': False})
        self.assertEqual(r.status_code, 503)


if __name__ == '__main__':
    unittest.main()
