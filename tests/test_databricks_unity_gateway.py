"""Claude 5.6 on Databricks: served only through Unity Gateway. Author: Zeno Ren.

Probed 2026-12-28 from the production pod, all nine workspaces: the classic
`serving-endpoints` path answers 403 «available only via Unity Gateway», while
`/ai-gateway/anthropic/v1/messages` with `system.ai.claude-{opus,sonnet}-5-6`
answers 200 on eight and 404 on eastus. So the route is per model *and* the
availability is per workspace, declared by `unity_gateway_models`.
"""
import json
import os
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import httpx
from fastapi import HTTPException

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main

OPUS = 'databricks-claude-opus-5-6'
BASE = 'https://w.invalid/serving-endpoints'


def endpoint(name='w', **kwargs):
    return main.WorkspaceEndpoint(name, BASE, 'dapi1', **kwargs)


def load(endpoint_yaml):
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
        f.write('endpoints:\n' + textwrap.indent(textwrap.dedent(endpoint_yaml), '  '))
    try:
        return main.load_config(f.name)[0].load_balancer.endpoints[0]
    finally:
        os.unlink(f.name)


class ConfigTests(unittest.TestCase):
    ROW = '- name: w\n  api_base: https://w.invalid/serving-endpoints\n  token: dapi1\n'

    def test_declared_models_are_loaded(self):
        self.assertEqual(load(self.ROW + f'  unity_gateway_models: [{OPUS}]\n').unity_gateway_models, [OPUS])

    def test_default_is_empty(self):
        self.assertEqual(load(self.ROW).unity_gateway_models, [])

    def test_a_name_that_could_never_match_refuses_to_start(self):
        for bad in ('[claude-opus-5.6]', '[system.ai.claude-opus-5-6]', OPUS):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load(self.ROW + f'  unity_gateway_models: {bad}\n')


class CandidateTests(unittest.TestCase):
    def test_gateway_only_model_needs_a_declaration(self):
        self.assertFalse(main.endpoint_permits_model(endpoint(), OPUS))
        self.assertTrue(main.endpoint_permits_model(endpoint(unity_gateway_models=[OPUS]), OPUS))

    def test_other_models_keep_the_wildcard(self):
        self.assertTrue(main.endpoint_permits_model(endpoint(), 'databricks-claude-opus-5-5'))
        self.assertTrue(main.endpoint_permits_model(
            endpoint(unity_gateway_models=[OPUS]), 'databricks-claude-opus-5-5'))

    def test_the_diagnostic_counts_what_the_runtime_would_select(self):
        eps = [endpoint('a', unity_gateway_models=[OPUS]), endpoint('eastus')]
        pool = main.ClaudeProxy(main.LoadBalancer(eps), 'k')
        with patch.object(main, 'proxy', pool):
            view = {p['provider']: p for p in main._messages_path_views('claude-opus-5.6')}['databricks']
        self.assertEqual((view['endpoints_total'], view['endpoints_serving_model']), (2, 1))

    def test_catalog_lists_it_only_when_declared(self):
        declared = main.ClaudeProxy(main.LoadBalancer([endpoint(unity_gateway_models=[OPUS])]), 'k')
        bare = main.ClaudeProxy(main.LoadBalancer([endpoint()]), 'k')
        self.assertEqual(main._collect_model_catalog(databricks=declared)[OPUS], (main.MESSAGES_ENTRY_POINT,))
        self.assertNotIn(OPUS, main._collect_model_catalog(databricks=bare))


class WireTests(unittest.IsolatedAsyncioTestCase):
    async def send(self, model, stream=False, **ep):
        seen = []

        def handler(request):
            seen.append((str(request.url), json.loads(request.content)))
            if stream:
                return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=(
                    b'event: message_start\ndata: {"type":"message_start","message":{"id":"m","type":"message",'
                    b'"role":"assistant","content":[],"usage":{"input_tokens":3,"output_tokens":1}}}\n\n'
                    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                    b'"usage":{"output_tokens":1}}\n\n'
                    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'))
            return httpx.Response(200, json={
                'id': 'm', 'type': 'message', 'role': 'assistant', 'stop_reason': 'end_turn',
                'content': [{'type': 'text', 'text': 'OK'}], 'usage': {'input_tokens': 3, 'output_tokens': 1}})
        target = endpoint(**ep)
        pool = main.ClaudeProxy(main.LoadBalancer([target]), 'k')
        await pool.client.aclose()
        pool.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        body = {'model': model, 'max_tokens': 16, 'output_config': {'effort': 'high'},
                'messages': [{'role': 'user', 'content': 'hi'}]}
        with patch.object(main, 'usage_store', None):
            response = await pool.proxy_request(body, stream=stream)
            if stream:
                async for _ in response.body_iterator:
                    pass
        await pool.close()
        return seen, target

    async def test_gateway_url_and_model_name_json_and_stream(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                seen, target = await self.send(OPUS, stream, unity_gateway_models=[OPUS])
                self.assertEqual(len(seen), 1)
                url, body = seen[0]
                self.assertEqual(url, 'https://w.invalid/ai-gateway/anthropic/v1/messages')
                self.assertEqual(body['model'], 'system.ai.claude-opus-5-6')
                self.assertEqual(body['output_config'], {'effort': 'high'})
                # Accounting keeps the Databricks identity, which is what pricing reads.
                self.assertEqual(list(target.model_stats), [OPUS])

    async def test_other_models_stay_on_serving_endpoints(self):
        seen, _ = await self.send('databricks-claude-opus-5-5', unity_gateway_models=[OPUS])
        self.assertEqual(seen[0][0], BASE + '/anthropic/v1/messages')
        self.assertEqual(seen[0][1]['model'], 'databricks-claude-opus-5-5')


class ResponseModelTests(unittest.IsolatedAsyncioTestCase):
    """Classic `serving-endpoints` reports `databricks-claude-*`; Unity Gateway
    reports `system.ai.claude-*` (both probed 2026-12-28). The caller sees one name."""
    DELTA = (b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":'
             b'{"type":"text_delta","text":"\\"system.ai.claude-opus-5-6\\" message_start"}}\n\n')

    async def send(self, model, reported, stream):
        def handler(request):
            if stream:
                return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=(
                    b'event: message_start\ndata: {"message":{"id":"m","model": "' + reported.encode() +
                    b'","type":"message","role":"assistant","content":[],"usage":{"input_tokens":3,'
                    b'"output_tokens":1}},"type":"message_start"}\n\n' + self.DELTA +
                    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                    b'"usage":{"output_tokens":1}}\n\n'
                    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'))
            return httpx.Response(200, json={
                'id': 'm', 'type': 'message', 'role': 'assistant', 'model': reported, 'stop_reason': 'end_turn',
                'content': [{'type': 'text', 'text': 'system.ai.claude-opus-5-6'}],
                'usage': {'input_tokens': 3, 'output_tokens': 1}})
        pool = main.ClaudeProxy(main.LoadBalancer([endpoint(unity_gateway_models=[OPUS])]), 'k')
        await pool.client.aclose()
        pool.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        body = {'model': model, 'max_tokens': 16, 'messages': [{'role': 'user', 'content': 'hi'}]}
        with patch.object(main, 'usage_store', None):
            response = await pool.proxy_request(body, stream=stream)
            raw = b''.join([c async for c in response.body_iterator]) if stream else response.body
        await pool.close()
        return raw

    async def test_json_names_the_model_like_the_classic_path_and_keeps_content(self):
        got = json.loads(await self.send(OPUS, 'system.ai.claude-opus-5-6', False))
        self.assertEqual(got['model'], OPUS)
        self.assertEqual(got['content'][0]['text'], 'system.ai.claude-opus-5-6')

    async def test_stream_rewrites_only_message_start(self):
        raw = await self.send(OPUS, 'system.ai.claude-opus-5-6', True)
        self.assertIn(b'"model": "databricks-claude-opus-5-6"', raw)
        self.assertIn(self.DELTA, raw)

    async def test_an_unexpected_name_is_passed_through(self):
        """Only the exact name we substituted is ours to undo."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertIn(b'system.ai.other', await self.send(OPUS, 'system.ai.other', stream))

    async def test_classic_path_is_untouched(self):
        raw = await self.send('databricks-claude-opus-5-5', 'system.ai.claude-opus-5-6', True)
        self.assertIn(b'"model": "system.ai.claude-opus-5-6"', raw)


class PricingTests(unittest.TestCase):
    def test_5_6_does_not_fall_through_to_the_opus_5_rate(self):
        self.assertEqual(main.get_model_pricing(OPUS), main.MODEL_PRICING['opus-5-5'])
        self.assertEqual(main.get_model_pricing('databricks-claude-sonnet-5-6'), main.MODEL_PRICING['sonnet-5-5'])


class FailoverTests(unittest.IsolatedAsyncioTestCase):
    async def test_an_open_circuit_hands_over_to_the_next_provider(self):
        """The real `LoadBalancer.unavailable()`, not a hand-written code: the
        allow-list named `lb_unavailable`, which nothing on this path raises."""
        first = main.LoadBalancer([endpoint('ghcp')])
        first._open(first.endpoints[0])
        copilot = main.ClaudeProxy(first, 'k', provider='azure_anthropic')

        class Next:
            async def proxy_request(self, body, stream=False, request_id=None):
                return body['model']
        with patch.object(main, '_messages_provider_order', return_value=('copilot', 'databricks')):
            served = await main._serve_messages_across_providers(
                {'model': 'claude-opus-5.6', 'messages': []},
                {'copilot': copilot, 'databricks': Next()}, stream=False, request_id=None)
        self.assertEqual(served, OPUS)

    async def test_a_credential_failure_returns_its_admission_lease(self):
        target = endpoint()
        pool = main.ClaudeProxy(main.LoadBalancer([target]), 'k')
        with patch.object(pool, '_upstream_target', side_effect=RuntimeError('no token')):
            with self.assertRaises(RuntimeError):
                await pool.proxy_request({'model': 'databricks-claude-opus-5-5', 'messages': []})
        await pool.close()
        self.assertEqual(target.active_requests, 0)

    def test_ambiguous_failures_still_do_not_fail_over(self):
        for code in ('upstream_request_failed', 'upstream_connect_failed'):
            self.assertFalse(main._messages_failover_allowed(
                HTTPException(502, detail={'error': {'code': code}})))


if __name__ == '__main__':
    unittest.main()
