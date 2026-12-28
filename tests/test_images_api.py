"""Image generation/edit models on `/v1/images/*`. Author: Zeno Ren.

Live evidence (2026-12-17, business seat `zenoren-icloud`):

- GHCP `/models` lists `gpt-image-2.5-flare` with `capabilities.type: "image"`
  and `supported_endpoints: ["/v1/images/generations", "/v1/images/edits"]`.
  Discovery kept only `type == "chat"`, so the model was invisible to routing.
- `POST {api}/v1/images/generations` → 200 in ~7 s, `data[0].b64_json` + an
  OpenAI-shaped `usage` (input 12 / output 196 image tokens).
- `POST {api}/v1/images/edits` → 200 both as multipart (`image` file part) and
  as JSON (`images: [{image_url: data:...}]`).
- `stream: true` → 400 "streaming image generation is not supported".
- A chat model on the images route → 400 `model_not_supported`.

Azure: `gpt-image-2.5/2.6` were DeploymentNotFound on every configured
resource the same day, so the Azure side is opt-in by `image_deployments`
exactly like `decision_deployments`.
"""
import json
import os
import sys
import tempfile
import textwrap
import unittest
import warnings
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
from fastapi import HTTPException

warnings.filterwarnings("ignore", category=DeprecationWarning, module="starlette.testclient")
from starlette.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import key_policy
import main
from response_semantics import assess_json

KEY = 'test-key-images'
GH_MODEL = 'gpt-image-2.5-flare'
AZ_MODEL = 'gpt-image-2.5'
RESULT = {'created': 1797501980, 'data': [{'b64_json': 'iVBORw0KGgo='}], 'output_format': 'png',
          'usage': {'input_tokens': 12, 'output_tokens': 196,
                    'input_tokens_details': {'image_tokens': 0, 'text_tokens': 12},
                    'output_tokens_details': {'image_tokens': 196, 'text_tokens': 0}}}
GEN = {'model': GH_MODEL, 'prompt': 'a small red circle', 'size': '1024x1024'}


def _multipart(fields, files):
    req = httpx.Request('POST', 'http://x', data=fields, files=files)
    return req.read(), req.headers['content-type']


class AssessmentTests(unittest.TestCase):
    def test_data_with_usage_is_completed(self):
        result = assess_json(RESULT, 'images')
        self.assertEqual(result.outcome, 'completed')
        self.assertEqual((result.usage['input_tokens'], result.usage['output_tokens']), (12, 196))

    def test_missing_or_empty_data_is_invalid_protocol(self):
        for payload in ({'created': 1}, {'data': []}, {'data': 'x'}):
            with self.subTest(payload=payload):
                self.assertEqual(assess_json(payload, 'images').reason, 'invalid_protocol')


class DiscoveryTests(unittest.TestCase):
    def test_image_models_are_discovered_alongside_chat_models(self):
        payload = {'data': [
            {'id': 'gpt-6.1-sol', 'capabilities': {'type': 'chat'}},
            {'id': GH_MODEL, 'capabilities': {'type': 'image'}},
            {'id': 'text-embedding-3-small', 'capabilities': {'type': 'embeddings'}},
            {'id': 'microsoft-decision-1-1', 'capabilities': {'type': 'decisions'}}]}
        self.assertEqual(main._copilot_capability_models(payload), ['gpt-6.1-sol', GH_MODEL])


class CopilotCandidateTests(unittest.TestCase):
    """An image model is only a candidate on the images surface, and vice versa."""

    def setUp(self):
        self.ep = main.CopilotEndpoint(name='gh', github_token='t', token_source={'type': 'literal'})

    def test_image_model_is_not_a_generative_candidate(self):
        self.assertTrue(self.ep.supports(GH_MODEL, 'images'))
        self.assertFalse(self.ep.supports(GH_MODEL, 'responses'))
        self.assertFalse(self.ep.supports(GH_MODEL, 'chat'))

    def test_generative_model_is_not_an_images_candidate(self):
        self.assertFalse(self.ep.supports('gpt-6.1-sol', 'images'))
        self.assertTrue(self.ep.supports('gpt-6.1-sol', 'responses'))

    def test_reason_is_named(self):
        self.assertEqual(main._copilot_support_reason(self.ep, GH_MODEL, 'responses'), 'api_type_unsupported')
        self.assertEqual(main._copilot_support_reason(self.ep, 'gpt-6.1-sol', 'images'), 'api_type_unsupported')


class AzureConfigTests(unittest.TestCase):
    def _load(self, extra):
        cfg = textwrap.dedent('''\
            endpoints: []
            azure_openai:
              endpoints:
              - name: e
                endpoint: https://e.invalid
                api_key: k
                deployments: [gpt-5.4]
            ''') + textwrap.indent(textwrap.dedent(extra), '    ')
        with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
            f.write(cfg)
        try:
            loaded = main.load_config(f.name)
        finally:
            os.unlink(f.name)
        for item in loaded:
            lb = getattr(item, 'load_balancer', None)
            if lb is not None and lb.endpoints and isinstance(lb.endpoints[0], main.AzureOpenAIEndpoint):
                return lb.endpoints[0]
        self.fail('azure proxy not built')

    def test_mapping_and_list_forms(self):
        self.assertEqual(self._load('image_deployments: {gpt-image-2.6: img26}\n').image_deployments,
                         {'gpt-image-2.6': 'img26'})
        self.assertEqual(self._load('image_deployments: [gpt-image-2.5]\n').image_deployments,
                         {AZ_MODEL: AZ_MODEL})
        self.assertEqual(self._load('weight: 1\n').image_deployments, {})

    def test_malformed_or_overlapping_refuse_to_start(self):
        for bad in ('image_deployments: x\n', 'image_deployments: [gpt-5.4]\n',
                    'image_deployments: {a: ""}\n',
                    'decision_deployments: [d]\nimage_deployments: [d]\n'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self._load(bad)

    def test_candidate_sets_are_disjoint_and_urls_are_v1(self):
        ep = main.AzureOpenAIEndpoint('e', 'https://e.invalid', 'k', deployments=['gpt-5.4'],
                                      image_deployments={AZ_MODEL: 'img25'})
        lb = main.LoadBalancer([ep])
        self.assertIsNone(lb.select_endpoint_for_model(AZ_MODEL))
        self.assertIs(lb.select_endpoint_for_model(AZ_MODEL, api_type='images'), ep)
        self.assertIsNone(lb.select_endpoint_for_model('gpt-5.4', api_type='images'))
        self.assertEqual(main.azure_request_url(ep, 'images', operation='generations'),
                         'https://e.invalid/openai/v1/images/generations')
        self.assertEqual(main.azure_request_url(ep, 'images', operation='edits'),
                         'https://e.invalid/openai/v1/images/edits')


class ImageRequestTests(unittest.TestCase):
    def test_json_model_rewrite(self):
        req = main.ImageRequest.from_json({**GEN, 'n': 1})
        self.assertEqual(req.model, GH_MODEL)
        content, headers = req.encode('dep')
        self.assertEqual(json.loads(content)['model'], 'dep')
        self.assertEqual(headers['Content-Type'], 'application/json')

    def test_multipart_model_rewrite_keeps_files_byte_exact(self):
        png = b'\x89PNG\r\n\x1a\n' + bytes(range(256))
        raw, ctype = _multipart({'model': GH_MODEL, 'prompt': 'blue'},
                                [('image[]', ('a.png', png, 'image/png')),
                                 ('image[]', ('b.png', png[::-1], 'image/png'))])
        req = main.ImageRequest.from_multipart(raw, ctype)
        self.assertEqual(req.model, GH_MODEL)
        self.assertTrue(req.has_image)
        content, headers = req.encode('dep')
        parsed = main.ImageRequest.from_multipart(content, headers['Content-Type'])
        self.assertEqual(parsed.model, 'dep')
        self.assertEqual(parsed.fields['prompt'], 'blue')
        self.assertEqual([f[2] for f in parsed.files], [png, png[::-1]])
        self.assertEqual([f[0] for f in parsed.files], ['image[]', 'image[]'])

    def test_fields_only_multipart_stays_multipart_and_charset_is_honoured(self):
        raw = (b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\n' + GH_MODEL.encode() +
               b'\r\n--b\r\nContent-Disposition: form-data; name="prompt"\r\n'
               b'Content-Type: text/plain; charset=latin-1\r\n\r\ncaf\xe9\r\n'
               b'--b\r\nContent-Disposition: form-data; name="image"; filename="a.png"\r\n\r\nX\r\n--b--\r\n')
        req = main.ImageRequest.from_multipart(raw, 'multipart/form-data; boundary=b')
        self.assertEqual(req.fields['prompt'], 'caf\xe9')
        self.assertEqual(req.files[0][3], 'application/octet-stream')
        no_files = main.ImageRequest(dict(req.fields), [], True)
        _, headers = no_files.encode('dep')
        self.assertTrue(headers['Content-Type'].startswith('multipart/form-data'))

    def test_rejects(self):
        for body in ({'prompt': 'x'}, {**GEN, 'stream': True}, {**GEN, 'model': ''}, ['x']):
            with self.subTest(body=body), self.assertRaises(HTTPException) as ctx:
                main.ImageRequest.from_json(body)
            self.assertEqual(ctx.exception.status_code, 400)
        with self.assertRaises(HTTPException):
            main.ImageRequest.from_multipart(b'garbage', 'multipart/form-data; boundary=zz')
        raw, ctype = _multipart({'model': GH_MODEL, 'prompt': 'x', 'stream': 'true'}, [])
        with self.assertRaises(HTTPException):
            main.ImageRequest.from_multipart(raw, ctype)


class _Copilot:
    def __init__(self, test):
        self.ep = main.CopilotEndpoint(name='gh', github_token='t', token_source={'type': 'literal'})
        self.ep.session_token = 'sess'
        self.ep.session_token_expires_at = int(main.time.time()) + 1800
        self.ep.session_base_url = 'https://copilot.example.test'
        with patch.object(main.httpx, 'AsyncClient', return_value=Mock(aclose=AsyncMock())):
            self.proxy = main.CopilotProxy(main.LoadBalancer([self.ep], circuit_breaker_threshold=5), 'k')


class CopilotProxyTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, handler, req, operation='generations'):
        c = _Copilot(self)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            c.proxy.client = client
            store = MagicMock()
            with patch.object(main, 'usage_store', store):
                result = await c.proxy.proxy_images(req, operation)
        return c, result, store

    async def test_generation_forwards_and_records_usage(self):
        seen = []

        async def upstream(request):
            seen.append(request)
            return httpx.Response(200, json=RESULT)
        c, result, store = await self._run(upstream, main.ImageRequest.from_json(dict(GEN)))
        self.assertEqual(result.status_code, 200)
        self.assertEqual(str(seen[0].url), 'https://copilot.example.test/v1/images/generations')
        self.assertEqual(seen[0].headers['Authorization'], 'Bearer sess')
        self.assertEqual(json.loads(seen[0].content)['model'], GH_MODEL)
        args, kwargs = store.record.call_args
        self.assertEqual(args[:3], (GH_MODEL, 12, 196))
        self.assertEqual(kwargs['provider'], 'copilot')
        self.assertEqual(c.ep.active_requests, 0)

    async def test_multipart_edit_forwards_byte_exact_with_vision_header(self):
        seen = []
        raw, ctype = _multipart({'model': GH_MODEL, 'prompt': 'x'}, [('image', ('a.png', b'PNGDATA', 'image/png'))])

        async def upstream(request):
            seen.append(request)
            return httpx.Response(200, json=RESULT)
        await self._run(upstream, main.ImageRequest.from_multipart(raw, ctype), 'edits')
        self.assertTrue(str(seen[0].url).endswith('/v1/images/edits'))
        self.assertTrue(seen[0].headers['content-type'].startswith('multipart/form-data'))
        self.assertEqual(seen[0].headers.get('Copilot-Vision-Request'), 'true')
        parsed = main.ImageRequest.from_multipart(seen[0].content, seen[0].headers['content-type'])
        self.assertEqual(parsed.files[0][2], b'PNGDATA')

    async def test_ambiguous_failure_is_not_replayed(self):
        calls = []

        async def upstream(request):
            calls.append(1)
            raise httpx.ReadTimeout('slow', request=request)
        with self.assertRaises(HTTPException) as ctx:
            await self._run(upstream, main.ImageRequest.from_json(dict(GEN)))
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertEqual(len(calls), 1)

    async def test_client_error_passes_through_once(self):
        calls = []

        async def upstream(request):
            calls.append(1)
            return httpx.Response(400, json={'error': {'message': 'bad size', 'code': 'invalid_value'}})
        with self.assertRaises(HTTPException) as ctx:
            await self._run(upstream, main.ImageRequest.from_json(dict(GEN)))
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(len(calls), 1)

    async def test_unsupported_model_signals_fallback(self):
        async def upstream(request):
            return httpx.Response(400, json={'error': {'code': 'model_not_supported', 'message': 'no'}})
        with self.assertRaises(main._UnsupportedModelError):
            await self._run(upstream, main.ImageRequest.from_json(dict(GEN)))

    async def test_200_without_data_is_failure(self):
        async def upstream(request):
            return httpx.Response(200, json={'created': 1})
        with self.assertRaises(HTTPException) as ctx:
            await self._run(upstream, main.ImageRequest.from_json(dict(GEN)))
        self.assertEqual(ctx.exception.status_code, 502)


class AzureProxyTests(unittest.IsolatedAsyncioTestCase):
    async def test_forwards_deployment_name_with_entra_header(self):
        seen = []

        async def upstream(request):
            seen.append(request)
            return httpx.Response(200, json=RESULT)
        ep = main.AzureOpenAIEndpoint('e', 'https://e.invalid', '', auth='aad',
                                      image_deployments={AZ_MODEL: 'img25'})
        proxy = main.AzureOpenAIProxy(main.LoadBalancer([ep]), 'k')
        await proxy.client.aclose()
        proxy.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        self.addAsyncCleanup(proxy.close)
        cred = Mock(get_token=Mock(return_value=Mock(token='entra')))
        with patch.object(main, '_azure_credential', return_value=cred), \
             patch.object(main, 'usage_store', MagicMock()):
            result = await proxy.proxy_images(main.ImageRequest.from_json({**GEN, 'model': AZ_MODEL}), 'generations')
        self.assertEqual(result.status_code, 200)
        self.assertEqual(seen[0].url.path, '/openai/v1/images/generations')
        self.assertEqual(seen[0].headers['Authorization'], 'Bearer entra')
        self.assertNotIn('api-key', seen[0].headers)
        self.assertEqual(json.loads(seen[0].content)['model'], 'img25')


class _Stub:
    api_key = KEY

    def verify_api_key(self, key):
        return key == KEY


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        main.API_KEY_TO_TENANT.clear()
        main.API_KEY_TO_TENANT[KEY] = 'default'
        self.addCleanup(main.API_KEY_TO_TENANT.clear)
        self.copilot = _Copilot(self).proxy
        self.copilot.proxy_images = AsyncMock(return_value=main.JSONResponse(RESULT))
        self.azure_ep = main.AzureOpenAIEndpoint('e', 'https://e.invalid', 'k', deployments=['gpt-5.4'],
                                                 image_deployments={AZ_MODEL: AZ_MODEL})
        self.azure = main.AzureOpenAIProxy(main.LoadBalancer([self.azure_ep]), KEY)
        self.addAsyncCleanup(self.azure.close)
        self.azure.proxy_images = AsyncMock(return_value=main.JSONResponse(RESULT))
        self.store = key_policy.KeyPolicyStore(None)
        await self.store.start()
        await self.store.set_account_capability('gh', ('gpt-6.1-sol', GH_MODEL))
        for attr, value in (('azure_proxy', self.azure), ('copilot_proxy', self.copilot), ('proxy', None),
                            ('key_policy_store', self.store)):
            p = patch.object(main, attr, value)
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(main.app, raise_server_exceptions=False)

    def post(self, path, key=KEY, headers=None, **kw):
        return self.client.post(path, headers={'Authorization': f'Bearer {key}', **(headers or {})}, **kw)

    async def test_generation_routes_to_copilot(self):
        r = self.post('/v1/images/generations', json=GEN)
        self.assertEqual(r.status_code, 200, r.text)
        req, op = self.copilot.proxy_images.call_args.args
        self.assertEqual((req.model, op), (GH_MODEL, 'generations'))
        self.azure.proxy_images.assert_not_called()

    async def test_multipart_edit_routes_to_copilot(self):
        raw, ctype = _multipart({'model': GH_MODEL, 'prompt': 'x'}, [('image', ('a.png', b'P', 'image/png'))])
        r = self.post('/v1/images/edits', content=raw, headers={'Content-Type': ctype})
        self.assertEqual(r.status_code, 200, r.text)
        req, op = self.copilot.proxy_images.call_args.args
        self.assertEqual((req.model, op, req.files[0][2]), (GH_MODEL, 'edits', b'P'))

    async def test_azure_only_model_routes_to_azure(self):
        r = self.post('/v1/images/generations', json={**GEN, 'model': AZ_MODEL})
        self.assertEqual(r.status_code, 200, r.text)
        self.copilot.proxy_images.assert_not_called()
        self.azure.proxy_images.assert_awaited_once()

    async def test_copilot_rejection_falls_back_to_azure_when_it_has_the_model(self):
        await self.store.set_account_capability('gh', ('gpt-6.1-sol', AZ_MODEL))
        self.copilot.proxy_images.side_effect = main._UnsupportedModelError('400')
        r = self.post('/v1/images/generations', json={**GEN, 'model': AZ_MODEL})
        self.assertEqual(r.status_code, 200, r.text)
        self.azure.proxy_images.assert_awaited_once()

    async def test_unknown_model_is_404_and_auth_is_required(self):
        self.assertEqual(self.post('/v1/images/generations', json={**GEN, 'model': 'nope'}).status_code, 404)
        self.assertEqual(self.post('/v1/images/generations', json=GEN, key='wrong').status_code, 401)

    async def test_chat_model_on_images_and_image_model_on_chat_are_400(self):
        r = self.post('/v1/images/generations', json={**GEN, 'model': 'gpt-6.1-sol'})
        self.assertEqual(r.status_code, 404, r.text)
        for path, body in (('/v1/chat/completions', {'model': GH_MODEL, 'messages': [{'role': 'user', 'content': 'x'}]}),
                           ('/v1/responses', {'model': GH_MODEL, 'input': 'x'}),
                           ('/v1/responses', {'model': AZ_MODEL, 'input': 'x'})):
            with self.subTest(path=path, model=body['model']):
                r = self.post(path, json=body)
                self.assertEqual(r.status_code, 400, r.text)
                err = r.json()['detail']['error']
                self.assertEqual(err['code'], 'unsupported_api_for_model')
                self.assertIn('/v1/images/', err['message'])

    async def test_stream_is_rejected_before_upstream(self):
        r = self.post('/v1/images/generations', json={**GEN, 'stream': True})
        self.assertEqual(r.status_code, 400)
        self.copilot.proxy_images.assert_not_called()

    async def test_provider_allowlist_applies(self):
        with patch.object(self.store, 'allowed', return_value=frozenset({'databricks'})):
            r = self.post('/v1/images/generations', json=GEN)
        self.assertEqual(r.status_code, 403)

    async def test_model_listing_declares_images_entry_points(self):
        listing = {e['id']: e for e in self.client.get('/v1/models').json()['data']}
        both = ['/v1/images/generations', '/v1/images/edits']
        self.assertEqual(listing[GH_MODEL]['supported_endpoints'], both)
        self.assertEqual(listing[AZ_MODEL]['supported_endpoints'], both)


class PricingTests(unittest.TestCase):
    def test_image_models_are_unpriced_not_free(self):
        # GHCP prices text/image input and image output separately; the ledger
        # cannot split them, so the estimate must stay unknown rather than 0.
        self.assertIsNone(main.get_model_pricing(GH_MODEL))
        self.assertIsNone(main.calculate_cost(GH_MODEL, 12, 196))

    def _record(self, usage):
        import copilot_pricing
        import response_semantics
        got = response_semantics.reported_usage({'usage': usage}, 'images')
        stats = {'requests': 1}
        copilot_pricing.record_estimate(
            stats, GH_MODEL, got['input_tokens'], got['output_tokens'], 0, got.get('cache_read_tokens', 0),
            None, (got.get('image_input_tokens'), got.get('image_output_tokens')))
        return copilot_pricing.cost_view(stats)

    def test_estimate_matches_what_the_upstream_itself_billed(self):
        # Two live calls, 2026-12-28; `copilot_usage.total_nano_aiu` / 1e9 = AI credits.
        for text, image, out, nano_aiu in ((11, 0, 196, 593500000), (20, 1024, 229, 1516200000)):
            view = self._record({
                'input_tokens': text + image, 'output_tokens': out,
                'input_tokens_details': {'text_tokens': text, 'image_tokens': image},
                'output_tokens_details': {'text_tokens': 0, 'image_tokens': out}})
            self.assertEqual(view['pricing_status'], 'complete')
            self.assertAlmostEqual(view['estimated_ai_credits'], nano_aiu / 1e9, places=6)

    def test_without_the_split_it_stays_unknown(self):
        self.assertEqual(self._record({'input_tokens': 11, 'output_tokens': 196})['pricing_status'], 'unknown')

    def test_history_quotes_bounds_because_the_ledger_has_no_split(self):
        row = main.historical_model_cost(GH_MODEL, {
            'input_tokens': 1044, 'output_tokens': 229, 'cache_creation_tokens': 0,
            'cache_read_tokens': 0, 'requests': 1})
        self.assertAlmostEqual(row['estimated_cost_min_usd'], (1044 * 5 + 229 * 30) / 1e6)
        self.assertAlmostEqual(row['estimated_cost_max_usd'], (1044 * 8 + 229 * 30) / 1e6)
        self.assertIsNone(row['estimated_cost_usd'])

    def test_a_real_image_response_is_priced_through_the_shared_accounting(self):
        proxy = main.CopilotProxy(main.LoadBalancer([main.CopilotEndpoint(name='a', github_token='t')]), 'k')
        ep = proxy.load_balancer.endpoints[0]
        usage = {'input_tokens': 11, 'output_tokens': 196, 'image_input_tokens': 0, 'image_output_tokens': 196}
        with patch.object(main, 'usage_store') as store:
            main._account_assessed_usage(proxy, ep, GH_MODEL, 1.0, 'images', 'completed', usage)
        self.assertEqual(ep.usage_record_errors, 0)
        self.assertAlmostEqual(main.copilot_cost_view(ep.model_stats[GH_MODEL])['estimated_cost_usd'], 0.005935)
        self.assertEqual(sorted(store.record.call_args.kwargs['usage_fields']), ['input_tokens', 'output_tokens'])


if __name__ == '__main__':
    unittest.main()
