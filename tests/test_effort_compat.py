"""Preserve the deployed effort contract without enabling unverified schema passthrough."""
import json
import unittest

import httpx
import effort_compat
import main


class DeployedEffortTests(unittest.IsolatedAsyncioTestCase):
    async def test_deployed_payload_contract_on_json_and_stream_paths(self):
        for stream in (False, True):
            for model, output, expected in (
                ("claude-opus-5", {"effort": "high", "format": {"type": "json_schema"}}, {"effort": "high"}),
                ("claude-opus-5", {"format": {"type": "json_schema"}}, None),
                ("claude-sonnet-5", {"effort": "high"}, None),
                ("claude-opus-5", {"effort": "invalid"}, {"effort": "invalid"}),
            ):
                with self.subTest(stream=stream, model=model, output=output):
                    captured = []
                    async def upstream(request):
                        captured.append(json.loads(request.content))
                        if stream:
                            return httpx.Response(200, content=b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                                                  headers={"content-type": "text/event-stream"})
                        return httpx.Response(200, json={"type":"message","stop_reason":"end_turn","usage":{}})
                    ep = main.WorkspaceEndpoint("fixture", "https://fixture.invalid", "synthetic")
                    proxy = main.ClaudeProxy(main.LoadBalancer([ep]), "synthetic")
                    await proxy.client.aclose()
                    proxy.client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
                    try:
                        response = await proxy.proxy_request({"model": model, "messages": [],
                                                              "output_config": output}, stream=stream)
                        if stream:
                            async for _ in response.body_iterator:
                                pass
                        self.assertEqual(captured[0].get("output_config"), expected)
                        if not stream:
                            self.assertEqual(response.headers.get("x-claude-effort-forwarded"),
                                             "high" if expected == {"effort": "high"} else None)
                        self.assertEqual(ep.active_requests, 0)
                    finally:
                        await proxy.close()


class ResponsesEffortClampTests(unittest.TestCase):
    """2026-12-18 实测 grok-4.7：minimal–max 200，ultra / none 400。Codex 的档位来自
    模板（gpt-6.2-sol 含 ultra），用户选了上游不认的档位应降到最近的可用档，而不是 400。"""

    def clamp(self, model, effort):
        body = {"model": model, "reasoning": {"effort": effort, "summary": "auto"}}
        change = effort_compat.clamp_responses_effort(body)
        return body["reasoning"]["effort"], change, body["reasoning"]["summary"]

    def test_ultra_degrades_to_max(self):
        self.assertEqual(self.clamp("grok-4.7", "ultra"), ("max", ("ultra", "max"), "auto"))

    def test_none_rises_to_minimal(self):
        self.assertEqual(self.clamp("grok-4.7", "none")[:2], ("minimal", ("none", "minimal")))

    def test_supported_levels_untouched(self):
        for e in ("minimal", "low", "medium", "high", "xhigh", "max"):
            with self.subTest(e=e):
                self.assertEqual(self.clamp("grok-4.7", e)[:2], (e, None))

    def test_unlisted_models_are_never_rewritten(self):
        self.assertEqual(self.clamp("gpt-6.2-sol", "ultra")[:2], ("ultra", None))

    def test_unknown_level_and_odd_shapes_pass_through(self):
        self.assertEqual(self.clamp("grok-4.7", "turbo")[:2], ("turbo", None))
        for body in ({"model": "grok-4.7"}, {"model": "grok-4.7", "reasoning": None},
                     {"model": "grok-4.7", "reasoning": {"effort": 3}}):
            with self.subTest(body=body):
                self.assertIsNone(effort_compat.clamp_responses_effort(body))


class ResponsesRouteClampTests(unittest.IsolatedAsyncioTestCase):
    async def test_route_degrades_before_forwarding(self):
        from unittest.mock import patch
        seen = {}

        async def fake_route(body, stream, api_type, **kw):
            seen.update(body)
            return "ok"
        with patch.object(main, "_route_openai", fake_route):
            await main._route_openai_responses(
                {"model": "grok-4.7", "input": "hi", "reasoning": {"effort": "ultra"}}, False)
        self.assertEqual(seen["reasoning"]["effort"], "max")
