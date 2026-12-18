"""Codex App 0.179 请求形状 → 只支持普通 function 工具的上游。Author: Zeno Ren.

2026-12-18 生产实测（同一请求逐项拆分）：GHCP grok-4.7 原生 Responses 对以下每一项都回 400，
gpt-6.2-sol 全部 200 —— `tool_choice` 有值但没有工具、`namespace` 工具、`custom` 工具、
`agent_message` 输入项。Codex App 把工具表放在 `input` 里的 `additional_tools` 项（不是顶层
`tools`），Gemini 桥因此 400 `unsupported input item type`。fixture 是本机 App 会话的真实形状
（正文已脱敏）。
"""
import copy
import json
import os
import unittest

import codex_request_compat as compat
import responses_chat_bridge as bridge

FIXTURE = os.path.join(os.path.dirname(__file__), 'fixtures', 'codex_app', 'request_0179.json')


def app_request():
    with open(FIXTURE) as fh:
        return json.load(fh)


class NormalizeTests(unittest.TestCase):
    def test_additional_tools_become_flat_function_tools(self):
        body, ctx = compat.normalize(app_request())
        self.assertNotIn('additional_tools', [i.get('type') for i in body['input']])
        self.assertTrue(body['tools'])
        self.assertTrue(all(t['type'] == 'function' for t in body['tools']))
        names = [t['name'] for t in body['tools']]
        self.assertIn('exec', names)                 # functions 命名空间用原名
        self.assertIn('clock__sleep', names)
        exec_tool = next(t for t in body['tools'] if t['name'] == 'exec')
        self.assertEqual(exec_tool['parameters']['required'], ['input'])
        self.assertEqual(ctx.tool_map['exec'], ('custom', 'exec', None))
        self.assertEqual(ctx.tool_map['clock__sleep'], ('function', 'sleep', 'clock'))

    def test_history_items_are_rewritten_to_plain_shapes(self):
        body, _ = compat.normalize(app_request())
        by_type = {}
        for item in body['input']:
            by_type.setdefault(item.get('type'), []).append(item)
        self.assertNotIn('custom_tool_call', by_type)
        self.assertNotIn('custom_tool_call_output', by_type)
        self.assertNotIn('agent_message', by_type)
        calls = {c['call_id']: c for c in by_type['function_call']}
        self.assertEqual(calls['call_x']['name'], 'exec')
        self.assertEqual(json.loads(calls['call_x']['arguments']), {'input': 'text(1)'})
        self.assertEqual(calls['call_y']['name'], 'clock__sleep')
        self.assertNotIn('namespace', calls['call_y'])
        outs = {o['call_id']: o for o in by_type['function_call_output']}
        self.assertNotIn('name', outs['call_x'])
        # agent_message → 带作者/收件人前缀的普通消息，加密段丢弃
        texts = [json.dumps(m['content']) for m in by_type['message']]
        self.assertTrue(any('/root/qa' in t for t in texts))
        self.assertFalse(any('UlQCpmd2' in t for t in texts))

    def test_tool_choice_dropped_without_tools(self):
        body, _ = compat.normalize({'model': 'grok-4.7', 'input': 'hi', 'tool_choice': 'auto'})
        self.assertNotIn('tool_choice', body)

    def test_top_level_tools_still_work_and_input_untouched_otherwise(self):
        req = {'model': 'grok-4.7', 'input': [{'type': 'message', 'role': 'user', 'content': 'hi'}],
               'tools': [{'type': 'function', 'name': 'f', 'parameters': {'type': 'object', 'properties': {}}}],
               'tool_choice': 'auto'}
        body, _ = compat.normalize(copy.deepcopy(req))
        self.assertEqual(body['tools'][0]['name'], 'f')
        self.assertEqual(body['tool_choice'], 'auto')
        self.assertEqual(body['input'], req['input'])

    def test_original_body_is_not_mutated(self):
        req = app_request()
        snapshot = json.dumps(req, sort_keys=True)
        compat.normalize(req)
        self.assertEqual(json.dumps(req, sort_keys=True), snapshot)

    def test_hosted_tools_dropped_and_recorded(self):
        body, ctx = compat.normalize({'model': 'grok-4.7', 'input': 'x',
                                      'tools': [{'type': 'web_search'}]})
        self.assertNotIn('tools', body)
        self.assertEqual(ctx.dropped_tools, ['web_search'])

    def test_restore_output_items(self):
        _, ctx = compat.normalize(app_request())
        custom = compat.restore_item({'type': 'function_call', 'id': 'fc', 'call_id': 'c', 'name': 'exec',
                                      'arguments': '{"input":"text(2)"}', 'status': 'completed'}, ctx)
        self.assertEqual((custom['type'], custom['name'], custom['input']), ('custom_tool_call', 'exec', 'text(2)'))
        ns = compat.restore_item({'type': 'function_call', 'id': 'fc', 'call_id': 'c', 'name': 'clock__sleep',
                                  'arguments': '{}', 'status': 'completed'}, ctx)
        self.assertEqual((ns['name'], ns['namespace']), ('sleep', 'clock'))
        other = {'type': 'message', 'id': 'm'}
        self.assertIs(compat.restore_item(other, ctx), other)


class GeminiBridgeAcceptsAppRequestTests(unittest.TestCase):
    def test_app_request_translates(self):
        req = app_request()
        req['model'] = 'gemini-4-neon'
        chat, ctx = bridge.responses_to_chat(req)
        names = [t['function']['name'] for t in chat['tools']]
        self.assertIn('exec', names)
        roles = [m['role'] for m in chat['messages']]
        self.assertEqual(roles[0], 'system')
        call_msgs = [m for m in chat['messages'] if m.get('tool_calls')]
        self.assertTrue(any(c['function']['name'] == 'exec' for m in call_msgs for c in m['tool_calls']))
        self.assertEqual(ctx.tool_map['exec'], ('custom', 'exec', None))


class GrokStreamRestoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_function_call_events_are_restored_for_the_app(self):
        _, ctx = compat.normalize(app_request())
        frames = [
            {'type': 'response.output_item.added', 'output_index': 0,
             'item': {'type': 'function_call', 'id': 'fc_1', 'call_id': 'c1', 'name': 'exec', 'arguments': '', 'status': 'in_progress'}},
            {'type': 'response.function_call_arguments.delta', 'item_id': 'fc_1', 'output_index': 0, 'delta': '{"input":"te'},
            {'type': 'response.function_call_arguments.done', 'item_id': 'fc_1', 'output_index': 0, 'arguments': '{"input":"text(1)"}'},
            {'type': 'response.output_item.done', 'output_index': 0,
             'item': {'type': 'function_call', 'id': 'fc_1', 'call_id': 'c1', 'name': 'exec', 'arguments': '{"input":"text(1)"}', 'status': 'completed'}},
            {'type': 'response.completed', 'response': {'id': 'r', 'status': 'completed', 'output': [
                {'type': 'function_call', 'id': 'fc_1', 'call_id': 'c1', 'name': 'exec', 'arguments': '{"input":"text(1)"}', 'status': 'completed'}]}},
        ]
        raw = b''.join(f"event: {f['type']}\ndata: {json.dumps(f)}\n\n".encode() for f in frames)

        async def src():
            for i in range(0, len(raw), 37):
                yield raw[i:i + 37]
        out = [f async for f in compat.restore_responses_sse(src(), ctx)]
        events = []
        for frame in out:
            for block in frame.decode().split('\n\n'):
                data = [l[6:] for l in block.split('\n') if l.startswith('data: ')]
                if data:
                    events.append(json.loads(data[0]))
        kinds = [e['type'] for e in events]
        self.assertNotIn('response.function_call_arguments.delta', kinds)
        self.assertIn('response.custom_tool_call_input.done', kinds)
        self.assertEqual(events[0]['item']['type'], 'custom_tool_call')
        done = next(e for e in events if e['type'] == 'response.output_item.done')
        self.assertEqual((done['item']['type'], done['item']['input']), ('custom_tool_call', 'text(1)'))
        final = events[-1]['response']['output'][0]
        self.assertEqual((final['type'], final['input']), ('custom_tool_call', 'text(1)'))

    async def test_non_tool_frames_pass_through_byte_identical(self):
        _, ctx = compat.normalize(app_request())
        raw = (b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n'
               b': keepalive\n\n')

        async def src():
            yield raw
        out = b''.join([f async for f in compat.restore_responses_sse(src(), ctx)])
        self.assertEqual(out, raw)


class SelectionTests(unittest.TestCase):
    def test_default_models(self):
        self.assertTrue(compat.needs_compat('grok-4.7'))
        self.assertFalse(compat.needs_compat('gpt-6.2-sol'))
        self.assertFalse(compat.needs_compat('grok-4.7', enabled=frozenset()))


class RouteIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_grok_request_is_normalized_before_upstream(self):
        import main
        from unittest.mock import patch
        seen = {}

        async def fake_route(body, stream, api_type, **kw):
            seen.update(body)
            return main.JSONResponse({'id': 'r', 'object': 'response', 'status': 'completed', 'output': [
                {'type': 'function_call', 'id': 'fc', 'call_id': 'c', 'name': 'exec',
                 'arguments': '{"input":"x"}', 'status': 'completed'}]})
        req = app_request()
        req['stream'] = False
        with patch.object(main, '_route_openai', fake_route):
            resp = await main._route_openai_responses(req, False)
        self.assertTrue(all(t['type'] == 'function' for t in seen['tools']))
        self.assertNotIn('additional_tools', [i.get('type') for i in seen['input']])
        out = json.loads(resp.body)['output'][0]
        self.assertEqual((out['type'], out['input']), ('custom_tool_call', 'x'))

    async def test_gpt_requests_are_untouched(self):
        import main
        from unittest.mock import patch
        seen = {}

        async def fake_route(body, stream, api_type, **kw):
            seen.update(body)
            return main.JSONResponse({'status': 'completed', 'output': []})
        req = app_request()
        req['model'] = 'gpt-6.2-sol'
        req['stream'] = False
        with patch.object(main, '_route_openai', fake_route):
            await main._route_openai_responses(copy.deepcopy(req), False)
        self.assertEqual(seen['input'][0]['type'], 'additional_tools')


if __name__ == '__main__':
    unittest.main()


class RealHistoryEdgeTests(unittest.TestCase):
    def test_image_detail_original_is_downgraded(self):
        # Codex 对 supports_image_detail_original 的模型发 detail=original；grok 实测 400。
        body, _ = compat.normalize({'model': 'grok-4.7', 'input': [
            {'type': 'message', 'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'data:x', 'detail': 'original'}]},
            {'type': 'function_call_output', 'call_id': 'c', 'output': [
                {'type': 'input_image', 'image_url': 'data:y', 'detail': 'original'}]}]})
        self.assertEqual(body['input'][0]['content'][0]['detail'], 'high')
        self.assertEqual(body['input'][1]['output'][0]['detail'], 'high')

    def test_orphan_tool_output_becomes_text_for_gemini(self):
        # 截断的历史里 tool 结果没有对应调用；Gemini 回 400 «Tool name is required»。
        chat, _ = bridge.responses_to_chat({'model': 'gemini-4-neon', 'input': [
            {'type': 'function_call_output', 'call_id': 'gone', 'output': 'stale'},
            {'type': 'message', 'role': 'user', 'content': 'hi'}]})
        self.assertNotIn('tool', [m['role'] for m in chat['messages']])
        self.assertIn('stale', json.dumps(chat['messages'][0]))


class ReasoningNullContentTests(unittest.TestCase):
    def test_null_content_on_reasoning_is_removed(self):
        # 2026-12-18 App 0.179 第二轮：grok 上一轮的 reasoning 项回放成 `content: null`，grok 400；
        # 删掉该键即 200，encrypted_content 保留。
        body, _ = compat.normalize({'model': 'grok-4.7', 'input': [
            {'type': 'reasoning', 'summary': [], 'content': None, 'encrypted_content': 'E'}]})
        self.assertEqual(body['input'][0], {'type': 'reasoning', 'summary': [], 'encrypted_content': 'E'})


class ReviewFollowupTests(unittest.IsolatedAsyncioTestCase):
    async def _events(self, raw, ctx):
        async def src():
            yield raw
        out = b''.join([f async for f in compat.restore_responses_sse(src(), ctx)]).decode()
        return [json.loads(l[6:]) for l in out.replace('\r\n', '\n').split('\n') if l.startswith('data: ')]

    async def test_crlf_stream_is_restored(self):
        _, ctx = compat.normalize(app_request())
        f = [{'type': 'response.output_item.added', 'output_index': 0, 'item': {'type': 'function_call', 'id': 'fc', 'call_id': 'c', 'name': 'exec', 'arguments': ''}},
             {'type': 'response.function_call_arguments.done', 'item_id': 'fc', 'output_index': 0, 'arguments': '{"input":"x"}'}]
        raw = b''.join(f"event: {e['type']}\r\ndata: {json.dumps(e)}\r\n\r\n".encode() for e in f)
        ev = await self._events(raw, ctx)
        self.assertEqual(ev[0]['item']['type'], 'custom_tool_call')
        self.assertEqual(ev[1]['type'], 'response.custom_tool_call_input.done')

    async def test_item_without_id_does_not_swallow_other_deltas(self):
        _, ctx = compat.normalize(app_request())
        f = [{'type': 'response.output_item.added', 'output_index': 0, 'item': {'type': 'function_call', 'call_id': 'c', 'name': 'exec', 'arguments': ''}},
             {'type': 'response.function_call_arguments.delta', 'output_index': 1, 'delta': 'z'}]
        raw = b''.join(f"data: {json.dumps(e)}\n\n".encode() for e in f)
        ev = await self._events(raw, ctx)
        self.assertIn('response.function_call_arguments.delta', [e['type'] for e in ev])


class NormalizeFollowupTests(unittest.TestCase):
    def test_duplicate_tools_are_deduplicated(self):
        t = {'type': 'function', 'name': 'f', 'parameters': {'type': 'object', 'properties': {}}}
        body, _ = compat.normalize({'model': 'grok-4.7', 'tools': [t],
                                    'input': [{'type': 'additional_tools', 'tools': [t]}]})
        self.assertEqual([x['name'] for x in body['tools']], ['f'])

    def test_allowed_tools_names_are_flattened(self):
        body, _ = compat.normalize({'model': 'grok-4.7', 'input': 'x',
            'tools': [{'type': 'namespace', 'name': 'clock', 'tools': [{'type': 'function', 'name': 'sleep'}]}],
            'tool_choice': {'type': 'allowed_tools', 'mode': 'auto', 'tools': [{'type': 'function', 'name': 'sleep', 'namespace': 'clock'}]}})
        self.assertEqual(body['tool_choice']['tools'], [{'type': 'function', 'name': 'clock__sleep'}])

    def test_hosted_tool_history_items_are_dropped(self):
        body, _ = compat.normalize({'model': 'grok-4.7', 'input': [
            {'type': 'web_search_call', 'id': 'w', 'status': 'completed'},
            {'type': 'tool_search_call', 'id': 't'},
            {'type': 'message', 'role': 'user', 'content': 'hi'}]})
        self.assertEqual([i['type'] for i in body['input']], ['message'])

    def test_wrap_needed_only_for_custom_or_namespaced(self):
        _, plain = compat.normalize({'model': 'grok-4.7', 'input': 'x',
            'tools': [{'type': 'function', 'name': 'f', 'parameters': {}}]})
        self.assertFalse(compat.needs_restore(plain))
        _, ctx = compat.normalize(app_request())
        self.assertTrue(compat.needs_restore(ctx))


class OrphanOrderingTests(unittest.TestCase):
    def test_orphan_does_not_split_a_tool_batch(self):
        chat, _ = bridge.responses_to_chat({'model': 'gemini-4-neon', 'input': [
            {'type': 'function_call', 'call_id': 'a', 'name': 'f', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'gone', 'output': 'stale'},
            {'type': 'function_call_output', 'call_id': 'a', 'output': 'ok'}]})
        self.assertEqual([m['role'] for m in chat['messages']], ['assistant', 'tool', 'user'])


class ForeignReasoningTests(unittest.TestCase):
    """2026-12-18 生产：Codex App 会话先用 gemini-4-carbon、再切到 grok-4.7。历史里那条
    reasoning 项的 encrypted_content 是 Gemini 桥包的 `lbchat1:` opaque，grok 原生 Responses
    解不开就 400 Bad Request；删掉 encrypted_content 即 200。gpt-* 对同一历史 200（它们静默忽略），
    所以只在规范化层处理。"""

    def test_bridge_minted_encrypted_content_is_stripped(self):
        opaque = bridge.wrap_opaque('GEMINI-OPAQUE')
        body, _ = compat.normalize({'model': 'grok-4.7', 'input': [
            {'type': 'reasoning', 'id': 'rs', 'summary': [], 'encrypted_content': opaque},
            {'type': 'message', 'role': 'user', 'content': 'hi'}]})
        self.assertNotIn('encrypted_content', body['input'][0])
        self.assertEqual(body['input'][0]['type'], 'reasoning')

    def test_native_encrypted_content_is_kept(self):
        body, _ = compat.normalize({'model': 'grok-4.7', 'input': [
            {'type': 'reasoning', 'summary': [], 'encrypted_content': 'gAAAAnative'}]})
        self.assertEqual(body['input'][0]['encrypted_content'], 'gAAAAnative')
