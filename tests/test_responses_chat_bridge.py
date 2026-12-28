"""Responses → Chat 桥：让 Codex（只说 Responses）用上只有 chat 入口的模型。Author: Zeno Ren.

2026-12-18 实测 GHCP gemini-4-{carbon,hydrogen,neon}：只有 `/chat/completions`；工具调用、
并行工具调用、tool 结果里的图片、developer 角色、带 `__` 的工具名都可用；思考以
`reasoning_text` 流出，`reasoning_opaque` 在最后一个内容 chunk（或与 tool_calls 同 chunk）
出现。`reasoning_opaque` 回传与否、伪造与否都 200 —— 所以它只是上下文增益，跨账户
回放不会 401（与 Responses 的 encrypted_content 不同）。

流式 fixture 是生产实抓（已去掉 `copilot_usage` 计费明细），见 tests/fixtures/gemini_chat_sse/。
"""
import asyncio
import json
import os
import unittest

import responses_chat_bridge as bridge

FIXTURES = os.path.join(os.path.dirname(__file__), 'fixtures', 'gemini_chat_sse')


def fixture_chunks(name):
    with open(os.path.join(FIXTURES, name), 'rb') as fh:
        raw = fh.read()
    # 按网络上常见的切法打碎：一行被切成两半也必须能拼回来。
    return [raw[i:i + 97] for i in range(0, len(raw), 97)]


async def _agen(chunks):
    for c in chunks:
        yield c


def run_stream(name, request=None, **kw):
    request = request or {'model': 'gemini-4-neon', 'input': 'hi', 'stream': True}
    ctx = bridge.BridgeContext.from_request(request)

    async def collect():
        out = []
        async for frame in bridge.chat_sse_to_responses_sse(_agen(fixture_chunks(name)), ctx, **kw):
            out.append(frame)
        return out
    frames = asyncio.run(collect())
    events = []
    for frame in frames:
        text = frame.decode()
        assert text.endswith('\n\n'), text
        lines = text.strip().split('\n')
        assert lines[0].startswith('event: '), text
        data = json.loads(lines[1][len('data: '):])
        assert data['type'] == lines[0][len('event: '):]
        events.append(data)
    return events


def types(events):
    return [e['type'] for e in events]


CODEX_TOOLS = [
    {'type': 'function', 'name': 'exec_command', 'description': 'run', 'strict': False,
     'parameters': {'type': 'object', 'properties': {'cmd': {'type': 'string'}}, 'required': ['cmd']}},
    {'type': 'namespace', 'name': 'multi_agent_v1', 'description': 'agents', 'tools': [
        {'type': 'function', 'name': 'spawn_agent', 'description': 'spawn',
         'parameters': {'type': 'object', 'properties': {'task': {'type': 'string'}}}}]},
    {'type': 'custom', 'name': 'apply_patch', 'description': 'Use the apply_patch tool',
     'format': {'type': 'grammar', 'syntax': 'lark', 'definition': 'start: x'}},
    {'type': 'web_search', 'external_web_access': True},
]


class RequestTranslationTests(unittest.TestCase):
    def translate(self, **body):
        body.setdefault('model', 'gemini-4-neon')
        body.setdefault('input', 'hi')
        return bridge.responses_to_chat(body)

    def test_instructions_and_string_input(self):
        chat, ctx = bridge.responses_to_chat({'model': 'gemini-4-neon', 'instructions': 'Be terse.',
                                              'input': 'hello', 'stream': True})
        self.assertEqual(chat['messages'], [{'role': 'system', 'content': 'Be terse.'},
                                            {'role': 'user', 'content': 'hello'}])
        self.assertTrue(chat['stream'])
        self.assertEqual(chat['stream_options'], {'include_usage': True})

    def test_message_items_and_content_parts(self):
        chat, _ = self.translate(input=[
            {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': 'dev'}]},
            {'type': 'message', 'role': 'user', 'content': [
                {'type': 'input_text', 'text': 'look'},
                {'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA', 'detail': 'high'}]},
            {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'ok'}]},
        ])
        self.assertEqual(chat['messages'][0], {'role': 'developer', 'content': 'dev'})
        self.assertEqual(chat['messages'][1]['content'], [
            {'type': 'text', 'text': 'look'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA', 'detail': 'high'}}])
        self.assertEqual(chat['messages'][2], {'role': 'assistant', 'content': 'ok'})

    def test_tools_are_flattened_and_custom_tools_wrapped(self):
        chat, ctx = self.translate(tools=CODEX_TOOLS, tool_choice='auto', parallel_tool_calls=True)
        names = [t['function']['name'] for t in chat['tools']]
        self.assertEqual(names, ['exec_command', 'multi_agent_v1__spawn_agent', 'apply_patch'])
        custom = chat['tools'][2]['function']
        self.assertEqual(custom['parameters']['required'], ['input'])
        self.assertIn('Use the apply_patch tool', custom['description'])
        self.assertEqual(chat['tool_choice'], 'auto')
        self.assertTrue(chat['parallel_tool_calls'])
        # web_search 是托管工具，chat 上没有对应物：丢弃并记录，而不是 400 掉整个会话
        self.assertEqual(ctx.dropped_tools, ['web_search'])

    def test_tool_call_round_trip_items(self):
        chat, _ = self.translate(tools=CODEX_TOOLS, input=[
            {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'go'}]},
            {'type': 'reasoning', 'id': 'rs_1', 'summary': [], 'encrypted_content': bridge.wrap_opaque('OPAQUE-1')},
            {'type': 'function_call', 'call_id': 'c1', 'name': 'exec_command', 'arguments': '{"cmd":"ls"}'},
            {'type': 'function_call', 'call_id': 'c2', 'name': 'spawn_agent', 'namespace': 'multi_agent_v1',
             'arguments': '{"task":"x"}'},
            {'type': 'custom_tool_call', 'call_id': 'c3', 'name': 'apply_patch', 'input': '*** Begin Patch'},
            {'type': 'function_call_output', 'call_id': 'c1', 'output': 'a.py'},
            {'type': 'function_call_output', 'call_id': 'c2', 'output': [{'type': 'input_text', 'text': 'done'}]},
            {'type': 'custom_tool_call_output', 'call_id': 'c3', 'output': 'applied'},
        ])
        assistant = chat['messages'][1]
        self.assertEqual(assistant['role'], 'assistant')
        self.assertEqual(assistant['reasoning_opaque'], 'OPAQUE-1')
        self.assertEqual([c['function']['name'] for c in assistant['tool_calls']],
                         ['exec_command', 'multi_agent_v1__spawn_agent', 'apply_patch'])
        self.assertEqual(json.loads(assistant['tool_calls'][2]['function']['arguments']),
                         {'input': '*** Begin Patch'})
        self.assertEqual([m['role'] for m in chat['messages'][2:]], ['tool', 'tool', 'tool'])
        self.assertEqual(chat['messages'][3]['content'], [{'type': 'text', 'text': 'done'}])

    def test_tool_output_image_parts(self):
        chat, _ = self.translate(input=[
            {'type': 'function_call', 'call_id': 'c1', 'name': 'view_image', 'arguments': '{}'},
            {'type': 'function_call_output', 'call_id': 'c1', 'output': [
                {'type': 'input_image', 'image_url': 'data:image/png;base64,BBBB'}]}])
        self.assertEqual(chat['messages'][1]['content'],
                         [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,BBBB'}}])

    def test_reasoning_without_our_wrapper_is_dropped_not_forwarded(self):
        # 别的模型铸造的 encrypted_content（Codex 换模型后历史里会有）不是 opaque，不能当它回传
        chat, _ = self.translate(input=[
            {'type': 'reasoning', 'id': 'rs', 'summary': [], 'encrypted_content': 'gAAAAforeign'},
            {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'x'}]}])
        self.assertNotIn('reasoning_opaque', chat['messages'][0])

    def test_reasoning_effort_and_limits(self):
        chat, _ = self.translate(reasoning={'effort': 'max', 'summary': 'auto'}, max_output_tokens=900)
        self.assertEqual(chat['reasoning_effort'], 'xhigh')   # neon 上游最高 xhigh
        self.assertEqual(chat['max_tokens'], 900)
        chat, _ = bridge.responses_to_chat({'model': 'gemini-4-carbon', 'input': 'x',
                                            'reasoning': {'effort': 'xhigh'}})
        self.assertEqual(chat['reasoning_effort'], 'high')   # carbon 上游最高 high
        chat, _ = self.translate(reasoning={'effort': 'minimal'})
        self.assertEqual(chat['reasoning_effort'], 'low')
        chat, _ = self.translate(reasoning={'summary': 'auto'})
        self.assertNotIn('reasoning_effort', chat)

    def test_codex_bookkeeping_fields_are_not_forwarded(self):
        chat, _ = self.translate(store=False, include=['reasoning.encrypted_content'],
                                 prompt_cache_key='k', client_metadata={'a': 'b'}, text={'verbosity': 'low'})
        for field in ('store', 'include', 'prompt_cache_key', 'client_metadata', 'text', 'input', 'instructions'):
            self.assertNotIn(field, chat)

    def test_structured_output_maps_to_response_format(self):
        chat, _ = self.translate(text={'format': {'type': 'json_schema', 'name': 'x', 'schema': {'type': 'object'},
                                                 'strict': True}})
        self.assertEqual(chat['response_format'],
                         {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': {'type': 'object'}, 'strict': True}})

    def test_unrepresentable_requests_are_rejected_not_silently_degraded(self):
        for body in ({'previous_response_id': 'resp_1'},
                     {'input': [{'type': 'item_reference', 'id': 'x'}]},
                     {'input': [{'type': 'local_shell_call', 'call_id': 'c'}]},
                     {'tool_choice': {'type': 'web_search'}},
                     {'background': True}):
            with self.subTest(body=body), self.assertRaises(bridge.BridgeError):
                self.translate(**body)


class CodexAppCodeModeTests(unittest.TestCase):
    """Codex App 0.179（code mode）把 custom 的 `exec` 放在 `functions` namespace 里；
    namespace 名就叫 `functions` 时，回来的 custom_tool_call 不带 namespace（实测会话记录）。"""

    TOOLS = [{'type': 'namespace', 'name': 'functions', 'description': '', 'tools': [
        {'type': 'custom', 'name': 'exec', 'description': 'Run JavaScript',
         'format': {'type': 'grammar', 'syntax': 'lark', 'definition': 'start: x'}},
        {'type': 'function', 'name': 'wait', 'description': 'w', 'parameters': {'type': 'object', 'properties': {}}}]},
        {'type': 'namespace', 'name': 'collaboration', 'description': '', 'tools': [
            {'type': 'function', 'name': 'spawn_agent', 'parameters': {'type': 'object', 'properties': {}}}]}]

    def test_custom_tool_inside_namespace(self):
        chat, ctx = bridge.responses_to_chat({'model': 'gemini-4-neon', 'input': 'x', 'tools': self.TOOLS})
        names = [t['function']['name'] for t in chat['tools']]
        self.assertEqual(names, ['exec', 'wait', 'collaboration__spawn_agent'])
        self.assertEqual(chat['tools'][0]['function']['parameters']['required'], ['input'])
        self.assertEqual(ctx.tool_map['exec'], ('custom', 'exec', None))
        self.assertEqual(ctx.tool_map['wait'], ('function', 'wait', None))

    def test_history_round_trip_without_namespace(self):
        chat, _ = bridge.responses_to_chat({'model': 'gemini-4-neon', 'tools': self.TOOLS, 'input': [
            {'type': 'custom_tool_call', 'call_id': 'c1', 'name': 'exec', 'input': 'text(1)'},
            {'type': 'custom_tool_call_output', 'call_id': 'c1', 'output': [
                {'type': 'input_text', 'text': 'Script completed'}]}]})
        call = chat['messages'][0]['tool_calls'][0]['function']
        self.assertEqual((call['name'], json.loads(call['arguments'])), ('exec', {'input': 'text(1)'}))
        self.assertEqual(chat['messages'][1]['content'], [{'type': 'text', 'text': 'Script completed'}])


class StreamTranslationTests(unittest.TestCase):
    def test_text_with_reasoning(self):
        events = run_stream('text_with_reasoning.sse')
        t = types(events)
        self.assertEqual(t[0], 'response.created')
        self.assertEqual(t[1], 'response.in_progress')
        self.assertEqual(t[-1], 'response.completed')
        self.assertIn('response.reasoning_summary_text.delta', t)
        self.assertIn('response.output_text.delta', t)
        # 每个 added 都有对应 done，sequence_number 严格递增
        self.assertEqual(t.count('response.output_item.added'), t.count('response.output_item.done'))
        seq = [e['sequence_number'] for e in events]
        self.assertEqual(seq, list(range(len(seq))))
        final = events[-1]['response']
        kinds = [item['type'] for item in final['output']]
        self.assertEqual(kinds, ['reasoning', 'message'])
        reasoning, message = final['output']
        self.assertTrue(bridge.unwrap_opaque(reasoning['encrypted_content']))
        self.assertTrue(reasoning['summary'][0]['text'])
        text = ''.join(e['delta'] for e in events if e['type'] == 'response.output_text.delta')
        self.assertEqual(message['content'][0]['text'], text)
        self.assertTrue(text.strip())
        usage = final['usage']
        self.assertGreater(usage['input_tokens'], 0)
        self.assertGreater(usage['output_tokens'], 0)
        self.assertEqual(usage['total_tokens'], usage['input_tokens'] + usage['output_tokens'])
        self.assertIn('reasoning_tokens', usage['output_tokens_details'])
        self.assertEqual(final['status'], 'completed')

    def test_tool_call_with_opaque_in_same_chunk(self):
        events = run_stream('tool_call.sse')
        final = events[-1]['response']
        self.assertEqual(events[-1]['type'], 'response.completed')
        kinds = [item['type'] for item in final['output']]
        self.assertEqual(kinds, ['reasoning', 'function_call'])
        call = final['output'][1]
        self.assertEqual(call['name'], 'shell')
        self.assertTrue(call['call_id'].startswith('call_'))
        self.assertEqual(json.loads(call['arguments'])['command'], ['ls'])
        self.assertIn('response.function_call_arguments.done', types(events))

    def test_parallel_tool_calls(self):
        events = run_stream('parallel_tools.sse')
        calls = [i for i in events[-1]['response']['output'] if i['type'] == 'function_call']
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0]['call_id'], calls[1]['call_id'])
        self.assertEqual(sorted(json.loads(c['arguments'])['command'][0] for c in calls), ['ls', 'pwd'])

    def test_length_cut_is_incomplete_not_completed(self):
        events = run_stream('length_cut.sse')
        self.assertEqual(events[-1]['type'], 'response.incomplete')
        self.assertEqual(events[-1]['response']['incomplete_details'], {'reason': 'max_output_tokens'})

    def test_namespaced_and_custom_calls_are_restored(self):
        request = {'model': 'gemini-4-neon', 'input': 'x', 'stream': True, 'tools': CODEX_TOOLS}
        ctx = bridge.BridgeContext.from_request(request)
        sse = ''.join('data: ' + json.dumps(c) + '\n\n' for c in [
            {'id': 'x', 'model': 'gemini-4-neon', 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'tool_calls': [
                {'index': 0, 'id': 'call_a', 'type': 'function',
                 'function': {'name': 'multi_agent_v1__spawn_agent', 'arguments': '{"task":"t"}'}},
                {'index': 1, 'id': 'call_b', 'type': 'function',
                 'function': {'name': 'apply_patch', 'arguments': '{"input":"*** Begin'}}]}}]},
            {'id': 'x', 'choices': [{'index': 0, 'delta': {'tool_calls': [
                {'index': 1, 'function': {'arguments': ' Patch"}'}}]}}]},
            {'id': 'x', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}],
             'usage': {'prompt_tokens': 5, 'completion_tokens': 3, 'total_tokens': 8}},
        ]) + 'data: [DONE]\n\n'

        async def collect():
            return [f async for f in bridge.chat_sse_to_responses_sse(_agen([sse.encode()]), ctx)]
        events = [json.loads(f.decode().split('\n')[1][6:]) for f in asyncio.run(collect())]
        out = events[-1]['response']['output']
        self.assertEqual(out[0]['type'], 'function_call')
        self.assertEqual((out[0]['name'], out[0]['namespace']), ('spawn_agent', 'multi_agent_v1'))
        self.assertEqual(out[1]['type'], 'custom_tool_call')
        self.assertEqual(out[1]['input'], '*** Begin Patch')
        self.assertIn('response.custom_tool_call_input.done', types(events))

    def test_upstream_cut_mid_stream_fails_not_completes(self):
        raw = b''.join(fixture_chunks('text_with_reasoning.sse'))
        truncated = raw[:raw.index(b'reasoning_opaque')]  # 没有 finish_reason、没有 [DONE]
        ctx = bridge.BridgeContext.from_request({'model': 'gemini-4-neon', 'input': 'x', 'stream': True})

        async def collect():
            return [f async for f in bridge.chat_sse_to_responses_sse(_agen([truncated]), ctx)]
        events = [json.loads(f.decode().split('\n')[1][6:]) for f in asyncio.run(collect())]
        self.assertEqual(events[-1]['type'], 'response.failed')
        self.assertNotIn('response.completed', types(events))

    def test_upstream_error_frame_becomes_failed(self):
        ctx = bridge.BridgeContext.from_request({'model': 'gemini-4-neon', 'input': 'x', 'stream': True})
        sse = b'data: {"error":{"message":"boom","code":"server_error"}}\n\n'

        async def collect():
            return [f async for f in bridge.chat_sse_to_responses_sse(_agen([sse]), ctx)]
        events = [json.loads(f.decode().split('\n')[1][6:]) for f in asyncio.run(collect())]
        self.assertEqual(events[-1]['type'], 'response.failed')
        self.assertIn('boom', events[-1]['response']['error']['message'])


class EventConsistencyTests(unittest.TestCase):
    """客户端按 output_index 组装输出：流里的索引、added/done 配对、终态快照的顺序必须一致。"""

    def check(self, events):
        added = {e['output_index']: e['item']['type'] for e in events if e['type'] == 'response.output_item.added'}
        done = {e['output_index']: e['item'] for e in events if e['type'] == 'response.output_item.done'}
        self.assertEqual(sorted(added), list(range(len(added))), 'indexes are dense from 0')
        self.assertEqual(set(added), set(done))
        final = events[-1]['response']['output']
        self.assertEqual([i['type'] for i in final], [added[i] for i in sorted(added)])
        self.assertEqual([i['id'] for i in final], [done[i]['id'] for i in sorted(done)])
        for e in events:
            if 'item_id' in e:
                self.assertEqual(done[e['output_index']]['id'], e['item_id'])
        # 一个项的 done 之后不能再有它的 delta
        closed = set()
        for e in events:
            if e['type'] == 'response.output_item.done':
                closed.add(e['output_index'])
            elif 'output_index' in e and e['type'] != 'response.output_item.added':
                self.assertNotIn(e['output_index'], closed, e['type'])

    def test_all_fixtures(self):
        for name in ('text_with_reasoning.sse', 'tool_call.sse', 'parallel_tools.sse', 'length_cut.sse'):
            with self.subTest(name=name):
                self.check(run_stream(name))


class BufferedTranslationTests(unittest.TestCase):
    def test_non_stream_chat_json_to_response(self):
        chat = {'id': 'x', 'model': 'gemini-4-neon', 'created': 1,
                'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'message': {
                    'role': 'assistant', 'content': 'Let me check.', 'reasoning_text': 'thinking',
                    'reasoning_opaque': 'OPQ', 'tool_calls': [{'id': 'call_1', 'type': 'function',
                     'function': {'name': 'exec_command', 'arguments': '{"cmd":"ls"}'}}]}}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 14,
                          'reasoning_tokens': 2, 'prompt_tokens_details': {'cached_tokens': 3}}}
        ctx = bridge.BridgeContext.from_request({'model': 'gemini-4-neon', 'input': 'x'})
        resp = bridge.chat_json_to_response(chat, ctx)
        self.assertEqual(resp['object'], 'response')
        self.assertEqual(resp['status'], 'completed')
        self.assertEqual([i['type'] for i in resp['output']], ['reasoning', 'message', 'function_call'])
        self.assertEqual(bridge.unwrap_opaque(resp['output'][0]['encrypted_content']), 'OPQ')
        self.assertEqual(resp['output_text'], 'Let me check.')
        self.assertEqual(resp['usage']['input_tokens_details'], {'cached_tokens': 3})
        self.assertEqual(resp['usage']['output_tokens_details'], {'reasoning_tokens': 2})


class MultiTurnRoundTripTests(unittest.TestCase):
    """第 N 轮的输出项作为第 N+1 轮的 input 回来时，必须还原成上游认识的形状。"""

    def test_streamed_output_replays_as_chat_history(self):
        events = run_stream('tool_call.sse')
        output = events[-1]['response']['output']
        call = next(i for i in output if i['type'] == 'function_call')
        chat, _ = bridge.responses_to_chat({'model': 'gemini-4-neon', 'input': [
            {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'ls'}]},
            *output,
            {'type': 'function_call_output', 'call_id': call['call_id'], 'output': 'a.py'}]})
        assistant = chat['messages'][1]
        self.assertEqual(assistant['tool_calls'][0]['id'], call['call_id'])
        self.assertTrue(assistant['reasoning_opaque'])
        self.assertEqual(chat['messages'][2], {'role': 'tool', 'tool_call_id': call['call_id'], 'content': 'a.py'})


class SelectionTests(unittest.TestCase):
    def test_only_verified_models_by_default(self):
        self.assertTrue(bridge.should_bridge('gemini-4-neon', enabled=bridge.DEFAULT_MODELS))
        self.assertTrue(bridge.should_bridge('Gemini-4-Hydrogen', enabled=bridge.DEFAULT_MODELS))
        for model in ('gpt-6.2-sol', 'grok-4.7', 'gemini-3.8-flash', ''):
            with self.subTest(model=model):
                self.assertFalse(bridge.should_bridge(model, enabled=bridge.DEFAULT_MODELS))
        self.assertFalse(bridge.should_bridge('gemini-4-neon', enabled=frozenset()))


if __name__ == '__main__':
    unittest.main()


class RouteIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """`/v1/responses` 上的桥接模型走完整的 chat 路由（策略、fallback、计价都在那里）。"""

    async def asyncSetUp(self):
        import main
        from unittest.mock import patch
        self.main = main
        self.calls = []
        raw = b''.join(fixture_chunks('tool_call.sse'))

        async def fake_route(body, stream, api_type, **kw):
            self.calls.append((api_type, stream, body))
            if stream:
                async def gen():
                    yield raw
                return main.StreamingResponse(gen(), media_type='text/event-stream',
                                              headers={'x-request-id': 'rid-1'})
            chat = {'id': 'x', 'model': body['model'], 'choices': [{'index': 0, 'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': 'hi'}}],
                    'usage': {'prompt_tokens': 3, 'completion_tokens': 1, 'total_tokens': 4}}
            return main.JSONResponse(chat, headers={'x-request-id': 'rid-1'})
        p = patch.object(main, '_route_openai', fake_route)
        p.start()
        self.addAsyncCleanup(p.stop) if hasattr(self, 'addAsyncCleanup') else self.addCleanup(p.stop)

    async def body_of(self, response):
        chunks = []
        async for c in response.body_iterator:
            chunks.append(c if isinstance(c, bytes) else c.encode())
        return b''.join(chunks).decode()

    async def test_streaming_goes_through_chat_route_and_is_translated(self):
        resp = await self.main._route_openai_responses(
            {'model': 'gemini-4-neon', 'input': 'ls', 'stream': True, 'tools': CODEX_TOOLS,
             'reasoning': {'effort': 'ultra'}}, True)
        api_type, stream, chat = self.calls[0]
        self.assertEqual((api_type, stream), ('chat', True))
        self.assertEqual(chat['reasoning_effort'], 'xhigh')
        self.assertIn('messages', chat)
        self.assertEqual(resp.headers.get('x-lb-protocol-bridge'), 'responses-to-chat')
        self.assertEqual(resp.headers.get('x-request-id'), 'rid-1')
        text = await self.body_of(resp)
        self.assertIn('event: response.completed', text)
        self.assertNotIn('[DONE]', text)

    async def test_non_streaming_returns_a_response_object(self):
        resp = await self.main._route_openai_responses({'model': 'gemini-4-neon', 'input': 'hi'}, False)
        payload = json.loads(resp.body)
        self.assertEqual(payload['object'], 'response')
        self.assertEqual(payload['output_text'], 'hi')
        self.assertEqual(payload['usage']['total_tokens'], 4)

    async def test_untranslatable_request_is_400_before_any_upstream_call(self):
        from fastapi import HTTPException
        with self.assertRaises(HTTPException) as cm:
            await self.main._route_openai_responses(
                {'model': 'gemini-4-neon', 'input': 'x', 'previous_response_id': 'resp_1'}, False)
        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(cm.exception.detail['error']['code'], 'unsupported_for_bridged_model')
        self.assertEqual(self.calls, [])

    async def test_other_models_are_untouched(self):
        await self.main._route_openai_responses({'model': 'gpt-6.2-sol', 'input': 'x'}, False)
        self.assertEqual(self.calls[0][0], 'responses')

    async def test_disabled_by_env_means_native_route(self):
        from unittest.mock import patch
        with patch.object(self.main, 'RESPONSES_CHAT_BRIDGE_MODELS', frozenset()):
            await self.main._route_openai_responses({'model': 'gemini-4-neon', 'input': 'x'}, False)
        self.assertEqual(self.calls[0][0], 'responses')

    async def test_upstream_error_before_stream_propagates(self):
        from fastapi import HTTPException
        from unittest.mock import patch

        async def failing(body, stream, api_type, **kw):
            raise HTTPException(status_code=503, detail={'error': {'code': 'endpoint_unavailable', 'message': 'x'}})
        with patch.object(self.main, '_route_openai', failing):
            with self.assertRaises(HTTPException) as cm:
                await self.main._route_openai_responses({'model': 'gemini-4-neon', 'input': 'x', 'stream': True}, True)
        self.assertEqual(cm.exception.status_code, 503)


class CatalogTests(unittest.TestCase):
    def test_bridged_models_advertise_the_responses_entry(self):
        import main
        for model in ('gemini-4-carbon', 'gemini-4-hydrogen', 'gemini-4-neon'):
            self.assertIn(main.RESPONSES_ENTRY_POINT, main.OPENAI_COMPAT_DEFAULT_MODELS[model])
            self.assertIn(main.CHAT_ENTRY_POINT, main.OPENAI_COMPAT_DEFAULT_MODELS[model])

    def test_codex_seed_has_real_upstream_metadata(self):
        import codex_catalog
        seed = codex_catalog._seed()
        expected = {'gemini-4-carbon': (264000, ['low', 'medium', 'high']),
                    'gemini-4-hydrogen': (1048576, ['low', 'medium', 'high', 'xhigh']),
                    'gemini-4-neon': (265536, ['low', 'medium', 'high', 'xhigh'])}
        for model, (window, levels) in expected.items():
            with self.subTest(model=model):
                entry = seed[model]
                self.assertEqual(entry['context_window'], window)
                self.assertEqual([l['effort'] for l in entry['supported_reasoning_levels']], levels)
                self.assertIn(entry['default_reasoning_level'], levels)
    def test_gemini_entries_only_change_parse_safe_fields(self):
        # 2026-12-18 生产：apply_patch_tool_type 改成 "function" 等让 Codex Desktop 0.179
        # 解析整份 models 失败（`failed to decode models response`，位置正落在 gemini 条目末尾），
        # App 丢弃整份列表回落旧缓存，连 grok-4.7 也消失。只允许改这些字段，其余与模板逐字段一致。
        import codex_catalog
        seed = codex_catalog._seed()
        allowed = {'slug', 'display_name', 'description', 'context_window', 'max_context_window',
                   'supported_reasoning_levels', 'default_reasoning_level', 'priority', 'upgrade',
                   'service_tiers', 'additional_speed_tiers', 'experimental_supported_tools'}
        for model in ('gemini-4-carbon', 'gemini-4-hydrogen', 'gemini-4-neon'):
            with self.subTest(model=model):
                changed = {k for k in seed[model] if seed[model][k] != seed['gpt-5.6-luna'].get(k)}
                self.assertLessEqual(changed, allowed)
                self.assertEqual(set(seed[model]), set(seed['gpt-5.6-luna']))

    def test_bridged_models_reach_the_codex_catalog(self):
        import codex_catalog
        import main
        routable = {m: main.OPENAI_COMPAT_DEFAULT_MODELS[m] for m in ('gemini-4-neon', 'gpt-6.2-sol')}
        slugs = [e['slug'] for e in codex_catalog.build(routable, '0.176.0')]
        self.assertIn('gemini-4-neon', slugs)


class ReviewRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_closing_before_first_frame_releases_upstream(self):
        import main
        from unittest.mock import patch
        closed = []

        class Source:
            def __aiter__(self): return self
            async def __anext__(self): raise StopAsyncIteration
            async def aclose(self): closed.append(True)

        async def fake_route(body, stream, api_type, **kw):
            r = main.StreamingResponse(iter([]), media_type='text/event-stream')
            r.body_iterator = Source()
            return r
        with patch.object(main, '_route_openai', fake_route):
            resp = await main._route_openai_responses({'model': 'gemini-4-neon', 'input': 'x', 'stream': True}, True)
        await resp.body_iterator.aclose()   # 客户端在第一帧之前断开
        self.assertTrue(closed)

    def test_opaque_reaches_the_reasoning_done_event(self):
        for name in ('tool_call.sse', 'text_with_reasoning.sse', 'parallel_tools.sse'):
            with self.subTest(name=name):
                done = [e['item'] for e in run_stream(name)
                        if e['type'] == 'response.output_item.done' and e['item']['type'] == 'reasoning']
                self.assertTrue(bridge.unwrap_opaque(done[0].get('encrypted_content')))

    def test_unknown_finish_reason_is_failed(self):
        ctx = bridge.BridgeContext.from_request({'model': 'gemini-4-neon', 'input': 'x', 'stream': True})
        sse = (b'data: {"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":"error"}]}\n\n'
               b'data: [DONE]\n\n')

        async def collect():
            return [f async for f in bridge.chat_sse_to_responses_sse(_agen([sse]), ctx)]
        last = json.loads(asyncio.run(collect())[-1].decode().split('\n')[1][6:])
        self.assertEqual(last['type'], 'response.failed')
