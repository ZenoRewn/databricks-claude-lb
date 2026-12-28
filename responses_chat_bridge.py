"""Responses → Chat Completions bridge, for clients that only speak Responses.

Author: Zeno Ren

Codex 只调 `/v1/responses`；GHCP 的 gemini-4-* 只开 `/chat/completions`（2026-12-18 实测
`/responses` 回 400 «does not support Responses API»）。这个模块把一次 Responses 请求翻译成
Chat 请求，再把上游 Chat 的流（或 JSON）翻译回 Responses 事件序列。

边界（全部有测试钉住，见 tests/test_responses_chat_bridge.py）：

- **不发明状态**：`previous_response_id` / `item_reference` / `background` 直接拒绝
  （BridgeError → 400）。Codex 本来就不用它们（GHCP 不支持 previous_response_id）。
- **托管工具（web_search 等）在 chat 上没有对应物**，从工具表里丢掉并记录，不让整个会话
  400 —— Codex 每个请求都带它。显式 `tool_choice` 指向托管工具则拒绝。
- **`reasoning_opaque` 包进 reasoning 项的 `encrypted_content`**，带前缀识别：只有我们自己
  包的才解回去；别的模型铸造的 encrypted_content（Codex 中途换模型时历史里会有）丢弃。
  实测上游对缺失 / 伪造的 opaque 都回 200，所以这是上下文增益，不是正确性依赖。
- **终态如实**：`length` → `response.incomplete`；上游流在终止前断开或给出 error 帧 →
  `response.failed`。没有 finish_reason 就绝不发 `response.completed`。
- **工具名**：namespace 工具展平为 `ns__name`，custom（freeform）工具包成只有一个
  `input` 字符串参数的函数；回来时按请求里的工具表精确还原，不靠猜。
"""
from __future__ import annotations

import base64
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

import codex_request_compat

# 2026-12-18 实测可用（GHCP business seat），档位取自上游 /models 的
# capabilities.supports.reasoning_effort。
DEFAULT_MODELS = frozenset({'gemini-4-carbon', 'gemini-4-hydrogen', 'gemini-4-neon'})
EFFORT_LEVELS = {
    'gemini-4-carbon': ('low', 'medium', 'high'),
    'gemini-4-hydrogen': ('low', 'medium', 'high', 'xhigh'),
    'gemini-4-neon': ('low', 'medium', 'high', 'xhigh'),
}
_EFFORT_SCALE = ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra')

NAMESPACE_SEPARATOR = '__'
_OPAQUE_PREFIX = codex_request_compat.BRIDGE_OPAQUE_PREFIX
# Responses 请求里 chat 没有对应物、且对语义无影响的字段：不转发。
_IGNORED_FIELDS = frozenset({
    'model', 'input', 'instructions', 'tools', 'tool_choice', 'parallel_tool_calls', 'reasoning',
    'max_output_tokens', 'stream', 'store', 'include', 'prompt_cache_key', 'client_metadata',
    'text', 'metadata', 'user', 'safety_identifier', 'service_tier', 'truncation',
    'prompt_cache_retention', 'stream_options',
})
_PASSTHROUGH_FIELDS = ('temperature', 'top_p')
_REJECTED_FIELDS = ('previous_response_id', 'background', 'conversation', 'prompt')
_HOSTED_TOOL_TYPES = frozenset({'web_search', 'web_search_preview', 'file_search', 'code_interpreter',
                                'image_generation', 'computer_use_preview', 'local_shell', 'mcp',
                                'tool_search'})


class BridgeError(ValueError):
    """请求里有 Chat 无法表达的东西。调用方映射成 400。"""


def should_bridge(model, *, enabled=DEFAULT_MODELS) -> bool:
    return isinstance(model, str) and model.strip().lower() in enabled


def wrap_opaque(value: str) -> str:
    return _OPAQUE_PREFIX + base64.b64encode(value.encode()).decode()


def unwrap_opaque(value) -> Optional[str]:
    if not isinstance(value, str) or not value.startswith(_OPAQUE_PREFIX):
        return None
    try:
        return base64.b64decode(value[len(_OPAQUE_PREFIX):], validate=True).decode()
    except Exception:
        return None


@dataclass
class BridgeContext:
    model: str
    stream: bool
    # chat 函数名 → ('function', name, namespace) / ('custom', name, None)
    tool_map: dict = field(default_factory=dict)
    dropped_tools: list = field(default_factory=list)
    response_id: str = field(default_factory=lambda: 'resp_' + uuid.uuid4().hex)
    created_at: int = field(default_factory=lambda: int(time.time()))
    request_echo: dict = field(default_factory=dict)

    @classmethod
    def from_request(cls, body: dict) -> 'BridgeContext':
        ctx = cls(model=str(body.get('model') or ''), stream=bool(body.get('stream')))
        _build_tools(body.get('tools'), ctx)
        ctx.request_echo = {k: body[k] for k in ('instructions', 'tool_choice', 'parallel_tool_calls',
                                                 'reasoning', 'max_output_tokens', 'temperature', 'top_p')
                            if k in body}
        return ctx


# ---- request ---------------------------------------------------------------

# OpenAI 的默认命名空间。Codex App 0.179（code mode）把工具放在 `functions` namespace 里，
# 而回来的调用**不带** namespace（实测会话记录）—— 所以它的成员按顶层工具命名。
DEFAULT_NAMESPACE = 'functions'


def _build_tools(tools, ctx: BridgeContext) -> list:
    out = []
    if tools is None:
        return out
    if not isinstance(tools, list):
        raise BridgeError('tools must be a list')
    for tool in tools:
        if not isinstance(tool, dict):
            raise BridgeError('tools entries must be objects')
        if tool.get('type') == 'namespace':
            namespace = _require_name(tool.get('name'))
            for inner in tool.get('tools') or []:
                if not isinstance(inner, dict):
                    raise BridgeError(f'namespace {namespace!r}: tool entries must be objects')
                _add_tool(inner, None if namespace == DEFAULT_NAMESPACE else namespace, out, ctx)
        else:
            _add_tool(tool, None, out, ctx)
    return out


def _add_tool(tool, namespace, out, ctx):
    kind = tool.get('type')
    if kind == 'function':
        out.append(_function_tool(tool, tool.get('name'), namespace, ctx))
    elif kind == 'custom':
        name = _require_name(tool.get('name'))
        chat_name = f'{namespace}{NAMESPACE_SEPARATOR}{name}' if namespace else name
        fmt = tool.get('format') or {}
        hint = ''
        if isinstance(fmt, dict) and fmt.get('type') == 'grammar':
            hint = (f"\n\nThe `input` argument is free-form text that must follow this "
                    f"{fmt.get('syntax', 'grammar')} grammar:\n{fmt.get('definition', '')}")
        _register(ctx, chat_name, ('custom', name, namespace))
        out.append({'type': 'function', 'function': {
            'name': chat_name,
            'description': (tool.get('description') or '') + hint,
            'parameters': {'type': 'object', 'properties': {'input': {
                'type': 'string', 'description': 'The raw tool input.'}},
                'required': ['input'], 'additionalProperties': False}}})
    elif kind in _HOSTED_TOOL_TYPES:
        ctx.dropped_tools.append(kind)
    else:
        raise BridgeError(f'unsupported tool type: {kind!r}')


def _require_name(name) -> str:
    if not isinstance(name, str) or not name:
        raise BridgeError('tool name must be a non-empty string')
    return name


def _register(ctx, chat_name, target):
    if chat_name in ctx.tool_map and ctx.tool_map[chat_name] != target:
        raise BridgeError(f'tool name collision after flattening: {chat_name!r}')
    ctx.tool_map[chat_name] = target


def _function_tool(tool, name, namespace, ctx) -> dict:
    name = _require_name(name)
    chat_name = f'{namespace}{NAMESPACE_SEPARATOR}{name}' if namespace else name
    _register(ctx, chat_name, ('function', name, namespace))
    fn = {'name': chat_name, 'parameters': tool.get('parameters') or {'type': 'object', 'properties': {}}}
    if tool.get('description'):
        fn['description'] = tool['description']
    if isinstance(tool.get('strict'), bool):
        fn['strict'] = tool['strict']
    return {'type': 'function', 'function': fn}


def _chat_name_for_call(item) -> str:
    name = _require_name(item.get('name'))
    ns = item.get('namespace')
    return f'{ns}{NAMESPACE_SEPARATOR}{name}' if ns and ns != DEFAULT_NAMESPACE else name


def _content_parts(content, *, for_tool=False):
    """Responses content → chat content（字符串或 parts 列表）。"""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise BridgeError('content must be a string or a list')
    parts = []
    for part in content:
        if not isinstance(part, dict):
            raise BridgeError('content parts must be objects')
        kind = part.get('type')
        if kind in ('input_text', 'output_text', 'text', 'summary_text'):
            parts.append({'type': 'text', 'text': str(part.get('text') or '')})
        elif kind == 'refusal':
            parts.append({'type': 'text', 'text': str(part.get('refusal') or '')})
        elif kind == 'input_image':
            url = part.get('image_url')
            if not isinstance(url, str):
                raise BridgeError('input_image without image_url is not supported (file_id cannot be resolved)')
            image = {'url': url}
            if part.get('detail') in ('low', 'high', 'auto'):
                image['detail'] = part['detail']
            parts.append({'type': 'image_url', 'image_url': image})
        else:
            raise BridgeError(f'unsupported content part: {kind!r}')
    if all(p['type'] == 'text' for p in parts) and not for_tool:
        return ''.join(p['text'] for p in parts) if len(parts) != 1 else parts[0]['text']
    return parts


def _tool_output(output):
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return _content_parts(output, for_tool=True)
    return json.dumps(output, ensure_ascii=False)


def _map_effort(model, reasoning) -> Optional[str]:
    if not isinstance(reasoning, dict):
        return None
    effort = reasoning.get('effort')
    if not isinstance(effort, str) or effort not in _EFFORT_SCALE:
        return None
    allowed = EFFORT_LEVELS.get(model.lower()) or ('low', 'medium', 'high')
    if effort in allowed:
        return effort
    rank = _EFFORT_SCALE.index(effort)
    below = [e for e in allowed if _EFFORT_SCALE.index(e) < rank]
    return below[-1] if below else allowed[0]


def responses_to_chat(body: dict) -> tuple:
    """返回 (chat_body, BridgeContext)。不能表达就抛 BridgeError。"""
    if not isinstance(body, dict):
        raise BridgeError('body must be an object')
    for name in _REJECTED_FIELDS:
        if body.get(name) not in (None, False):
            raise BridgeError(f'{name} is not supported for this model')
    # Codex App 的 additional_tools / agent_message / custom_tool_call 等先降成普通形状；
    # 桥自己的工具表与历史翻译只需理解 function 与 namespace。
    try:
        body, compat_ctx = codex_request_compat.normalize(body, keep_bridge_opaque=True)
    except codex_request_compat.CompatError as e:
        raise BridgeError(str(e)) from e
    ctx = BridgeContext.from_request(body)
    # 规范化之后工具都是 function，原始身份（custom / namespace）以 compat 的表为准。
    ctx.tool_map.update(compat_ctx.tool_map)
    ctx.dropped_tools = list(compat_ctx.dropped_tools)
    model = ctx.model
    chat: dict = {'model': model}

    messages = []
    if isinstance(body.get('instructions'), str) and body['instructions']:
        messages.append({'role': 'system', 'content': body['instructions']})
    items = body.get('input')
    if isinstance(items, str):
        messages.append({'role': 'user', 'content': items})
    elif isinstance(items, list):
        _append_items(items, messages)
    elif items is not None:
        raise BridgeError('input must be a string or a list')
    chat['messages'] = messages

    tools = _build_tools(body.get('tools'), BridgeContext(model=model, stream=False))
    if tools:
        chat['tools'] = tools
    choice = body.get('tool_choice')
    if choice is not None:
        chat['tool_choice'] = _map_tool_choice(choice)
    if isinstance(body.get('parallel_tool_calls'), bool) and tools:
        chat['parallel_tool_calls'] = body['parallel_tool_calls']
    effort = _map_effort(model, body.get('reasoning'))
    if effort:
        chat['reasoning_effort'] = effort
    if isinstance(body.get('max_output_tokens'), int) and body['max_output_tokens'] > 0:
        chat['max_tokens'] = body['max_output_tokens']
    for name in _PASSTHROUGH_FIELDS:
        if body.get(name) is not None:
            chat[name] = body[name]
    fmt = (body.get('text') or {}).get('format') if isinstance(body.get('text'), dict) else None
    if isinstance(fmt, dict) and fmt.get('type') == 'json_schema':
        schema = {k: fmt[k] for k in ('name', 'schema', 'strict', 'description') if k in fmt}
        chat['response_format'] = {'type': 'json_schema', 'json_schema': schema}
    elif isinstance(fmt, dict) and fmt.get('type') == 'json_object':
        chat['response_format'] = {'type': 'json_object'}
    if body.get('stream'):
        chat['stream'] = True
        chat['stream_options'] = {'include_usage': True}
    return chat, ctx


def _map_tool_choice(choice):
    if choice in ('auto', 'none', 'required'):
        return choice
    if isinstance(choice, dict):
        kind = choice.get('type')
        if kind == 'function':
            return {'type': 'function', 'function': {'name': _chat_name_for_call(choice)}}
        if kind == 'custom':
            return {'type': 'function', 'function': {'name': _require_name(choice.get('name'))}}
        if kind == 'allowed_tools' and choice.get('mode') in ('auto', 'required'):
            return choice['mode']
    raise BridgeError(f'unsupported tool_choice: {choice!r}')


def _append_items(items, messages):
    pending_opaque = None
    current = None   # 正在累积 tool_calls 的 assistant 消息
    seen_calls = set()
    deferred = []   # 孤儿 tool 结果，等当前 tool 批次结束再输出

    def emit_deferred():
        while deferred:
            messages.append(deferred.pop(0))

    def flush():
        nonlocal current
        current = None

    def assistant():
        nonlocal current, pending_opaque
        if current is None:
            current = {'role': 'assistant', 'content': None}
            messages.append(current)
        if pending_opaque and 'reasoning_opaque' not in current:
            current['reasoning_opaque'] = pending_opaque
            pending_opaque = None
        return current

    for item in items:
        if not isinstance(item, dict):
            raise BridgeError('input items must be objects')
        kind = item.get('type') or ('message' if 'role' in item else None)
        if kind not in ('function_call_output', 'custom_tool_call_output'):
            emit_deferred()
        if kind == 'message':
            role = item.get('role')
            if role not in ('user', 'system', 'developer', 'assistant'):
                raise BridgeError(f'unsupported message role: {role!r}')
            content = _content_parts(item.get('content'))
            if role == 'assistant':
                msg = assistant()
                text = content if isinstance(content, str) else ''.join(
                    p.get('text', '') for p in content if p.get('type') == 'text')
                msg['content'] = (msg['content'] or '') + text
                if msg.get('tool_calls'):
                    flush()
            else:
                flush()
                messages.append({'role': role, 'content': content})
        elif kind == 'reasoning':
            opaque = unwrap_opaque(item.get('encrypted_content'))
            if opaque:
                if current is not None and 'reasoning_opaque' not in current and not current.get('tool_calls') \
                        and not current.get('content'):
                    current['reasoning_opaque'] = opaque
                else:
                    flush()
                    pending_opaque = opaque
        elif kind in ('function_call', 'custom_tool_call'):
            msg = assistant()
            if kind == 'function_call':
                args = item.get('arguments')
                args = args if isinstance(args, str) else json.dumps(args or {})
            else:
                args = json.dumps({'input': item.get('input') or ''}, ensure_ascii=False)
            call_id = item.get('call_id')
            if not isinstance(call_id, str) or not call_id:
                raise BridgeError(f'{kind} without call_id')
            seen_calls.add(call_id)
            msg.setdefault('tool_calls', []).append({
                'id': call_id, 'type': 'function',
                'function': {'name': _chat_name_for_call(item), 'arguments': args}})
        elif kind in ('function_call_output', 'custom_tool_call_output'):
            flush()
            call_id = item.get('call_id')
            if not isinstance(call_id, str) or not call_id:
                raise BridgeError(f'{kind} without call_id')
            if call_id not in seen_calls:
                # 被截断 / 压缩过的历史里，结果可能没有对应的调用。Gemini 对这种 tool 消息回 400
                # «Tool name is required»，所以降成普通文本，内容不丢；延后到当前 tool 批次之后，
                # 不能插在 tool_calls 与其 tool 消息中间。
                output = _tool_output(item.get('output'))
                text = output if isinstance(output, str) else ''.join(
                    p.get('text', '') for p in output if p.get('type') == 'text')
                deferred.append({'role': 'user', 'content': f'[tool output for {call_id}]\n{text}'})
                continue
            messages.append({'role': 'tool', 'tool_call_id': call_id,
                             'content': _tool_output(item.get('output'))})
        else:
            raise BridgeError(f'unsupported input item type: {kind!r}')
    emit_deferred()


# ---- response --------------------------------------------------------------

def _usage(chat_usage) -> dict:
    u = chat_usage if isinstance(chat_usage, dict) else {}
    inp = int(u.get('prompt_tokens') or 0)
    out = int(u.get('completion_tokens') or 0)
    reasoning = u.get('reasoning_tokens')
    if reasoning is None:
        reasoning = (u.get('completion_tokens_details') or {}).get('reasoning_tokens')
    cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
    return {'input_tokens': inp, 'input_tokens_details': {'cached_tokens': int(cached)},
            'output_tokens': out, 'output_tokens_details': {'reasoning_tokens': int(reasoning or 0)},
            'total_tokens': inp + out}


def _restore_call(ctx: BridgeContext, call_id, chat_name, arguments, item_id) -> dict:
    kind, name, namespace = ctx.tool_map.get(chat_name, ('function', chat_name, None))
    if kind == 'custom':
        try:
            parsed = json.loads(arguments or '{}')
            text = parsed.get('input') if isinstance(parsed, dict) else None
        except ValueError:
            text = None
        item = {'type': 'custom_tool_call', 'id': item_id, 'status': 'completed', 'call_id': call_id,
                'name': name, 'input': text if isinstance(text, str) else (arguments or '')}
        if namespace:
            item['namespace'] = namespace
        return item
    item = {'type': 'function_call', 'id': item_id, 'status': 'completed', 'call_id': call_id,
            'name': name, 'arguments': arguments or ''}
    if namespace:
        item['namespace'] = namespace
    return item


def _envelope(ctx: BridgeContext, status, output, usage=None, error=None, incomplete=None) -> dict:
    resp = {'id': ctx.response_id, 'object': 'response', 'created_at': ctx.created_at, 'status': status,
            'model': ctx.model, 'output': output, 'error': error, 'incomplete_details': incomplete,
            'usage': usage, **ctx.request_echo}
    if status != 'in_progress':
        resp['output_text'] = ''.join(c.get('text', '') for i in output if i.get('type') == 'message'
                                      for c in i.get('content', []) if c.get('type') == 'output_text')
    return resp


_SUCCESS_FINISH = frozenset({'stop', 'tool_calls', 'function_call'})


def _terminal(finish, usage):
    if finish not in _SUCCESS_FINISH and finish not in ('length', 'content_filter'):
        return 'failed', None
    if finish == 'length':
        return 'incomplete', {'reason': 'max_output_tokens'}
    if finish == 'content_filter':
        return 'incomplete', {'reason': 'content_filter'}
    return 'completed', None


def chat_json_to_response(chat: dict, ctx: BridgeContext) -> dict:
    choice = ((chat or {}).get('choices') or [{}])[0]
    message = choice.get('message') or {}
    output = []
    if message.get('reasoning_text') or message.get('reasoning_opaque'):
        item = {'type': 'reasoning', 'id': 'rs_' + uuid.uuid4().hex, 'summary': []}
        if message.get('reasoning_text'):
            item['summary'] = [{'type': 'summary_text', 'text': message['reasoning_text']}]
        if message.get('reasoning_opaque'):
            item['encrypted_content'] = wrap_opaque(message['reasoning_opaque'])
        output.append(item)
    if message.get('content'):
        output.append({'type': 'message', 'id': 'msg_' + uuid.uuid4().hex, 'status': 'completed',
                       'role': 'assistant', 'content': [{'type': 'output_text', 'text': message['content'],
                                                         'annotations': []}]})
    for call in message.get('tool_calls') or []:
        fn = call.get('function') or {}
        output.append(_restore_call(ctx, call.get('id') or 'call_' + uuid.uuid4().hex, fn.get('name'),
                                    fn.get('arguments'), 'fc_' + uuid.uuid4().hex))
    finish = choice.get('finish_reason')
    if finish is None:
        return _envelope(ctx, 'failed', output, _usage(chat.get('usage')),
                         error={'code': 'server_error', 'message': 'upstream response has no finish_reason'})
    status, incomplete = _terminal(finish, chat.get('usage'))
    if status == 'failed':
        return _envelope(ctx, 'failed', output, _usage(chat.get('usage')), error={
            'code': 'upstream_finish_reason', 'message': f'unexpected upstream finish_reason {finish!r}'})
    return _envelope(ctx, status, output, _usage(chat.get('usage')), incomplete=incomplete)


class _Emitter:
    def __init__(self):
        self.seq = 0

    def __call__(self, event_type, **payload) -> bytes:
        data = {'type': event_type, 'sequence_number': self.seq, **payload}
        self.seq += 1
        return f'event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'.encode()


async def _sse_payloads(chunks: AsyncIterator[bytes]):
    """上游字节流 → 每个 `data:` 的载荷字符串（跨 chunk 拼行）。"""
    buffer = b''
    async for chunk in chunks:
        buffer += chunk
        while b'\n' in buffer:
            line, buffer = buffer.split(b'\n', 1)
            line = line.strip()
            if line.startswith(b'data:'):
                yield line[5:].strip().decode('utf-8')
    tail = buffer.strip()
    if tail.startswith(b'data:'):
        yield tail[5:].strip().decode('utf-8')


async def chat_sse_to_responses_sse(chunks: AsyncIterator[bytes], ctx: BridgeContext, *, on_usage=None):
    """上游 chat SSE → Responses SSE（`event:` + `data:` 帧）。"""
    emit = _Emitter()
    output = []                    # 已完成的 (output_index, item)；终态按索引排序
    yield emit('response.created', response=_envelope(ctx, 'in_progress', []))
    yield emit('response.in_progress', response=_envelope(ctx, 'in_progress', []))

    reasoning = None               # {'item': ..., 'index': n, 'text': str}
    message = None                 # {'item': ..., 'index': n, 'text': str}
    calls = {}                     # chat index -> {'index': n, 'id', 'call_id', 'name', 'args'}
    opaque = None
    finish = None
    usage = None
    error = None

    def next_index():
        return len(output) + (reasoning is not None) + (message is not None) + len(calls)

    def close_reasoning():
        nonlocal reasoning
        if reasoning is None:
            return []
        frames = []
        item, idx = reasoning['item'], reasoning['index']
        if reasoning['text']:
            frames.append(emit('response.reasoning_summary_text.done', item_id=item['id'], output_index=idx,
                               summary_index=0, text=reasoning['text']))
            part = {'type': 'summary_text', 'text': reasoning['text']}
            frames.append(emit('response.reasoning_summary_part.done', item_id=item['id'], output_index=idx,
                               summary_index=0, part=part))
            item['summary'] = [part]
        output.append((idx, item))
        reasoning = None
        return frames + [emit('response.output_item.done', output_index=idx, item=item)]

    def close_message():
        nonlocal message
        if message is None:
            return []
        item, idx = message['item'], message['index']
        part = {'type': 'output_text', 'text': message['text'], 'annotations': []}
        item['content'] = [part]
        item['status'] = 'completed'
        frames = [emit('response.output_text.done', item_id=item['id'], output_index=idx, content_index=0,
                       text=message['text']),
                  emit('response.content_part.done', item_id=item['id'], output_index=idx, content_index=0,
                       part=part),
                  emit('response.output_item.done', output_index=idx, item=item)]
        output.append((idx, item))
        message = None
        return frames

    def close_calls():
        frames = []
        for key in sorted(calls):
            c = calls.pop(key)
            item = _restore_call(ctx, c['call_id'], c['name'], c['args'], c['id'])
            if item['type'] == 'custom_tool_call':
                frames.append(emit('response.custom_tool_call_input.done', item_id=c['id'],
                                   output_index=c['index'], input=item['input']))
            else:
                frames.append(emit('response.function_call_arguments.done', item_id=c['id'],
                                   output_index=c['index'], arguments=item['arguments']))
            frames.append(emit('response.output_item.done', output_index=c['index'], item=item))
            output.append((c['index'], item))
        return frames

    def ensure_reasoning():
        nonlocal reasoning
        if reasoning is not None:
            return []
        item = {'type': 'reasoning', 'id': 'rs_' + uuid.uuid4().hex, 'summary': []}
        reasoning = {'item': item, 'index': next_index(), 'text': ''}
        return [emit('response.output_item.added', output_index=reasoning['index'], item=dict(item))]

    saw_done = False
    try:
        async for payload in _sse_payloads(chunks):
            if payload == '[DONE]':
                saw_done = True
                break
            try:
                data = json.loads(payload)
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            if data.get('error'):
                err = data['error']
                error = {'code': str((err or {}).get('code') or 'server_error'),
                         'message': str((err or {}).get('message') or err)}
                break
            if isinstance(data.get('usage'), dict) and data['usage'].get('total_tokens'):
                usage = data['usage']
            for choice in data.get('choices') or []:
                delta = choice.get('delta') or {}
                text = delta.get('reasoning_text')
                if isinstance(text, str) and text:
                    for f in ensure_reasoning():
                        yield f
                    if not reasoning['text']:
                        yield emit('response.reasoning_summary_part.added', item_id=reasoning['item']['id'],
                                   output_index=reasoning['index'], summary_index=0,
                                   part={'type': 'summary_text', 'text': ''})
                    reasoning['text'] += text
                    yield emit('response.reasoning_summary_text.delta', item_id=reasoning['item']['id'],
                               output_index=reasoning['index'], summary_index=0, delta=text)
                if isinstance(delta.get('reasoning_opaque'), str) and delta['reasoning_opaque']:
                    opaque = delta['reasoning_opaque']
                    # 与 tool_calls / 首段文本同 chunk 到达时，先把 reasoning 项开出来，
                    # 让它排在后续项之前 —— 与原生 Responses 的「先思考后行动」一致，
                    # 也让下一轮回放时 opaque 挂在正确的 assistant 消息上。
                    if reasoning is None and message is None and not calls \
                            and not any(i.get('type') == 'reasoning' for _, i in output):
                        for f in ensure_reasoning():
                            yield f
                content = delta.get('content')
                if isinstance(content, str) and content:
                    if message is None:
                        item = {'type': 'message', 'id': 'msg_' + uuid.uuid4().hex, 'status': 'in_progress',
                                'role': 'assistant', 'content': []}
                        message = {'item': item, 'index': next_index(), 'text': ''}
                        yield emit('response.output_item.added', output_index=message['index'], item=dict(item))
                        yield emit('response.content_part.added', item_id=item['id'],
                                   output_index=message['index'], content_index=0,
                                   part={'type': 'output_text', 'text': '', 'annotations': []})
                    message['text'] += content
                    yield emit('response.output_text.delta', item_id=message['item']['id'],
                               output_index=message['index'], content_index=0, delta=content)
                for tc in delta.get('tool_calls') or []:
                    key = tc.get('index', 0)
                    fn = tc.get('function') or {}
                    if key not in calls:
                        for f in close_message():
                            yield f
                        call_id = tc.get('id') or 'call_' + uuid.uuid4().hex
                        name = fn.get('name') or ''
                        calls[key] = {'index': next_index(), 'id': 'fc_' + uuid.uuid4().hex,
                                      'call_id': call_id, 'name': name, 'args': ''}
                        kind = ctx.tool_map.get(name, ('function',))[0]
                        restored = _restore_call(ctx, call_id, name, '', calls[key]['id'])
                        restored['status'] = 'in_progress'
                        yield emit('response.output_item.added', output_index=calls[key]['index'],
                                   item=restored)
                        calls[key]['kind'] = kind
                    c = calls[key]
                    piece = fn.get('arguments')
                    if isinstance(piece, str) and piece:
                        c['args'] += piece
                        if c['kind'] != 'custom':
                            yield emit('response.function_call_arguments.delta', item_id=c['id'],
                                       output_index=c['index'], delta=piece)
                if choice.get('finish_reason'):
                    finish = choice['finish_reason']
    except Exception as exc:   # 上游连接中断：终态必须是 failed，不能伪装成完成
        error = {'code': 'upstream_stream_error', 'message': f'{type(exc).__name__}: upstream stream ended'}

    if error is None and finish is None:
        error = {'code': 'upstream_stream_incomplete',
                 'message': 'upstream stream ended before a finish_reason' + ('' if saw_done else ' (no [DONE])')}

    # 收尾：opaque 归到 reasoning 项（可能此前只有 opaque 没有思考文本）。
    if opaque:
        if reasoning is None and not any(i.get('type') == 'reasoning' for _, i in output):
            for f in close_message():
                yield f
            for f in ensure_reasoning():
                yield f
        target = reasoning['item'] if reasoning else next(i for _, i in output if i.get('type') == 'reasoning')
        target['encrypted_content'] = wrap_opaque(opaque)
    for f in close_reasoning() + close_message() + close_calls():
        yield f
    # 终态快照的顺序 = 流里宣布的 output_index。opaque 常在 tool_calls 之后才到，那时
    # reasoning 项拿到的是更大的索引；按完成先后排会让快照与流对不上。
    output = [item for _, item in sorted(output, key=lambda pair: pair[0])]

    responses_usage = _usage(usage) if usage else None
    if on_usage is not None and usage:
        on_usage(usage)
    if error is not None:
        yield emit('response.failed', response=_envelope(ctx, 'failed', output, responses_usage, error=error))
        return
    status, incomplete = _terminal(finish, usage)
    if status == 'failed':
        yield emit('response.failed', response=_envelope(ctx, 'failed', output, responses_usage, error={
            'code': 'upstream_finish_reason', 'message': f'unexpected upstream finish_reason {finish!r}'}))
        return
    event = 'response.completed' if status == 'completed' else 'response.incomplete'
    yield emit(event, response=_envelope(ctx, status, output, responses_usage, incomplete=incomplete))
