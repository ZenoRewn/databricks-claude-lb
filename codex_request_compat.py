"""Codex App 请求规范化：把 OpenAI 专属的 Responses 扩展降成「普通 function 工具」形状。

Author: Zeno Ren

Codex App（0.179）发出的 Responses 请求里有几种只有 OpenAI 自家模型认的东西：

- 工具表不在顶层 `tools`，而在 `input` 里一个 `type: additional_tools` 项（developer 角色）；
- 工具按 `namespace` 分组（`functions` / `clock` / `mcp__*` …）；
- `custom`（freeform / grammar）工具，例如 code mode 的 `exec`；
- `agent_message` 输入项（子代理消息，含 `encrypted_content` 段）；
- 没有工具时仍带 `tool_choice`。

2026-12-18 生产实测：GHCP grok-4.7 原生 Responses 对上面每一项都回 400，gpt 系列都 200；
Gemini 桥对 `additional_tools` 回 400。这里把它们统一降成上游都认的形状：

- 工具：`functions` 命名空间成员用原名，其它命名空间展平为 `ns__name`；custom 包成只有一个
  `input` 字符串参数的 function（grammar 附在描述里）；托管工具（web_search 等）丢弃并记录。
- 历史：`custom_tool_call(_output)` → `function_call(_output)`；带 namespace 的调用改名；
  `agent_message` → 带作者 / 收件人前缀的普通 user 消息，加密段丢弃。
- 输出：上游返回的 function_call 按请求自己的工具表**精确**还原（不猜），App 才能对上自己的工具。

纯函数、不改入参。名单（`needs_compat`）外的模型完全不经过这里。
"""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field
from typing import AsyncIterator

NAMESPACE_SEPARATOR = '__'
# responses_chat_bridge 包 reasoning_opaque 用的前缀（那边 import 本模块，这里不能反向 import）。
BRIDGE_OPAQUE_PREFIX = 'lbchat1:'
DEFAULT_NAMESPACE = 'functions'
HOSTED_TOOL_TYPES = frozenset({'web_search', 'web_search_preview', 'file_search', 'code_interpreter',
                               'image_generation', 'computer_use_preview', 'local_shell', 'mcp',
                               'tool_search'})
# 走原生 Responses、但需要规范化的模型。2026-12-18 实测 grok-4.7 不认上述扩展。
# 结果写在调用项自身里的托管工具（web_search 等）可以整项丢弃；local_shell / computer 有独立的
# *_output 项，丢掉会静默丢失命令结果，所以不在此列 —— 它们仍会被拒绝。
HOSTED_HISTORY_TYPES = HOSTED_TOOL_TYPES - {'local_shell', 'computer_use_preview', 'mcp'}
DEFAULT_MODELS = frozenset({'grok-4.7'})
ENABLED_MODELS = frozenset(
    m.strip().lower() for m in os.getenv('RESPONSES_COMPAT_MODELS', ','.join(sorted(DEFAULT_MODELS))).split(',')
    if m.strip())


class CompatError(ValueError):
    """请求里有无法降级表达的东西。调用方映射成 400。"""


def needs_compat(model, *, enabled=None) -> bool:
    enabled = ENABLED_MODELS if enabled is None else enabled
    return isinstance(model, str) and model.strip().lower() in enabled


@dataclass
class CompatContext:
    # 上游函数名 → ('function', 原名, namespace) / ('custom', 原名, namespace)
    tool_map: dict = field(default_factory=dict)
    dropped_tools: list = field(default_factory=list)


def _require_name(name) -> str:
    if not isinstance(name, str) or not name:
        raise CompatError('tool name must be a non-empty string')
    return name


def flat_name(name, namespace) -> str:
    return f'{namespace}{NAMESPACE_SEPARATOR}{name}' if namespace and namespace != DEFAULT_NAMESPACE else name


def _register(ctx, upstream_name, target):
    if ctx.tool_map.get(upstream_name, target) != target:
        raise CompatError(f'tool name collision after flattening: {upstream_name!r}')
    ctx.tool_map[upstream_name] = target


def _flatten_tool(tool, namespace, ctx, out):
    if not isinstance(tool, dict):
        raise CompatError('tool entries must be objects')
    kind = tool.get('type')
    ns = None if namespace == DEFAULT_NAMESPACE else namespace
    if kind == 'function':
        name = _require_name(tool.get('name'))
        upstream = flat_name(name, ns)
        _register(ctx, upstream, ('function', name, ns))
        fn = {'type': 'function', 'name': upstream,
              'parameters': tool.get('parameters') or {'type': 'object', 'properties': {}}}
        if tool.get('description'):
            fn['description'] = tool['description']
        if isinstance(tool.get('strict'), bool):
            fn['strict'] = tool['strict']
        out.append(fn)
    elif kind == 'custom':
        name = _require_name(tool.get('name'))
        upstream = flat_name(name, ns)
        fmt = tool.get('format') or {}
        hint = ''
        if isinstance(fmt, dict) and fmt.get('type') == 'grammar':
            hint = (f"\n\nThe `input` argument is free-form text that must follow this "
                    f"{fmt.get('syntax', 'grammar')} grammar:\n{fmt.get('definition', '')}")
        _register(ctx, upstream, ('custom', name, ns))
        out.append({'type': 'function', 'name': upstream,
                    'description': (tool.get('description') or '') + hint,
                    'parameters': {'type': 'object', 'properties': {'input': {
                        'type': 'string', 'description': 'The raw tool input.'}},
                        'required': ['input'], 'additionalProperties': False}})
    elif kind == 'namespace':
        if namespace is not None:
            raise CompatError('nested namespaces are not supported')
        inner_ns = _require_name(tool.get('name'))
        for inner in tool.get('tools') or []:
            _flatten_tool(inner, inner_ns, ctx, out)
    elif kind in HOSTED_TOOL_TYPES:
        ctx.dropped_tools.append(kind)
    else:
        raise CompatError(f'unsupported tool type: {kind!r}')


def _agent_message_text(item) -> str:
    texts = [str(part.get('text') or '') for part in item.get('content') or []
             if isinstance(part, dict) and part.get('type') in ('input_text', 'output_text', 'text')]
    header = f"[agent message from {item.get('author') or '?'} to {item.get('recipient') or '?'}]"
    return header + '\n' + '\n'.join(texts)


def _downgrade_image_detail(parts):
    # Codex 给 supports_image_detail_original 的模型发 `detail: original`（本机 App 会话 249/249），
    # grok-4.7 实测 400 «image detail is invalid»。降到 high —— 标准值里最接近的一档。
    if isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict) and part.get('type') == 'input_image' and part.get('detail') == 'original':
                part['detail'] = 'high'


def normalize(body: dict, *, keep_bridge_opaque: bool = False) -> tuple:
    """返回 (新 body, CompatContext)。不修改入参。"""
    if not isinstance(body, dict):
        raise CompatError('body must be an object')
    body = copy.deepcopy(body)
    ctx = CompatContext()
    choice = body.get('tool_choice')
    if isinstance(choice, dict) and choice.get('type') in HOSTED_TOOL_TYPES:
        raise CompatError(f"tool_choice {choice.get('type')!r} is not available for this model")
    tools = []
    for tool in body.get('tools') or []:
        _flatten_tool(tool, None, ctx, tools)

    items = body.get('input')
    if isinstance(items, list):
        out = []
        for item in items:
            if not isinstance(item, dict):
                out.append(item)
                continue
            kind = item.get('type')
            _downgrade_image_detail(item.get('content'))
            _downgrade_image_detail(item.get('output'))
            if kind == 'reasoning' and 'content' in item and item['content'] is None:
                # App 把上一轮的 reasoning 回放成 `content: null`；grok 实测 400。
                item = {k: v for k, v in item.items() if k != 'content'}
            if (kind == 'reasoning' and isinstance(item.get('encrypted_content'), str)
                    and item['encrypted_content'].startswith(BRIDGE_OPAQUE_PREFIX)):
                # 会话中途从 Gemini（桥）切到原生 Responses 模型时，历史里带着桥包的 opaque。
                # grok 解不开就 400；gpt 静默忽略。桥自己在 responses_to_chat 里会解开它，
                # 所以这里只对原生 Responses 路径生效（见 normalize 的 keep_bridge_opaque）。
                if not keep_bridge_opaque:
                    item = {k: v for k, v in item.items() if k != 'encrypted_content'}
            if isinstance(kind, str) and kind.endswith('_call') and kind[:-5] in HOSTED_HISTORY_TYPES:
                # 托管工具已从工具表丢弃，它们留在历史里的调用项上游同样不认。
                continue
            if kind == 'additional_tools':
                for tool in item.get('tools') or []:
                    _flatten_tool(tool, None, ctx, tools)
                continue
            if kind == 'agent_message':
                out.append({'type': 'message', 'role': 'user',
                            'content': [{'type': 'input_text', 'text': _agent_message_text(item)}]})
                continue
            if kind == 'custom_tool_call':
                new = {k: v for k, v in item.items() if k not in ('input', 'namespace', 'type')}
                new.update(type='function_call', name=flat_name(_require_name(item.get('name')), item.get('namespace')),
                           arguments=json.dumps({'input': item.get('input') or ''}, ensure_ascii=False))
                out.append(new)
                continue
            if kind == 'custom_tool_call_output':
                new = {k: v for k, v in item.items() if k not in ('name', 'type')}
                new['type'] = 'function_call_output'
                out.append(new)
                continue
            if kind == 'function_call' and item.get('namespace'):
                new = {k: v for k, v in item.items() if k != 'namespace'}
                new['name'] = flat_name(_require_name(item.get('name')), item.get('namespace'))
                out.append(new)
                continue
            if kind == 'function_call_output' and 'name' in item:
                out.append({k: v for k, v in item.items() if k != 'name'})
                continue
            out.append(item)
        body['input'] = out

    seen = set()
    tools = [t for t in tools if not (t['name'] in seen or seen.add(t['name']))]
    if tools:
        body['tools'] = tools
    else:
        body.pop('tools', None)
        body.pop('tool_choice', None)
        body.pop('parallel_tool_calls', None)
    choice = body.get('tool_choice')
    if isinstance(choice, dict) and choice.get('type') in ('function', 'custom'):
        body['tool_choice'] = {'type': 'function',
                               'name': flat_name(_require_name(choice.get('name')), choice.get('namespace'))}
    if isinstance(choice, dict) and choice.get('type') == 'allowed_tools':
        body['tool_choice'] = dict(choice, tools=[
            {'type': 'function', 'name': flat_name(_require_name(t.get('name')), t.get('namespace'))}
            for t in choice.get('tools') or [] if isinstance(t, dict) and t.get('type') in ('function', 'custom')])
    return body, ctx


def needs_restore(ctx: CompatContext) -> bool:
    """只有 custom 或带 namespace 的工具才需要改写响应；纯 function 透传零开销。"""
    return any(kind == 'custom' or ns for kind, _, ns in ctx.tool_map.values())


def restore_item(item, ctx: CompatContext):
    """上游的 function_call → 请求里原本的 function(namespace) / custom_tool_call。其它原样返回。"""
    if not isinstance(item, dict) or item.get('type') != 'function_call':
        return item
    target = ctx.tool_map.get(item.get('name'))
    if target is None:
        return item
    kind, name, namespace = target
    if kind == 'custom':
        args = item.get('arguments') or ''
        try:
            parsed = json.loads(args or '{}')
            text = parsed.get('input') if isinstance(parsed, dict) else None
        except ValueError:
            text = None
        new = {k: v for k, v in item.items() if k not in ('arguments', 'name', 'type')}
        new.update(type='custom_tool_call', name=name, input=text if isinstance(text, str) else args)
    else:
        if name == item.get('name') and not namespace:
            return item
        new = dict(item, name=name)
    if namespace:
        new['namespace'] = namespace
    return new


def restore_response(payload, ctx: CompatContext):
    if isinstance(payload, dict) and isinstance(payload.get('output'), list):
        payload = dict(payload, output=[restore_item(i, ctx) for i in payload['output']])
    return payload


async def restore_responses_sse(chunks: AsyncIterator[bytes], ctx: CompatContext):
    """改写上游 Responses SSE 里的函数调用事件；其余帧逐字节透传。

    custom 工具的 arguments delta 是 `{"input": ...}` 的 JSON 片段，没法逐片还原成原始输入，
    所以 delta 帧被吞掉，在 `function_call_arguments.done` 处一次性给出
    `custom_tool_call_input.done`（Codex 以 done / output_item.done 为准）。
    """
    custom_items = set()
    buffer = b''
    async for chunk in chunks:
        buffer += chunk
        while True:
            m = _FRAME_END.search(buffer)
            if m is None:
                break
            block, sep, buffer = buffer[:m.start()], m.group(0), buffer[m.end():]
            out = _rewrite_block(block, ctx, custom_items)
            if out is not None:
                yield out + sep
    if buffer:
        out = _rewrite_block(buffer, ctx, custom_items)
        if out is not None:
            yield out


_FRAME_END = re.compile(rb'\r?\n\r?\n')


def _rewrite_block(block: bytes, ctx, custom_items):
    eol = b'\r\n' if b'\r\n' in block else b'\n'
    lines = block.split(eol)
    data_idx = [i for i, l in enumerate(lines) if l.startswith(b'data:')]
    if len(data_idx) != 1:
        return block
    raw = lines[data_idx[0]][5:].strip()
    if b'function_call' not in raw:
        return block
    try:
        data = json.loads(raw)
    except ValueError:
        return block
    kind = data.get('type')
    item_id = data.get('item_id')
    if kind in ('response.output_item.added', 'response.output_item.done'):
        item = data.get('item') or {}
        restored = restore_item(item, ctx)
        if restored is item:
            return block
        if restored.get('type') == 'custom_tool_call' and item.get('id'):
            custom_items.add(item.get('id'))
        data = dict(data, item=restored)
    elif kind == 'response.function_call_arguments.delta':
        if item_id and item_id in custom_items:
            return None
        return block
    elif kind == 'response.function_call_arguments.done':
        if not item_id or item_id not in custom_items:
            return block
        try:
            parsed = json.loads(data.get('arguments') or '{}')
            text = parsed.get('input') if isinstance(parsed, dict) else None
        except ValueError:
            text = None
        data = {k: v for k, v in data.items() if k not in ('arguments', 'name')}
        data['type'] = 'response.custom_tool_call_input.done'
        data['input'] = text if isinstance(text, str) else ''
        kind = data['type']
    elif kind in ('response.completed', 'response.incomplete', 'response.failed'):
        data = dict(data, response=restore_response(data.get('response'), ctx))
    else:
        return block
    new_lines = [l for i, l in enumerate(lines) if not l.startswith(b'event:') and i not in data_idx]
    head = [b'event: ' + kind.encode()] if any(l.startswith(b'event:') for l in lines) else []
    return eol.join(head + new_lines + [b'data: ' + json.dumps(data, ensure_ascii=False).encode()])
