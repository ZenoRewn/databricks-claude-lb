"""Preserve the supported native effort field without widening legacy passthrough. Author: Zeno Ren."""

# Exact membership, never substring: "databricks-claude-opus-5-5" contains
# "databricks-claude-opus-5", and an unverified qualifier such as "-fast" must
# not inherit support from the base model.
EFFORT_CAPABLE_MODELS = (
    "databricks-claude-opus-5",
    "databricks-claude-opus-5-5",
    # 2026-12-28 经 Unity Gateway 实测：合法档位 200，非法值被上游按枚举拒绝。
    "databricks-claude-opus-5-6",
    "databricks-claude-sonnet-5-6",
)


def _supports_native_effort(model):
    return (model or "").lower() in EFFORT_CAPABLE_MODELS


def preserve_native_effort(body):
    output = body.pop("output_config", None)
    if _supports_native_effort(body.get("model", "")) and isinstance(output, dict) and "effort" in output:
        # Leave value validation to the actual upstream. In particular, do not
        # silently default invalid effort values to high.
        body["output_config"] = {"effort": output["effort"]}


def effort_response_headers(body):
    output = body.get("output_config")
    effort = output.get("effort") if isinstance(output, dict) else None
    return {"x-claude-effort-forwarded": effort} if isinstance(effort, str) and effort in ("low", "medium", "high", "xhigh", "max") else {}


def databricks_parameter_drops(body, *, adaptive_supported=False):
    """Describe only fields the existing local compatibility policy removes."""
    fields = set()
    if 'context_management' in body:
        fields.add('context_management')
    if 'output_config' in body:
        output = body['output_config']
        if not isinstance(output,dict) or not output:
            fields.add('output_config')
        else:
            for key in output:
                if key=='effort' and _supports_native_effort(body.get('model','')):
                    continue
                fields.add('output_config.'+key if key in ('effort','format') else 'output_config.other')
    blocks = [b for b in body.get('system',[]) if isinstance(b,dict)] if isinstance(body.get('system'),list) else []
    for tool in body.get('tools',[]) if isinstance(body.get('tools'),list) else []:
        if not isinstance(tool,dict):
            continue
        blocks.append(tool)
        for key in ('defer_loading','input_examples'):
            if key in tool or isinstance(tool.get('custom'),dict) and key in tool['custom']:
                fields.add('tools.'+key)
    for message in body.get('messages',[]) if isinstance(body.get('messages'),list) else []:
        if not isinstance(message,dict) or not isinstance(message.get('content'),list):
            continue
        for block in message['content']:
            if not isinstance(block,dict):
                continue
            blocks.append(block)
            nested = block.get('content') if block.get('type')=='tool_result' else []
            candidates = [block]+([v for v in nested if isinstance(v,dict)] if isinstance(nested,list) else [])
            blocks.extend(candidates[1:])
            if any(v.get('type')=='tool_reference' for v in candidates):
                fields.add('messages.tool_reference')
    if any(isinstance(b.get('cache_control'),dict) and any(k!='type' for k in b['cache_control']) for b in blocks):
        fields.add('cache_control.extras')
    thinking = body.get('thinking')
    if adaptive_supported and isinstance(thinking,dict) and thinking.get('type')=='adaptive' and 'budget_tokens' in thinking:
        fields.add('thinking.budget_tokens')
    return sorted(fields)


# ---- Responses `reasoning.effort` 降级 -------------------------------------
#
# Codex 选择器里的档位来自种子或运维选的模板（`codex_catalog`），不一定是该模型
# 真认的档位：grok-4.7 以 gpt-6.2-sol 为模板时会列出 `ultra`，上游回 400。按模型
# 声明实测可用的档位，选了范围外的就落到**最近**的可用档（向下优先），而不是 400。
# 只改写名单内的模型：没核验过的模型宁可让上游报错，也不替它猜。
EFFORT_SCALE = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")

# 2026-12-18 实测（/v1/responses，business seat）。
RESPONSES_EFFORT_LEVELS = {
    "grok-4.7": ("minimal", "low", "medium", "high", "xhigh", "max"),
}


def clamp_responses_effort(body):
    """把超出模型可用档位的 effort 改成最近可用档。返回 (原值, 新值) 或 None。"""
    allowed = RESPONSES_EFFORT_LEVELS.get(str(body.get("model") or "").lower())
    reasoning = body.get("reasoning")
    if not allowed or not isinstance(reasoning, dict):
        return None
    effort = reasoning.get("effort")
    if not isinstance(effort, str) or effort in allowed or effort not in EFFORT_SCALE:
        return None
    rank = EFFORT_SCALE.index(effort)
    below = [e for e in allowed if EFFORT_SCALE.index(e) < rank]
    target = below[-1] if below else allowed[0]
    reasoning["effort"] = target
    return effort, target
