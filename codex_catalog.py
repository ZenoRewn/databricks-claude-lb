"""Codex 模型目录（`/models` 响应里的 `models` 数组）。

`data` 是 OpenAI 标准字段，`models` 只有 Codex 读。Codex App 26.12 起不再把
空 `models` 回落到 config 里的 `model`，于是网关在模型选择器里显示 0 个模型。

元数据来源是 `codex_models.json`：从 Codex 0.174.0-alpha.17 内置目录按精确
slug 取出的静态种子（每条要求几十个必填字段，网关没有真实来源可以自己填）。
它只回答「这个 slug 在 Codex 里长什么样」，**是否列出**仍由网关的可路由集合
决定 —— 调用方传入的 `routable` 已经过 capability / allowed_models / 启用态 /
per-model 账户选择各层。

覆盖规则：只公布网关真实提供的能力。网关没有 WebSocket 路由，也不转发
service tier，所以 `prefer_websockets` 与各档服务层级一律清空，否则客户端会
先尝试一个不存在的传输或发一个上游不认的档位。
"""
import copy
import json
import os
import re
from functools import lru_cache

import claude_model_identity

SEED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "codex_models.json")

# 网关不提供的能力：覆盖成「不支持」，而不是保留种子里的值。
_OVERRIDES = {
    "prefer_websockets": False,
    "service_tiers": [],
    "additional_speed_tiers": [],
    "default_service_tier": None,
}

# 同一条规则作用在列表里的单个成员上：官方条目声明、但经网关不可用的值。
# `persistent`：App 0.180 把它发成 `effort: "disabled"`，GHCP 只认 none–max（2026-12-28 实测）；
# 旧客户端的档位枚举也不认识它。`audio`：没有任何已核验的音频输入路径。
_UNSUPPORTED_EFFORTS = {"persistent"}
_UNSUPPORTED_MODALITIES = {"audio"}


@lru_cache(maxsize=1)
def _seed() -> dict:
    with open(SEED_PATH, encoding="utf-8") as fh:
        models = json.load(fh)["models"]
    return {m["slug"]: m for m in models}


def parse_version(value):
    """'0.174.0-alpha.17' -> (0, 174, 0)；不认识的版本串返回 None。"""
    if not value:
        return None
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", str(value))
    return tuple(int(p) for p in match.groups()) if match else None


# ---- 运维可见性规则 ------------------------------------------------------
#
# 规则形状 `{model: {"shown": bool, "template": str|None}}`，config 的
# `codex_models:` 段（基线）与策略库（overlay）同形。两种写法：
#   - 种子内的模型只能 `shown: false`（隐藏）或 `shown: true`（显式保持），
#     不能套模板 —— 它有真实元数据，套模板只会把真的换成推断的；
#   - 种子外的模型 `shown: true` 必须带 `template`（某个种子 slug），条目的
#     元数据整份取自模板，只换 slug / display_name / description。**这是推断**：
#     上下文窗口、reasoning 档位等都是模板的，不是该模型的。
# Claude 一律拒：OpenAI 风格入口默认拒 `claude-*`，套 GPT 元数据也是错的。

# 「为什么不在 Codex 里」的闭集。与 `build()` 是同一份判断（`build` 由它派生），
# 否则面板上的解释会与实际目录漂移。
EXCLUSION_REASONS = (
    "claude_excluded",         # Claude 不进 Codex 目录
    "not_routable",            # 网关现在路由不了它（能力 / 允许模型 / 启用态各层）
    "no_responses_entry",      # 已核验入口里没有 /v1/responses（chat / images / decision），Codex 只走 Responses
    "not_in_seed",             # 种子里没有，且没有运维选的模板
    "hidden_by_operator",      # 运维隐藏
    "client_version_too_low",  # 低于（模板的）minimal_client_version
)

_RULE_KEYS = {"shown", "template"}


def _validate_rule(model, rule) -> dict:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if claude_model_identity.canonical(model) is not None or "claude" in model.lower():
        raise ValueError(f"{model}: Claude models never enter the Codex catalog")
    if not isinstance(rule, dict):
        raise ValueError(f"{model}: rule must be a mapping with 'shown'")
    extra = set(rule) - _RULE_KEYS
    if extra:
        raise ValueError(f"{model}: unknown field(s) {sorted(extra)}")
    shown = rule.get("shown")
    if not isinstance(shown, bool):
        raise ValueError(f"{model}: 'shown' must be true or false")
    template = rule.get("template")
    seed = _seed()
    if template is not None:
        if model in seed:
            raise ValueError(f"{model}: already in the seed; a template would replace real metadata")
        if not isinstance(template, str) or template not in seed:
            raise ValueError(f"{model}: template must be one of the seed slugs")
    elif shown and model not in seed:
        raise ValueError(f"{model}: not in the seed, so showing it needs a template")
    return {"shown": shown, "template": template}


def parse_visibility(value) -> dict:
    """校验并规整一份可见性规则；`None` 为空。写错就抛 ValueError（拒绝启动 / 400）。"""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("codex_models must be a mapping of model -> rule")
    return {model.strip(): _validate_rule(model, rule) for model, rule in value.items()}


def validate_rule(model, rule) -> dict:
    return _validate_rule(model, rule)


def _routable_entry_points(routable, model):
    """`routable` 可以是集合（旧调用方，不知道入口）或 {model: entry_points}。"""
    if isinstance(routable, dict):
        return routable.get(model)
    return () if model in routable else None


def _template_for(model, rules):
    rule = rules.get(model)
    if model in _seed():
        return model
    if rule and rule["shown"] and rule["template"]:
        return rule["template"]
    return None


def exclusion_reason(model, routable, client_version, rules=None):
    """`None` = 在 Codex 目录里；否则 `EXCLUSION_REASONS` 之一。"""
    rules = rules or {}
    if claude_model_identity.canonical(model) is not None or "claude" in str(model).lower():
        return "claude_excluded"
    entry_points = _routable_entry_points(routable, model)
    if entry_points is None:
        return "not_routable"
    # 只有核验过「仅 chat」的才排除；空元组 = 入口未核验，不替上游断言。
    if entry_points and "/v1/responses" not in entry_points:
        return "no_responses_entry"
    template = _template_for(model, rules)
    if template is None:
        return "not_in_seed"
    rule = rules.get(model)
    if rule is not None and not rule["shown"]:
        return "hidden_by_operator"
    version = parse_version(client_version)
    minimum = parse_version(_seed()[template].get("minimal_client_version"))
    if version is not None and minimum is not None and version < minimum:
        return "client_version_too_low"
    return None


def _entry(model, template):
    entry = copy.deepcopy(_seed()[template])
    if model != template:
        entry["slug"] = model
        entry["display_name"] = model
        entry["description"] = f"{model} (metadata inferred from {template})"
    entry.update(copy.deepcopy(_OVERRIDES))
    entry["supported_reasoning_levels"] = [
        level for level in entry["supported_reasoning_levels"] if level["effort"] not in _UNSUPPORTED_EFFORTS]
    entry["input_modalities"] = [m for m in entry["input_modalities"] if m not in _UNSUPPORTED_MODALITIES]
    return entry


def build(routable, client_version, rules=None) -> list:
    """返回可路由且客户端版本够用的 Codex ModelInfo 条目（已应用覆盖）。

    `client_version` 为 None 时不按版本过滤。`rules` 为空时与引入可见性规则
    之前完全一致。
    """
    rules = rules or {}
    candidates = set(_seed()) | {m for m, r in rules.items() if r["shown"]}
    entries = [_entry(model, _template_for(model, rules))
               for model in candidates
               if exclusion_reason(model, routable, client_version, rules) is None]
    entries.sort(key=lambda m: (m.get("priority", 0), m["slug"]))
    return entries
