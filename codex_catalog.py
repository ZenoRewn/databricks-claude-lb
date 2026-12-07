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

SEED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "codex_models.json")

# 网关不提供的能力：覆盖成「不支持」，而不是保留种子里的值。
_OVERRIDES = {
    "prefer_websockets": False,
    "service_tiers": [],
    "additional_speed_tiers": [],
    "default_service_tier": None,
}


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


def build(routable, client_version) -> list:
    """返回可路由且客户端版本够用的 Codex ModelInfo 条目（已应用覆盖）。

    `client_version` 为 None 时不按版本过滤。
    """
    version = parse_version(client_version)
    entries = []
    for slug, seed in _seed().items():
        if slug not in routable:
            continue
        minimum = parse_version(seed.get("minimal_client_version"))
        if version is not None and minimum is not None and version < minimum:
            continue
        entry = copy.deepcopy(seed)
        entry.update(copy.deepcopy(_OVERRIDES))
        entries.append(entry)
    entries.sort(key=lambda m: (m.get("priority", 0), m["slug"]))
    return entries
