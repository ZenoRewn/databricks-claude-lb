from effort_compat import preserve_native_effort, effort_response_headers, databricks_parameter_drops, clamp_responses_effort
from copilot_pricing import record_estimate as record_copilot_estimate, cost_view as copilot_cost_view, summarize_costs as copilot_cost_summary, get_metadata as copilot_pricing_metadata, PricingRefresh
from copilot_pricing import estimate_history_reference
from request_telemetry import (TELEMETRY, RequestTelemetryMiddleware, inference_call,
                               note_admission, note_admission_end, note_generation,
                               note_json_result, note_candidate_selection, note_retry_decision,
                               current_request_id as telemetry_request_id,
                               set_parameter_policy, note_parameter_drops,
                               log_context, note_request_context, note_exception,
                               note_local_terminal, note_failure, log_event, note_content_offered)
from request_telemetry import note_parameter_transforms, require_image_trim_consent, note_reported_model, safe_id, note_stream_end, context_hint_headers
from chat_adapter import build_payload as build_chat_payload
import claude_model_identity as claude_identity
import model_capabilities
from model_capabilities import observe_route_budget, estimate_payload, payload_has_image
from build_metadata import runtime_identity, release_identity
from safe_diagnostics import (safe_identifier, DiagnosticFilter, DiagnosticStreamHandler, DiagnosticTextFormatter, default_handler,
                              render_metrics as diagnostic_metrics, EVENT_NAMES, transport_details)
from request_timing import (observed_phase, begin_stream as timing_begin_stream,
                            end_stream as timing_end_stream, observe_event,
                            CURRENT as CURRENT_TIMING)
from upstream_body import (read_error_body, render_metrics as error_body_metrics,
                           MAX_BYTES as UPSTREAM_ERROR_BODY_MAX_BYTES,
                           TIMEOUT as UPSTREAM_ERROR_BODY_TIMEOUT_SECONDS)
from request_budget import (RequestBudgetMiddleware, headers_received, remaining_seconds,
                            retry_within_budget,
                            TOTAL_TIMEOUT as INFERENCE_TOTAL_TIMEOUT_SECONDS,
                            STARTUP_TIMEOUT as UPSTREAM_STARTUP_TIMEOUT_SECONDS)
from admission import (AdmissionMiddleware, AdmissionError, CURRENT_LEASE,
                       CONTROLLER as INFERENCE_ADMISSION,
                       BODY_READ_TIMEOUT as REQUEST_BODY_TIMEOUT_SECONDS,
                       BODY_IDLE_TIMEOUT as REQUEST_BODY_IDLE_SECONDS)
from usage_store import (IO_TIMEOUT as USAGE_IO_TIMEOUT_SECONDS,
                         MAX_BUFFER_EVENTS as USAGE_MAX_BUFFER_EVENTS,
                         FLUSH_BATCH_EVENTS as USAGE_FLUSH_BATCH_EVENTS)
from gateway_lifecycle import sync_drain, DRAIN_MARKER_FILE
from key_policy import (ALL_PROVIDERS, EXCLUSION_REASONS, PROVIDER_IDS, PROVIDER_LABELS,
                        KeyPolicyStore,
                        fingerprint as key_fingerprint, mask as key_mask,
                        normalise_accounts, normalise_providers, ordered_providers,
                        parse_routing_baseline)
from provider_credentials import (CredentialKeyError, CredentialStore, DeviceFlowExpired,
                                  DeviceFlowRegistry)
from response_semantics import assess_json, reported_usage, failure_reason, enrich_error, decode_json_response, invalid_stream_type, is_html as is_html_content_type
from request_telemetry import note_reason
from cleanup_observability import CLEANUP
from responses_item_identity import ResponsesItemIdentity, IdentityNormalizationError
# Before any client exists: every h2 connection must drain on a graceful GOAWAY
# instead of aborting accepted streams (RFC 7540 §6.8, 2026-12-01 incident).
import h2_graceful_drain
import codex_catalog
import responses_chat_bridge
import codex_request_compat
h2_graceful_drain.install()
"""
Databricks Claude Load Balancer Proxy for Claude Code
使用 Databricks 原生 Anthropic 端点 (/anthropic/v1/messages)
"""

import os
import re
import sys
import asyncio
import math
import base64
import hashlib
import hmac
import json
import secrets
import time
import random
import logging
import socket
import stat
import uuid
import zlib
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from contextlib import ExitStack, aclosing, closing, asynccontextmanager
import contextvars
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlparse

import yaml
import anyio
import httpx
from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse, Response

try:
    from PIL import Image, ImageOps
    _PIL_AVAILABLE = True
except ImportError:  # 优雅降级：未装 Pillow 时图片压缩自动跳过
    _PIL_AVAILABLE = False


# ==================== P2.3: 中心化 env vars（LBSettings dataclass） ====================
# 所有 env 变量都在 LBSettings 中声明，带类型 + 默认值 + 简短注释。启动时打印
# effective config（GET /config/effective 可运行时查看）。这不是新增 pydantic
# 依赖——用 stdlib dataclass 就能达到"一处定义、类型化、可 introspect"的效果。
#
# 保留旧的散在各处的 os.getenv 调用作为 backing store：LBSettings.load() 在启动
# 时读一遍，之后模块内其它代码继续用现有变量。这样迁移零 breakage，同时新增
# LBSettings 类给运维一个"完整清单 + effective values"入口。

def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    v = os.getenv(name, "").strip()
    return float(v) if v else default


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name, "").strip()
    return int(v) if v else default


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_optfloat(name: str, default: Optional[float]) -> Optional[float]:
    v = os.getenv(name, "").strip().lower()
    if v in ("", "none", "0", "-1"):
        return default
    return float(v)


@dataclass(frozen=True)
class LBSettings:
    """P2.3: LB 全部 env vars 的中心化定义。
    单例通过 LBSettings.load() 生成；GET /config/effective 输出全部字段。"""
    # ---- Logging ----
    log_format: str            # LOG_FORMAT=json|text (default text)
    log_level: str             # LOG_LEVEL (default INFO)
    # ---- Streaming heartbeat ----
    stream_heartbeat_interval: float   # STREAM_HEARTBEAT_INTERVAL=15
    upstream_error_body_max_bytes: int
    upstream_error_body_timeout_seconds: float
    inference_total_timeout_seconds: float
    upstream_startup_timeout_seconds: float
    inference_max_active: int
    inference_max_queued: int
    inference_queue_timeout_seconds: float
    inference_body_memory_bytes: int
    request_body_timeout_seconds: float
    inference_tenant_limits: dict
    usage_io_timeout_seconds: float
    usage_max_buffer_events: int
    usage_flush_batch_events: int
    drain_marker_file: str
    # ---- Image compression ----
    img_admission_enabled: bool        # IMG_ADMISSION_ENABLED
    img_compress_concurrency: int      # IMG_COMPRESS_CONCURRENCY=2
    img_max_count: int                 # IMG_MAX_COUNT=50
    img_max_total_pixels: int          # IMG_MAX_TOTAL_PIXELS
    img_max_single_pixels: int         # IMG_MAX_SINGLE_PIXELS
    img_max_source_pixels: int         # IMG_MAX_SOURCE_PIXELS
    # ---- Copilot headers ----
    copilot_editor_version: str        # COPILOT_EDITOR_VERSION=vscode/1.104.0
    copilot_editor_plugin_version: str # COPILOT_EDITOR_PLUGIN_VERSION=copilot-chat/0.30.0
    copilot_user_agent: str            # COPILOT_USER_AGENT=GitHubCopilotChat/0.30.0
    # ---- Copilot HTML cooldown ----
    copilot_html_soft_cooldown: float  # COPILOT_HTML_SOFT_COOLDOWN=30 (0=off)
    # ---- Copilot Responses input item id 剥离 ----
    # COPILOT_STRIP_INPUT_ITEM_IDS default true —— 设 false 恢复原样透传，
    # 仅用于排查「怀疑剥离本身造成问题」的场景。
    copilot_strip_input_item_ids: bool
    # Native Responses message identity compatibility; exact model opt-in.
    copilot_responses_item_id_mode: str
    copilot_responses_item_id_models: tuple[str, ...]
    # ---- Copilot 上游 401 的熔断归属 ----
    # COPILOT_STATEFUL_401_NEUTRAL default true —— 携带 opaque state 的请求收到
    # 401 时视为 request-scoped（中性，不计入 endpoint consecutive_errors）。
    # 设 false 恢复旧行为（所有 401 都计数），仅用于回退排查。
    copilot_stateful_401_neutral: bool
    # ---- Copilot opaque state 被上游拒绝后的有界恢复 ----
    # COPILOT_OPAQUE_STATE_RECOVERY default true —— 只 gate 恢复阶梯的 rung 2
    # （删掉 reasoning item 的 encrypted_content 再重试一次）。剥 id 的 rung 1 由
    # COPILOT_STRIP_INPUT_ITEM_IDS 单独控制。设 false 时仍会记录并返回结构化的
    # orphaned_conversation_state 错误，只是不做那次重试。
    copilot_opaque_state_recovery: bool
    # ---- Copilot 会话亲和 ----
    # COPILOT_SESSION_AFFINITY default true —— 把同一会话（Codex 的
    # prompt_cache_key）的每一轮钉在同一个账户上。**单账户下是完全的 no-op**
    # （只有一个合格端点时压根不走亲和分支），所以默认开对现状零影响。
    copilot_session_affinity: bool
    copilot_scoped_circuits: bool
    copilot_recovery_small_input_bytes: int
    copilot_recovery_preference_seconds: float
    copilot_stream_prefirst_content_warn_seconds: int
    # ---- Copilot HTTP client / pool ----
    copilot_http2: bool                # COPILOT_HTTP2 default true
    copilot_pool_max_connections: int  # COPILOT_POOL_MAX_CONNECTIONS
    copilot_pool_max_keepalive: int    # COPILOT_POOL_MAX_KEEPALIVE
    copilot_pool_keepalive_expiry: float
    copilot_pool_acquire_timeout: float # COPILOT_POOL_ACQUIRE_TIMEOUT=20
    copilot_pool_read_timeout: Optional[float]  # None = unlimited (long thinking)
    # ---- Copilot token refresh ----
    copilot_refresh_interval: int      # COPILOT_REFRESH_INTERVAL=300
    copilot_refresh_threshold: int     # COPILOT_REFRESH_THRESHOLD=600
    # ---- Copilot stream monitor ----
    copilot_stream_high_watermark: int
    copilot_stream_overload_grace: float
    copilot_stream_disconnect_grace: float
    copilot_stream_monitor_interval: float
    # ---- Copilot upstream probe ----
    copilot_upstream_probe_timeout: float
    copilot_upstream_probe_cache_ttl: float
    # ---- OpenTelemetry (P3.1) ----
    otel_enabled: bool                 # OTEL_ENABLED default false
    otel_service_name: str             # OTEL_SERVICE_NAME
    otel_exporter_otlp_endpoint: str   # empty = ConsoleSpanExporter

    def __post_init__(self):
        if self.copilot_responses_item_id_mode not in ('off', 'observe', 'stabilize'):
            raise ValueError('COPILOT_RESPONSES_ITEM_ID_MODE must be off, observe or stabilize')
        if self.copilot_responses_item_id_mode == 'stabilize' and not self.copilot_strip_input_item_ids:
            raise ValueError('COPILOT_RESPONSES_ITEM_ID_MODE=stabilize requires COPILOT_STRIP_INPUT_ITEM_IDS=true')
        if not 1 <= self.copilot_recovery_small_input_bytes <= 4 * 1024 * 1024:
            raise ValueError('COPILOT_RECOVERY_SMALL_INPUT_BYTES must be between 1 and 4194304')
        if not math.isfinite(self.copilot_recovery_preference_seconds) or not 0 <= self.copilot_recovery_preference_seconds <= 60:
            raise ValueError('COPILOT_RECOVERY_PREFERENCE_SECONDS must be finite and between 0 and 60')
        if not 0 <= self.copilot_stream_prefirst_content_warn_seconds <= 3600:
            raise ValueError('COPILOT_STREAM_PREFIRST_CONTENT_WARN_SECONDS must be between 0 and 3600')

    @classmethod
    def load(cls) -> "LBSettings":
        return cls(
            log_format=_env_str("LOG_FORMAT", "text"),
            log_level=_env_str("LOG_LEVEL", "INFO"),
            stream_heartbeat_interval=_env_float("STREAM_HEARTBEAT_INTERVAL", 15.0),
            upstream_error_body_max_bytes=UPSTREAM_ERROR_BODY_MAX_BYTES,
            upstream_error_body_timeout_seconds=UPSTREAM_ERROR_BODY_TIMEOUT_SECONDS,
            inference_total_timeout_seconds=INFERENCE_TOTAL_TIMEOUT_SECONDS,
            upstream_startup_timeout_seconds=UPSTREAM_STARTUP_TIMEOUT_SECONDS,
            inference_max_active=INFERENCE_ADMISSION.max_active,
            inference_max_queued=INFERENCE_ADMISSION.max_queued,
            inference_queue_timeout_seconds=INFERENCE_ADMISSION.wait_timeout,
            inference_body_memory_bytes=INFERENCE_ADMISSION.body_budget,
            request_body_timeout_seconds=REQUEST_BODY_TIMEOUT_SECONDS,
            inference_tenant_limits=dict(INFERENCE_ADMISSION.tenant_limits),
            usage_io_timeout_seconds=USAGE_IO_TIMEOUT_SECONDS,
            usage_max_buffer_events=USAGE_MAX_BUFFER_EVENTS,
            usage_flush_batch_events=USAGE_FLUSH_BATCH_EVENTS,
            drain_marker_file=DRAIN_MARKER_FILE,
            img_admission_enabled=_env_bool("IMG_ADMISSION_ENABLED", True),
            img_compress_concurrency=_env_int("IMG_COMPRESS_CONCURRENCY", 2),
            img_max_count=_env_int("IMG_MAX_COUNT", 50),
            # 必须与实际执行准入的 _IMG_MAX_TOTAL_PIXELS 同默认值。二者曾分别是
            # 200M / 100M：不设该 env 时 /config/effective 报 200M 而门在 100M 处
            # 拒绝，查 413 的人照 introspection 会得出「没超预算」的错误结论。
            # 对齐向执行值（更保守），不改运行期行为。防漂移守卫见
            # tests/test_databricks_payload_compat.py::LBSettingsTests
            #   ::test_no_dual_sourced_env_default_drift
            img_max_total_pixels=_env_int("IMG_MAX_TOTAL_PIXELS", 100_000_000),
            img_max_single_pixels=_env_int("IMG_MAX_SINGLE_PIXELS", 40_000_000),
            img_max_source_pixels=_env_int("IMG_MAX_SOURCE_PIXELS", 400_000_000),
            copilot_editor_version=_env_str("COPILOT_EDITOR_VERSION", "vscode/1.104.0"),
            copilot_editor_plugin_version=_env_str("COPILOT_EDITOR_PLUGIN_VERSION", "copilot-chat/0.30.0"),
            copilot_user_agent=_env_str("COPILOT_USER_AGENT", "GitHubCopilotChat/0.30.0"),
            copilot_html_soft_cooldown=_env_float("COPILOT_HTML_SOFT_COOLDOWN", 30.0),
            copilot_strip_input_item_ids=_env_bool("COPILOT_STRIP_INPUT_ITEM_IDS", True),
            copilot_responses_item_id_mode=_env_str("COPILOT_RESPONSES_ITEM_ID_MODE", "off").strip().lower(),
            copilot_responses_item_id_models=tuple(dict.fromkeys(
                value.strip() for value in _env_str("COPILOT_RESPONSES_ITEM_ID_MODELS", "").split(',') if value.strip())),
            copilot_stateful_401_neutral=_env_bool("COPILOT_STATEFUL_401_NEUTRAL", True),
            copilot_opaque_state_recovery=_env_bool("COPILOT_OPAQUE_STATE_RECOVERY", True),
            copilot_session_affinity=_env_bool("COPILOT_SESSION_AFFINITY", True),
            copilot_scoped_circuits=_env_bool("COPILOT_SCOPED_CIRCUITS", True),
            copilot_recovery_small_input_bytes=_env_int("COPILOT_RECOVERY_SMALL_INPUT_BYTES", 65536),
            copilot_recovery_preference_seconds=_env_float("COPILOT_RECOVERY_PREFERENCE_SECONDS", 10.0),
            # Default 90s sits below the ~120s upstream cancellation observed on
            # 2026-10-09, so the stall is visible before that timer fires. 0 disables.
            copilot_stream_prefirst_content_warn_seconds=_env_int("COPILOT_STREAM_PREFIRST_CONTENT_WARN_SECONDS", 90),
            copilot_http2=_env_bool("COPILOT_HTTP2", True),
            copilot_pool_max_connections=_env_int("COPILOT_POOL_MAX_CONNECTIONS", 500),
            copilot_pool_max_keepalive=_env_int("COPILOT_POOL_MAX_KEEPALIVE", 200),
            copilot_pool_keepalive_expiry=_env_float("COPILOT_POOL_KEEPALIVE_EXPIRY", 90.0),
            copilot_pool_acquire_timeout=_env_float("COPILOT_POOL_ACQUIRE_TIMEOUT", 20.0),
            copilot_pool_read_timeout=_env_optfloat("COPILOT_POOL_READ_TIMEOUT", None),
            copilot_refresh_interval=_env_int("COPILOT_REFRESH_INTERVAL", 300),
            copilot_refresh_threshold=_env_int("COPILOT_REFRESH_THRESHOLD", 600),
            copilot_stream_high_watermark=_env_int("COPILOT_STREAM_HIGH_WATERMARK", 400),
            copilot_stream_overload_grace=_env_float("COPILOT_STREAM_OVERLOAD_GRACE", 30.0),
            copilot_stream_disconnect_grace=_env_float("COPILOT_STREAM_DISCONNECT_GRACE", 15.0),
            copilot_stream_monitor_interval=_env_float("COPILOT_STREAM_MONITOR_INTERVAL", 5.0),
            copilot_upstream_probe_timeout=_env_float("COPILOT_UPSTREAM_PROBE_TIMEOUT", 3.0),
            copilot_upstream_probe_cache_ttl=_env_float("COPILOT_UPSTREAM_PROBE_CACHE_TTL", 5.0),
            otel_enabled=_env_bool("OTEL_ENABLED", False),
            otel_service_name=_env_str("OTEL_SERVICE_NAME", "databricks-claude-lb"),
            otel_exporter_otlp_endpoint=_env_str("OTEL_EXPORTER_OTLP_ENDPOINT", ""),
        )

    def as_dict(self) -> dict:
        """给 /config/effective 端点用；scalar 值可直接 JSON 序列化。"""
        from dataclasses import asdict
        from safe_diagnostics import QUEUE_CAPACITY
        from request_budget import STARTUP_OVERRIDES
        from request_telemetry import IMAGE_TRIM_POLICY
        from chat_adapter import MODE, PRESERVE_MODELS
        return {**asdict(self), 'diagnostic_queue_capacity': QUEUE_CAPACITY,
                'startup_budget_overrides': [dict(provider=provider, api_type=api, model=model, seconds=seconds)
                                            for (provider, api, model), seconds in sorted(STARTUP_OVERRIDES.items())],
                'metrics_default_schema': 'lb-metrics-v2', 'metrics_extended_schema': 'lb-metrics-v3',
                'image_trim_policy': IMAGE_TRIM_POLICY, 'chat_adapter_contract': MODE,
                'chat_adapter_preserve_models': sorted(PRESERVE_MODELS) if PRESERVE_MODELS is not None else None,
                'context_budget_mode': model_capabilities.MODE,
                'context_large_input_bytes': model_capabilities.LARGE_INPUT_BYTES,
                'context_elevated_input_bytes': model_capabilities.ELEVATED_INPUT_BYTES,
                'capability_catalog_sha256': model_capabilities.CATALOG.sha256,
                'capability_catalog_entries': len(model_capabilities.CATALOG.entries)}


# 单例，模块导入时创建。旧的散点式 os.getenv() 也继续存在（作为 backing store），
# LBSettings 不接管它们——仅提供集中化 introspection。运维改 env 后 rolling restart
# 才能生效（与 K8s 传统一致；不做 hot reload）。
LB_SETTINGS: LBSettings = LBSettings.load()

class _JsonLogFormatter(logging.Formatter):
    """结构化 JSON 日志，便于 AKS Log Analytics / Loki / ELK 解析"""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            # Python 3.12+ 弃用 utcnow()；用 timezone-aware datetime 输出保持 "...Z" wire 格式
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        # 把额外的 LogRecord attributes（extra={...}）也带上
        for k, v in record.__dict__.items():
            if k in ("args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
                     "levelname", "levelno", "lineno", "message", "module", "msecs", "msg",
                     "name", "pathname", "process", "processName", "relativeCreated", "thread",
                     "threadName", "stack_info", "taskName"):
                continue
            try:
                json.dumps(v)
                payload[k] = v
            except (TypeError, ValueError):
                payload[k] = repr(v)
        return json.dumps(payload, ensure_ascii=False)


def _setup_logging():
    """根据 LOG_FORMAT 环境变量选择 text/json 格式；LOG_LEVEL 控制级别"""
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    fmt = os.getenv("LOG_FORMAT", "text").lower()
    handler = DiagnosticStreamHandler()
    if fmt == "json":
        handler.setFormatter(_JsonLogFormatter())
    else:
        handler.setFormatter(DiagnosticTextFormatter("%(levelname)s:%(name)s:%(message)s"))
    # 用 force=True 接管 uvicorn 默认配置
    logging.basicConfig(level=level, handlers=[default_handler(handler)], force=True)
    for name in {'main', __name__}:
        current = logging.getLogger(name)
        if not any(isinstance(f, DiagnosticFilter) for f in current.filters):
            current.addFilter(DiagnosticFilter(log_context))
    # uvicorn / httpx 的 logger 也走同一 handler
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "httpx"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
        lg.setLevel(level)
        if not any(isinstance(f, DiagnosticFilter) for f in lg.filters):
            lg.addFilter(DiagnosticFilter(log_context))


_setup_logging()
logger = logging.getLogger(__name__)


STREAM_HEARTBEAT_INTERVAL = float(os.getenv("STREAM_HEARTBEAT_INTERVAL", "15"))
COPILOT_STREAM_HIGH_WATERMARK = int(os.getenv("COPILOT_STREAM_HIGH_WATERMARK", "400"))
COPILOT_STREAM_OVERLOAD_GRACE = float(os.getenv("COPILOT_STREAM_OVERLOAD_GRACE", "30"))
COPILOT_STREAM_DISCONNECT_GRACE = float(os.getenv("COPILOT_STREAM_DISCONNECT_GRACE", "15"))
COPILOT_STREAM_MONITOR_INTERVAL = float(os.getenv("COPILOT_STREAM_MONITOR_INTERVAL", "5"))


def _csv_env_set(name: str, default: str) -> set:
    raw = os.getenv(name, default)
    return {item.strip() for item in raw.split(",") if item.strip()}


RESPONSES_ENTRY_POINT = "/v1/responses"
CHAT_ENTRY_POINT = "/v1/chat/completions"
DECISION_ENTRY_POINT = "/v1/decision"
MESSAGES_ENTRY_POINT = "/v1/messages"
IMAGES_ENTRY_POINTS = ("/v1/images/generations", "/v1/images/edits")
IMAGE_OPERATIONS = ("generations", "edits")

# GHCP 图像模型。与对话模型是不相交的候选集：上游 `/models` 把它们标成
# `capabilities.type: "image"`、只声明两个 images 入口；拿它们走 /responses 或
# /chat/completions 只会换来上游 400，反之亦然（2026-12-17 business seat 实测
# 对话模型打 images 入口回 400 `model_not_supported`）。快照只存 id，所以「是不是
# 图像模型」由这张核验表回答 —— 新上的图像模型要补进来，否则它会被当成对话模型。
COPILOT_IMAGE_MODELS = {
    # 2026-12-17 zenoren-icloud 实测：generations 200（~7s，b64_json + usage），
    # edits 以 multipart 与 JSON 两种形状都 200，`stream: true` 回 400。
    "gpt-image-2.5-flare": IMAGES_ENTRY_POINTS,
}

# Copilot 端点用 models=[] 通配时，网关无从知道上游服务哪些模型，所以这里给一份
# 静态目录。它是 **运维人工核验的时点快照，不是供应商能力认证**，上游随时可能
# 变动；下次发现条目失效时请重新核验后更新，不要凭价目表推断。
#
# 2026-10-10 用最小真实请求逐个核验。上一版 25 个条目里有 14 个实际不可用已移除：
# gpt-5 / gpt-5-nano / gpt-5-pro / gpt-5.1 / gpt-5.2 / gpt-5-codex / gpt-5.1-codex /
# o3 / o3-mini / o3-pro / o4-mini / gemini-2.5-pro / gemini-2.5-flash 均 404
# "rejected model"；gpt-5.6-cyber 是 integrator 限制（400，与模型不存在不同）。
# gpt-5.4-nano 受 integrator 限制，未收录。
#
# **gpt-6-astra 与 kimi-k3 不是「被上游拒绝」** —— 这里曾经那么写，但那一轮核验是在
# enterprise seat（ZenoRewn）上做的，而这两个模型是 **business seat 独有**，所以得到的
# 404 是「这个账户没有」而不是「这个模型不存在」。把按账户的事实记成全局的，会让人以为
# 模型不可用。2026-10-19 实测：business seat（zenoren-icloud）上 `gpt-6-astra` 经
# `/v1/responses` 正常返回 `completed`，而 `/chat/completions` 回
# 400 `unsupported_api_for_model`（«not accessible via the /chat/completions endpoint»）
# —— 它是 Responses-only，不是不可用。两者仍不收录进本表：本表只在**从未发现过能力**的
# 通配端点上作为上限使用，而它们的可用性按 SKU 分化，拿一张账户无关的表去断言会把
# enterprise seat 也宣传成能服务它们。
#
# 入口差异是实测出来的，不是推断：仅 Responses 的模型在 /chat/completions 上报
# "not accessible via the /chat/completions endpoint"，gemini 系列在
# /responses 上报 "does not support Responses API"。客户端选错入口就是 400。
OPENAI_COMPAT_DEFAULT_MODELS = {
    # 仅 Responses API
    "gpt-5.3-codex":      (RESPONSES_ENTRY_POINT,),
    # GHCP 已不再列出 gpt-5.4，但它是每个已配置 Azure OpenAI 端点声明的
    # deployment，所以这两个入口仍把它路由到 Azure —— 「GHCP 没有」不等于
    # 「网关不支持」。2026-10-26 实测那一跳回 401（invalid subscription key or
    # wrong API endpoint）：那是待修的凭据缺陷，不是模型消失，删掉条目只会把
    # 缺陷藏起来。
    "gpt-5.4":            (RESPONSES_ENTRY_POINT,),
    "gpt-5.4-nano":       (RESPONSES_ENTRY_POINT,),
    "gpt-5.6-sol":        (RESPONSES_ENTRY_POINT,),
    "gpt-5.6-terra":      (RESPONSES_ENTRY_POINT,),
    "gpt-6-astra":        (RESPONSES_ENTRY_POINT,),
    "gpt-6-luna":         (RESPONSES_ENTRY_POINT,),
    "gpt-6-sol":          (RESPONSES_ENTRY_POINT,),
    "gpt-6.1-sol":        (RESPONSES_ENTRY_POINT,),
    "gpt-6.1-terra":      (RESPONSES_ENTRY_POINT,),
    "gpt-6.2-astra":      (RESPONSES_ENTRY_POINT,),
    "gpt-6.2-sol":        (RESPONSES_ENTRY_POINT,),
    # 2026-12-12 实测：business seat（zenoren-icloud）/v1/responses completed（含
    # reasoning effort xhigh），/chat/completions 回 400 unsupported_api_for_model。
    "gpt-6.3-astra":      (RESPONSES_ENTRY_POINT,),
    "grok-4.7":           (RESPONSES_ENTRY_POINT,),
    # 两个入口都实测可用
    "gpt-5.6-luna":       (RESPONSES_ENTRY_POINT, CHAT_ENTRY_POINT),
    # 仅 Chat Completions（前四个由 Azure fallback 服务，不在 Copilot 价目表里）
    "gpt-4.1":            (CHAT_ENTRY_POINT,),
    "gpt-4.1-2025-04-14": (CHAT_ENTRY_POINT,),
    "gpt-4o":             (CHAT_ENTRY_POINT,),
    "gpt-4o-mini":        (CHAT_ENTRY_POINT,),
    # 2026-12-18 实测（business seat）：上游 /v1/responses 回 400 «does not support
    # Responses API»，chat 200（含流式）。网关的 Responses 入口由
    # `responses_chat_bridge` 翻译成 chat 服务（Codex 只说 Responses），所以两个入口都
    # 声明；关掉桥（RESPONSES_CHAT_BRIDGE_MODELS=""）时 Responses 那一项随之移除。
    # 同日 grok-4.6 / gemini-3.8-flash / gemini-4-argon 两个入口都回 400
    # model_deprecated，已移出本表。2026-12-22 mai-code-1.1-flash 从两个账户的 capability
    # 与官方价目页同时消失，一并移出。
    "gemini-4-carbon":    (RESPONSES_ENTRY_POINT, CHAT_ENTRY_POINT),
    "gemini-4-hydrogen":  (RESPONSES_ENTRY_POINT, CHAT_ENTRY_POINT),
    "gemini-4-neon":      (RESPONSES_ENTRY_POINT, CHAT_ENTRY_POINT),
}
# 2026-10-26 重新核验的结果都在 tests/test_model_catalog.py 里，包括两条**有意
# 不收录**：`gpt-5.6-sol-fast` 与 `mai-code-2-flash` 实测可用但官方价目页没有它们
# 的费率（本目录保证每个条目都能被某张表计价）；`kimi-k3` 上游有而网关服务不了，
# 原因是运维策略（企业号无该能力 + business 号的 allowed_models 不含它），不是
# 上游缺失。三者都仍可被显式请求。

# Responses → Chat 桥接的模型（逗号分隔；空串 = 关闭）。默认是 2026-12-18 逐个核验过的
# 三个 gemini-4。名单外的模型在 Responses 入口原样转发，行为与引入桥接前一致。
RESPONSES_CHAT_BRIDGE_MODELS = frozenset(
    m.strip().lower() for m in os.getenv(
        "RESPONSES_CHAT_BRIDGE_MODELS", ",".join(sorted(responses_chat_bridge.DEFAULT_MODELS))).split(",")
    if m.strip())
for _model in responses_chat_bridge.DEFAULT_MODELS - RESPONSES_CHAT_BRIDGE_MODELS:
    # 没有桥就没有 Responses 入口：目录不能宣传一个会 400 的入口。
    if _model in OPENAI_COMPAT_DEFAULT_MODELS:
        OPENAI_COMPAT_DEFAULT_MODELS[_model] = tuple(
            e for e in OPENAI_COMPAT_DEFAULT_MODELS[_model] if e != RESPONSES_ENTRY_POINT)

# 保留 id 视图供既有调用方与测试使用。
OPENAI_COMPAT_DEFAULT_MODEL_IDS = tuple(OPENAI_COMPAT_DEFAULT_MODELS)

# Databricks 上的 Claude 模型只走 /v1/messages —— claude-* 在 OpenAI 风格入口
# 按不变量一律拒绝，所以这里绝不能标注那两个入口。2026-10-10 逐个真实请求核验。
# Fable 不收录：实测受 region 限制（6 次仅 2 次成功，其余 NOT_FOUND "not
# available in your region"），放进发现目录等于广告一个多数端点会失败的模型；
# 它仍可被显式请求。
DATABRICKS_CLAUDE_MODELS = {
    "databricks-claude-opus-5-5":   (MESSAGES_ENTRY_POINT,),
    "databricks-claude-opus-5":     (MESSAGES_ENTRY_POINT,),
    "databricks-claude-opus-4-8":   (MESSAGES_ENTRY_POINT,),
    "databricks-claude-opus-4-7":   (MESSAGES_ENTRY_POINT,),
    "databricks-claude-opus-4-6":   (MESSAGES_ENTRY_POINT,),
    "databricks-claude-opus-4-5":   (MESSAGES_ENTRY_POINT,),
    "databricks-claude-sonnet-5-5": (MESSAGES_ENTRY_POINT,),
    "databricks-claude-sonnet-5":   (MESSAGES_ENTRY_POINT,),
    "databricks-claude-sonnet-4-6": (MESSAGES_ENTRY_POINT,),
    "databricks-claude-sonnet-4-5": (MESSAGES_ENTRY_POINT,),
    "databricks-claude-haiku-5-5":  (MESSAGES_ENTRY_POINT,),
    "databricks-claude-haiku-4-5":  (MESSAGES_ENTRY_POINT,),
}

OPENAI_CHAT_TO_RESPONSES_MODELS = _csv_env_set(
    "OPENAI_CHAT_TO_RESPONSES_MODELS",
    "gpt-5.5,gpt-5-codex,gpt-5.6-sol,gpt-5.6-luna,gpt-5.6-terra",
)
OPENAI_CHAT_TO_RESPONSES_MODELS_LOWER = {model.lower() for model in OPENAI_CHAT_TO_RESPONSES_MODELS}
RESPONSES_ADAPTER_UNSUPPORTED_SAMPLING_FIELDS = ("temperature", "top_p")


def _is_anthropic_model(model_name: str) -> bool:
    """Return True if the model belongs to the Anthropic/Databricks tab (not Copilot/OpenAI)."""
    m = model_name.lower()
    return not (m.startswith(("gpt-", "o1", "o3", "o4", "gemini")) or m in OPENAI_CHAT_TO_RESPONSES_MODELS_LOWER)


@observed_phase('cleanup')
async def _join_cleanup_task(task):
    """Join an owned task despite level cancellation or repeated Task.cancel()."""
    CLEANUP.watch(task)
    cancelled = None
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                cancelled = exc
        result = task.result()
    if cancelled is not None:
        raise cancelled
    return result


async def _finish_cleanup(awaitable):
    """Retain and join cleanup before re-raising cancellation to its waiter."""
    return await _join_cleanup_task(asyncio.create_task(awaitable))


class _OwnedResponseStream(httpx.AsyncByteStream):
    """Keep the first stream close owned, including HTTPX's implicit EOF close.

    Response.is_closed is set *before* HTTPX awaits stream.aclose(). Shielding a
    later Response.aclose cannot repair an interrupted first close. Retain one
    task on the response's stream, and make every stream close join that task.
    Reads remain cancellable via AnyIO scopes, so httpcore's own error-path
    close shields also work. No scope spans a yield and read=None is abortable.
    """

    def __init__(self, stream):
        self._stream = stream
        self._close_task = None

    async def _next_chunk(self, iterator):
        # httpcore also self-closes *inside* __anext__ on read error/cancellation.
        # Translate caller Task.cancel into scope cancellation, which its internal
        # close shields honor. Never raw-cancel this read worker: it may be closing.
        scope = anyio.CancelScope()

        async def read():
            with scope:
                return await anext(iterator)

        task = asyncio.create_task(read())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            scope.cancel()  # also effective if read() has not started yet
            try:
                await _join_cleanup_task(task)
            except (Exception, asyncio.CancelledError):
                pass  # Retrieve the read outcome; preserve caller cancellation.
            raise

    async def __aiter__(self):
        iterator = self._stream.__aiter__()
        while True:
            try:
                chunk = await self._next_chunk(iterator)
            except StopAsyncIteration:
                return
            yield chunk

    async def aclose(self):
        # No await between checking and storing: concurrent callers share one task.
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._stream.aclose())
        await _join_cleanup_task(self._close_task)


async def _close_owned_response(response):
    """Join transport cleanup even if HTTPX's early closed flag skips aclose."""
    try:
        await response.aclose()
    finally:
        if isinstance(response, httpx.Response) and isinstance(response.stream, _OwnedResponseStream):
            await response.stream.aclose()


async def _close_stream_resources(pump_task, response):
    """Stop body reads before returning the response's pool slot."""
    if pump_task is not None:
        if not pump_task.done():
            pump_task.cancel()
        try:
            await pump_task
        except BaseException:  # Retrieve the pump outcome on every exit path.
            pass
    if response is not None:
        try:
            await _close_owned_response(response)
        except Exception:
            pass  # Preserve existing stream-error handling.


async def _bounded_error_body(response):
    if (isinstance(response, httpx.Response)
            and isinstance(response.stream, httpx.AsyncByteStream)
            and not isinstance(response.stream, _OwnedResponseStream)):
        response.stream = _OwnedResponseStream(response.stream)

    async def close_owned(current):
        await _finish_cleanup(_close_owned_response(current))

    return await read_error_body(response, close=close_owned)


async def _guard_upstream_error_response(response):
    # HTTPX hooks run before non-stream post() automatically buffers the body.
    if (isinstance(response, httpx.Response)
            and isinstance(response.stream, httpx.AsyncByteStream)
            and not isinstance(response.stream, _OwnedResponseStream)):
        response.stream = _OwnedResponseStream(response.stream)
    headers_received()
    if response.status_code >= 400 or response.headers.get('content-type', '').lower().startswith('text/html'):
        await _bounded_error_body(response)


async def _await_with_heartbeat(awaitable, heartbeat: bytes, interval: float = STREAM_HEARTBEAT_INTERVAL):
    """Yield heartbeats while waiting for headers; own the result until transfer.

    Callers must explicitly close this iterator (aclosing), assign a yielded
    result before their next await, and then close that response themselves.
    """
    async def send_and_own_response():
        result = await awaitable
        # Install inside the send owner, with no intervening await after headers,
        # before consumption, transfer, or send-finish/cancel-race reclamation.
        if (isinstance(result, httpx.Response)
                and isinstance(result.stream, httpx.AsyncByteStream)
                and not isinstance(result.stream, _OwnedResponseStream)):
            result.stream = _OwnedResponseStream(result.stream)
        return result

    task = asyncio.create_task(send_and_own_response())
    transferred = False

    async def reclaim_untransferred_result():
        if not task.done():
            task.cancel()
        try:
            result = await task
        except BaseException:  # Retrieve task failure; preserve caller outcome.
            return
        if not transferred and isinstance(result, httpx.Response):
            await _close_owned_response(result)

    try:
        while True:
            # Do not confuse an upstream TimeoutError with the heartbeat timer.
            done, _ = await asyncio.wait({task}, timeout=interval)
            if not done:
                yield ("heartbeat", heartbeat)
                continue
            result = task.result()
            # There is no cancellation checkpoint between transfer and yield.
            transferred = True
            yield ("result", result)
            return
    finally:
        await _finish_cleanup(reclaim_untransferred_result())


async def _await_with_disconnect(awaitable, disconnect_checker, interval: float = 1.0):
    """Await buffered work while cancelling it promptly after downstream disconnect."""
    task = asyncio.create_task(awaitable)
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=interval)
            if done:
                return await task
            if disconnect_checker is not None and await disconnect_checker():
                task.cancel()
                try:
                    await task
                except BaseException:  # noqa: BLE001 - preserve the downstream outcome below
                    pass
                raise HTTPException(
                    status_code=499,
                    detail={"error": {"message": "Client disconnected while waiting for buffered upstream response"}},
                )
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001
                pass


class _LifecycleAsyncIterator:
    """Ensure an async response iterator releases its request lease on every exit path."""

    def __init__(self, iterator, release):
        self._iterator = iterator
        self._release = release

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await anext(self._iterator)
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self):
        await _finish_cleanup(self._close_and_release())

    async def _close_and_release(self):
        try:
            await self._iterator.aclose()
        finally:
            await self._release()


class _LifecycleStreamingResponse(StreamingResponse):
    """Close the body iterator even when the downstream ASGI send fails.

    Starlette does not guarantee ``body_iterator.aclose()`` after an OSError from
    ``send()``. That is exactly the disconnect window where an upstream stream can
    otherwise retain its httpx response and endpoint request slot.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Headers precede upstream execution in the existing streaming contract.
        # Fence automatic replay up front, including a later ambiguous failure.
        self.headers['X-Should-Retry'] = 'false'

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            close = getattr(self.body_iterator, "aclose", None)
            if close is not None:
                await _finish_cleanup(close())


# ==================== SSE 终止事件辅助 ====================

def _apply_request_id_prefix(message: str, metadata: Optional[dict]) -> str:
    """Prepend ``[req=<request_id>]`` to ``message`` when metadata carries one.

    Rationale: Codex-rs's SSE parser (see openai/codex `codex-api/src/sse/responses.rs`)
    only deserializes these fields from an ``error`` payload: ``type / code /
    message / plan_type / resets_at / misalignment``. It does NOT read
    ``error.metadata`` or a nested ``error.request_id``. Codex does read the
    HTTP response header ``x-request-id`` (constant ``REQUEST_ID_HEADER``), but
    that only helps for streams that fail during the header phase — once we're
    inside an SSE event, only fields Codex actually deserialises reach the user.

    Prefixing the ``message`` guarantees the request_id survives to every
    client, whether it prints ``error.message`` verbatim, ignores metadata, or
    swallows response headers.
    """
    if not metadata:
        return message
    rid = metadata.get("request_id")
    if not rid:
        return message
    if message.startswith("[req="):
        return message
    return f"[req={rid}] {message}"


def _sse_terminal_error(api_type: str, code: str, message: str,
                        metadata: Optional[dict] = None) -> bytes:
    """Emit a properly formatted terminal SSE error for the target API shape.

    Codex, the OpenAI JS SDK, and other Responses-API clients ``serde_json`` the
    payload after each ``data:`` line. Sending ``data: [DONE]`` (a Chat/Completions
    marker) on a Responses-API stream makes those clients report
    ``error decoding response body`` because ``[DONE]`` is not valid JSON. Route
    the terminal event based on ``api_type``:

      - ``responses`` -> ``data: {"type":"response.failed", ...}`` (no ``[DONE]``)
      - ``chat``      -> ``data: {"error": ...}`` followed by ``data: [DONE]``

    ``metadata`` (optional): the ``request_id`` inside it is prefixed onto
    ``message`` so Codex-rs (which does not parse ``error.metadata``) still
    surfaces the ID to the user. The full metadata dict is also emitted under
    ``error.metadata`` as structured backup for clients that DO read it (curl,
    OpenAI Python SDK, some enterprise wrappers).
    """
    note_local_terminal(code)
    message = _apply_request_id_prefix(message, metadata)
    error_body: dict = {"code": code, "message": message,
                        "retryable": False, "execution_certainty": "unknown"}
    if telemetry_request_id():
        error_body['lb_request_id'] = telemetry_request_id()
    if metadata:
        error_body["metadata"] = metadata
    if api_type == "responses":
        payload = {"type": "response.failed", "response": {"error": error_body}}
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
    if api_type == "messages":
        payload = {"type": "error", "error": error_body}
        return f"event: error\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
    payload = {"error": error_body}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode()


def _sse_terminal_from_upstream_detail(api_type: str, upstream_detail: dict,
                                       metadata: Optional[dict] = None) -> bytes:
    """Emit terminal SSE preserving an upstream-provided error envelope.

    Some paths already produced an ``upstream_detail`` dict shaped as
    ``{"error": {...}}`` (via ``_build_upstream_error_detail``). For the
    Responses API we wrap it inside a ``response.failed`` event; for Chat we
    forward it verbatim followed by ``[DONE]``. ``metadata`` (optional) merges
    into ``error.metadata`` AND its ``request_id`` is prefixed onto
    ``error.message`` — see ``_sse_terminal_error`` for rationale.
    """
    upstream_detail = upstream_detail or {}
    error = dict(upstream_detail.get("error") or {"message": "upstream error"})
    if telemetry_request_id():
        error['lb_request_id'] = telemetry_request_id()
    if metadata:
        merged = dict(error.get("metadata") or {})
        merged.update(metadata)
        error["metadata"] = merged
        if isinstance(error.get("message"), str):
            error["message"] = _apply_request_id_prefix(error["message"], metadata)
    if api_type == "responses":
        payload = {"type": "response.failed", "response": {"error": error}}
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
    if api_type == 'messages':
        return f"event: error\ndata: {json.dumps({'type':'error','error':error},ensure_ascii=False)}\n\n".encode()
    payload_dict = {"error": error}
    return f"data: {json.dumps(payload_dict, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode()


def _stream_capability_error(provider, api_type, model, body, endpoint_alias, *, metadata=None):
    """Recheck a retry target before admission; an active SSE needs a terminal."""
    try:
        observe_route_budget(provider, api_type, model, body, endpoint_alias)
    except model_capabilities.CapabilityRejection as exc:
        note_generation('failed')
        return _sse_terminal_from_upstream_detail(api_type, exc.detail, metadata=metadata)
    return None


def _request_id_response_headers(request_id: Optional[str]) -> dict:
    """Build the ``X-Request-Id`` / ``OpenAI-Request-Id`` header pair.

    Codex-rs reads ``x-request-id`` verbatim (see openai/codex
    `codex-api/src/sse/responses.rs::REQUEST_ID_HEADER`). ``openai-request-id``
    is the newer name some OpenAI-flavored SDKs prefer; sending both maximises
    the chance the client attaches the ID to its user-visible error message
    even for a stream that dies before any SSE event is emitted.
    """
    if not request_id:
        return {}
    return {
        "X-Request-Id": request_id,
        "OpenAI-Request-Id": request_id,
    }


def _log_copilot_request_end(*, outcome: str, level: int, request_id: Optional[str],
                             endpoint_name: str, model: str, api_type: str, elapsed: float,
                             **extra) -> None:
    """One-line structured request-end log for Copilot (stream + non-stream share it).

    Grep-friendly ``key=value`` shape so a support engineer can pivot on any
    field (`req=<id>`, `outcome=truncated`, `endpoint=gh-account-1`,
    `model=gpt-5-codex`) without touching /metrics. Streaming path enriches
    with the loop-local diagnostics via ``**extra``.
    """
    fields = {
        "req": request_id or "-",
        "endpoint": endpoint_name,
        "model": model,
        "api_type": api_type,
        "outcome": outcome,
        "elapsed": f"{elapsed:.3f}s",
    }
    fields.update(extra)
    parts = " ".join(f"{k}={v}" for k, v in fields.items())
    logger.log(level, f"[Copilot request_end] {parts}",
               extra={"kind": "copilot_request_end", **fields})


def _escape_label(value: str) -> str:
    """Escape a Prometheus label value per the exposition format.

    Only backslash, double-quote, and newline require escaping; every other byte
    is passed through. Model names in this project are ASCII (e.g. ``gpt-5-codex``),
    so this is defensive — a stray double-quote in an api_type or model must never
    corrupt the /metrics output.
    """
    return value.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")


def _positive_byte_limit(name: str, default: int) -> int:
    """Operational bytes, not model limits. Reject unlimited/non-integral settings."""
    raw = os.environ.get(name, str(default))
    if not re.fullmatch(r"[0-9]+", raw) or not 0 < int(raw) <= sys.maxsize:
        raise ValueError(f"{name} must be a positive integer <= sys.maxsize")
    return int(raw)


PER_PENDING_EVENT = _positive_byte_limit("PER_PENDING_EVENT", 8 * 1024 * 1024)
PER_PROCESS_TOTAL_RETAINED_STREAM_BUFFER = _positive_byte_limit(
    "PER_PROCESS_TOTAL_RETAINED_STREAM_BUFFER", 64 * 1024 * 1024)
if PER_PENDING_EVENT > PER_PROCESS_TOTAL_RETAINED_STREAM_BUFFER:
    raise ValueError("PER_PENDING_EVENT must not exceed PER_PROCESS_TOTAL_RETAINED_STREAM_BUFFER")


class _LocalStreamLimit(Exception):
    code = "protocol_buffer_limit"


class _LocalObserverError(Exception):
    code = "local_observer_error"


class _RetainedStreamBudget:
    """One process/event-loop budget for owned decoded queues and pending frames.

    Not an RSS bound: transport, compressed input, decoding/JSON/copy temporaries,
    ASGI and kernel buffers are outside this accounting.
    """
    def __init__(self, limit):
        self.limit = limit
        self.retained = 0
        self.peak = 0

    def acquire(self, size):
        if size > self.limit - self.retained:
            raise _LocalStreamLimit("local_resource_limit: aggregate retained stream buffer exhausted")
        self.retained += size
        self.peak = max(self.peak, self.retained)

    def release(self, size):
        self.retained -= size
        assert self.retained >= 0


_STREAM_BUFFER_BUDGET = _RetainedStreamBudget(PER_PROCESS_TOTAL_RETAINED_STREAM_BUFFER)
_SSE_NEWLINE = re.compile(rb"[\r\n]")


def _record_identity_summary(proxy, mode, summary, model, request_id):
    """One bounded summary per enabled request; IDs and payloads never enter it."""
    stats = getattr(proxy, 'responses_item_identity_stats', None)
    if stats is None:
        stats = proxy.responses_item_identity_stats = {}
    totals = stats.setdefault(mode, {})
    values = {key: summary.get(key, 0) for key in ('drift_items', 'rewritten_frames')}
    values.update(requests=1, rewritten_requests=int(summary.get('rewritten_frames', 0) > 0),
                  unsupported_requests=int(summary.get('unsupported_events', 0) > 0))
    for key, value in values.items():
        totals[key] = totals.get(key, 0) + value
    reason = summary.get('failure_reason')
    if reason:
        totals[reason] = totals.get(reason, 0) + 1
    totals['peak_mapping_bytes'] = max(totals.get('peak_mapping_bytes', 0), summary.get('peak_mapping_bytes', 0))
    log_event({'kind': 'copilot_response_identity', 'provider': 'copilot', 'api_type': 'responses',
               'model': model, 'request_id': request_id, 'identity_mode': mode,
               'reason': reason or 'none', 'identity_unsupported_reason': summary.get('unsupported_reason'),
               **{f'identity_{key}': summary.get(key, 0) for key in
                  ('drift_items', 'rewritten_frames', 'mapped_items', 'aliases',
                   'peak_mapping_bytes', 'unsupported_events')}})


def _preserve_identity_failure_usage(observation, frame):
    """Retain reported terminal usage without offering/settling a successful terminal."""
    if observation is None:
        return
    try:
        _, data, _ = _parse_sse_event_block(frame.decode('utf-8-sig', errors='replace'), responses=True)
        if data and data.get('type') in ('response.completed', 'response.failed', 'response.incomplete'):
            response = data.get('response')
            if isinstance(response, dict):
                observation._usage(response.get('usage'))
    except Exception:
        # Usage observation must not mask the original local compatibility error.
        log_event({'kind': 'copilot_response_identity_usage_error', 'reason': 'identity_transform_error'})


class _SSEFramer:
    """Complete original-wire frames only; CRLF/CR/LF and split UTF-8/BOM.

    Byte scanning is safe for UTF-8: CR/LF cannot occur inside a multibyte code
    point. Decode only complete frames using WHATWG replacement semantics. The
    cap includes framing bytes; no cap applies to the sum of released events.
    """
    def __init__(self, budget=None, limit=None):
        self.budget = budget if budget is not None else _STREAM_BUFFER_BUDGET
        self.limit = PER_PENDING_EVENT if limit is None else limit
        self.pending = bytearray()
        self.line_size = 0
        self.after_cr = False
        self.ready = False
        self.first_frame = True
        self.events = 0
        self.decoded_bytes = 0
        self.peak_pending = 0

    def _append(self, data):
        size = len(data)
        if size > self.limit - len(self.pending):
            raise _LocalStreamLimit("local_resource_limit: pending SSE event exceeds PER_PENDING_EVENT")
        self.budget.acquire(size)
        try:
            self.pending.extend(data)
        except BaseException:
            self.budget.release(size)
            raise
        self.peak_pending = max(self.peak_pending, len(self.pending))

    def _emit(self):
        # The yielded bytes remain charged until the caller resumes/closes feed.
        size = len(self.pending)
        frame = bytes(self.pending)
        self.pending = bytearray()
        self.ready = False
        self.events += 1
        try:
            yield frame
        finally:
            self.budget.release(size)

    def feed(self, chunk):
        self.decoded_bytes += len(chunk)
        pos = 0
        while pos < len(chunk):
            if self.after_cr:
                self.after_cr = False
                if chunk[pos] == 10:
                    self._append(chunk[pos:pos+1])
                    pos += 1
                if self.ready:
                    yield from self._emit()
                if pos == len(chunk):
                    break
            match = _SSE_NEWLINE.search(chunk, pos)
            end = match.start() if match else len(chunk)
            self._append(memoryview(chunk)[pos:end])
            self.line_size += end - pos
            pos = end
            if match is None:
                break
            byte = chunk[pos]
            self._append(chunk[pos:pos+1])
            pos += 1
            # Only a leading BOM is ignored in the semantic first line.
            bom_only = self.first_frame and self.line_size == 3 and self.pending[:3] == b"\xef\xbb\xbf"
            self.ready = self.line_size == 0 or bom_only
            self.line_size = 0
            self.first_frame = False
            self.after_cr = byte == 13
            if self.ready and not self.after_cr:
                yield from self._emit()

    def eof(self):
        # A final CR is a complete line ending; never append a missing delimiter.
        if self.ready:
            yield from self._emit()

    def close(self):
        self.budget.release(len(self.pending))
        self.pending = bytearray()


class _SSEWireOutput:
    """A BOM stays initial only if no local heartbeat has already been sent."""
    def __init__(self):
        self.started = False
        self.first_frame = True

    def heartbeat(self, value):
        self.started = True
        return value

    def frame(self, value):
        if self.first_frame and self.started and value.startswith(b"\xef\xbb\xbf"):
            value = value[3:]
        self.first_frame = False
        self.started = True
        return value


async def _decoded_stream_chunks(response):
    """Use supported HTTPX raw iteration for bounded single-gzip expansion.

    HTTPX aiter_bytes(chunk_size=...) slices *after* decompression, not before.
    For other/stacked encodings or preconsumed test responses, use its supported
    decoder and immediately check each allocated delivery before queue retention.
    No private transport/decoder replacement; _OwnedResponseStream stays installed.
    """
    encoding = response.headers.get("content-encoding", "").strip().lower() if hasattr(response, "headers") else ""
    if isinstance(response, httpx.Response) and encoding == "gzip" and not response.is_stream_consumed:
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        async for raw in response.aiter_raw():
            pending = raw
            while pending:
                if decoder.eof:
                    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
                try:
                    decoded = decoder.decompress(pending, 16384)
                except zlib.error as exc:
                    raise httpx.DecodingError("Invalid upstream gzip stream") from exc
                pending = decoder.unused_data if decoder.eof else decoder.unconsumed_tail
                if decoded:
                    yield decoded
        if not decoder.eof:
            raise httpx.DecodingError("Incomplete upstream gzip stream")
    else:
        async for chunk in response.aiter_bytes():
            yield chunk


async def _framed_sse(response, *, on_activity=None, on_queue_full=None, on_pump=None, metrics=None):
    """Own byte-charged pump, current delivery and pending frame until cleanup.

    Pressure fails only this stream; no waiting for global memory while holding
    a partial frame. Queue item count remains 64 as a secondary backpressure cap.
    """
    budget = _STREAM_BUFFER_BUDGET
    framer = _SSEFramer(budget)
    queue = asyncio.Queue(maxsize=64)
    queued_bytes = 0
    pressure = None
    if metrics is None:
        metrics = {}
    metrics.update(decoded_bytes=0, decoded_deliveries=0, frames=0,
                   pending_eof_bytes=0, peak_pending_bytes=0)

    async def pump():
        nonlocal queued_bytes, pressure
        try:
            async with aclosing(_decoded_stream_chunks(response)) as deliveries:
                async for chunk in deliveries:
                    # Fallback HTTPX decoders may already have allocated a huge chunk.
                    # Check before retaining/queuing it, then close on failure.
                    metrics["decoded_bytes"] += len(chunk)
                    metrics["decoded_deliveries"] += 1
                    budget.acquire(len(chunk))
                    queued_bytes += len(chunk)
                    if on_activity:
                        on_activity()
                    if queue.full() and on_queue_full:
                        on_queue_full()
                    await queue.put(("chunk", chunk))
                    chunk = None
            await queue.put(("eof", None))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            if isinstance(exc, _LocalStreamLimit):
                # Drop the oversized delivery and its traceback before potentially
                # waiting for the downstream consumer. Close upstream immediately.
                pressure = _LocalStreamLimit(str(exc))
                chunk = None
                exc = pressure
                while not queue.empty():
                    kind, value = queue.get_nowait()
                    if kind == "chunk":
                        budget.release(len(value))
                        queued_bytes -= len(value)
                    value = None
                await _finish_cleanup(_close_stream_resources(None, response))
            await queue.put(("error", exc))

    task = asyncio.create_task(pump())
    if on_pump:
        on_pump(task, queue)
    try:
        while True:
            try:
                kind, chunk = await asyncio.wait_for(queue.get(), STREAM_HEARTBEAT_INTERVAL)
            except asyncio.TimeoutError:
                yield None
                continue
            if pressure is not None:
                raise pressure
            if kind == "error":
                raise chunk
            if kind == "eof":
                metrics["pending_eof_bytes"] = 0 if framer.ready else len(framer.pending)
                with closing(framer.eof()) as frames:
                    for frame in frames:
                        metrics["frames"] += 1
                        metrics["peak_pending_bytes"] = framer.peak_pending
                        yield frame
                return
            # This delivery stays charged while feed is suspended at a frame.
            with closing(framer.feed(chunk)) as frames:
                for frame in frames:
                    metrics["frames"] += 1
                    metrics["peak_pending_bytes"] = framer.peak_pending
                    yield frame
            budget.release(len(chunk))
            queued_bytes -= len(chunk)
            chunk = None
    finally:
        try:
            await _finish_cleanup(_close_stream_resources(task, response))
        finally:
            metrics["peak_pending_bytes"] = framer.peak_pending
            framer.close()
            budget.release(queued_bytes)
            # Remove references as well as accounting after the pump has joined.
            while not queue.empty():
                queue.get_nowait()


_RESPONSES_EVENT_FIELDS = frozenset((
    "type", "headers", "metadata", "response", "item", "item_id", "call_id",
    "delta", "text", "summary_index", "content_index", "safety_buffering",
))


def _finite_json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


class _SSEJSONObject(dict):
    """Keep root typed-field duplicates visible; nested Value remains last-wins."""
    def __init__(self, pairs):
        super().__init__()
        self.duplicate_typed_field = False
        for key, value in pairs:
            # Check before overwriting: even discarded provider values must be
            # valid Unicode scalars. Nested objects have already been checked.
            pending = [key, value]
            while pending:
                item = pending.pop()
                if isinstance(item, str):
                    item.encode("utf-8")  # Reject lone surrogates, not valid pairs.
                elif isinstance(item, list):
                    pending.extend(item)
            if key in self and key in _RESPONSES_EVENT_FIELDS:
                self.duplicate_typed_field = True
            self[key] = value


def _parse_sse_event_block(event_block: str, *, responses=False) -> tuple[Optional[str], Optional[dict], bool]:
    """WHATWG fields; JSON discriminator, not event header, determines API type."""
    event_name = None
    data_lines = []
    for line in event_block.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not line or line.startswith(":"):
            continue
        key, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if key == "event":
            event_name = value or None
        elif key == "data":
            data_lines.append(value)
    data = "\n".join(data_lines)
    try:
        parsed = json.loads(
            data, object_pairs_hook=_SSEJSONObject, parse_float=_finite_json_float,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        ) if data_lines else None
        # Codex first deserializes ResponsesStreamEvent, whose root fields are
        # typed. Nested response/item/metadata are serde_json::Value; their
        # duplicates remain last-wins, including later-deserialized usage.
        if responses and isinstance(parsed, _SSEJSONObject) and parsed.duplicate_typed_field:
            parsed = None
    except (ValueError, RecursionError):
        parsed = None
    return event_name, parsed if isinstance(parsed, dict) else None, data == "[DONE]"


def _i64(value):
    return type(value) is int and -(2**63) <= value < 2**63


def _valid_responses_completed(response):
    """Pinned Codex ResponseCompleted/Usage fields, not an invented token ceiling."""
    if not isinstance(response, dict) or not isinstance(response.get("id"), str):
        return False
    if response.get("end_turn") is not None and type(response["end_turn"]) is not bool:
        return False
    metadata = response.get("usage_metadata")
    if metadata is not None and (not isinstance(metadata, dict) or
            metadata.get("amount") is not None and not isinstance(metadata["amount"], str)):
        return False
    usage = response.get("usage")
    if usage is not None:
        if not isinstance(usage, dict) or not all(_i64(usage.get(k)) for k in ("input_tokens", "output_tokens", "total_tokens")):
            return False
        for field_name, required in (("input_tokens_details", "cached_tokens"), ("output_tokens_details", "reasoning_tokens")):
            details = usage.get(field_name)
            if details is not None:
                if not isinstance(details, dict) or not _i64(details.get(required)):
                    return False
                if field_name == "input_tokens_details" and not _i64(details.get("cache_write_tokens", 0)):
                    return False
        units = usage.get("codex_rollout_budget_units")
        if units is not None and (type(units) not in (int, float) or type(units) is float and not math.isfinite(units)):
            return False
    # Explicit contradictory outcome must not be counted as successful generation.
    return response.get("status", "completed") == "completed" and not response.get("error") and not response.get("incomplete_details")


class _SSEObservation:
    """Keep terminal validity, generation outcome and account attribution separate."""
    def __init__(self, api_type):
        self.api_type = api_type
        self.frame_has_content = False
        timing_begin_stream()
        self.first = True
        self.first_event = None
        self.last_event = None
        self.terminal = None
        self.finish_reason = None
        self.neutral = False
        self.upstream_error_code = None
        self.upstream_error_type = None
        self.usage = {}
        self.usage_recorded = False
        self.input_tokens = self.output_tokens = self.cache_read_tokens = self.cache_creation_tokens = 0

    def observe(self, frame):
        try:
            self._observe(frame)
            if self.terminal:
                note_generation('incomplete' if self.terminal == 'completed' and self.finish_reason in
                                ('max_tokens', 'length', 'content_filter') else self.terminal)
                if self.outcome == 'incomplete':
                    note_reason('output_limit')
        except Exception as exc:
            # A bug in local observation is never evidence of endpoint failure.
            raise _LocalObserverError("Local stream observer failed; upstream outcome unknown") from exc

    @property
    def outcome(self):
        if self.terminal == 'completed':
            return 'incomplete' if self.finish_reason in ('max_tokens','length','content_filter') else 'completed'
        return self.terminal if self.terminal in ('incomplete','failed') else 'failed'

    def _observe(self, frame):
        self.frame_has_content = False
        text = frame.decode("utf-8-sig" if self.first else "utf-8", errors="replace")
        self.first = False
        header, data, done = _parse_sse_event_block(text, responses=self.api_type == "responses")
        kind = data.get("type") if data else None
        if not isinstance(kind, str):
            kind = None
        name = kind or header
        if data and (name in EVENT_NAMES or self.api_type == 'chat' and isinstance(data.get('choices'), list)):
            observe_event()
            if self.api_type == 'responses':
                self.frame_has_content = kind in ('response.output_text.delta', 'response.function_call_arguments.delta', 'response.refusal.delta') and isinstance(data.get('delta'), str) and bool(data['delta'])
            elif self.api_type == 'messages':
                delta = data.get('delta')
                self.frame_has_content = kind == 'content_block_delta' and isinstance(delta, dict) and any(
                    isinstance(delta.get(key), str) and bool(delta[key]) for key in ('text', 'partial_json', 'thinking'))
            else:
                choices = data.get('choices')
                self.frame_has_content = isinstance(choices, list) and any(
                    isinstance(choice, dict) and isinstance(choice.get('delta'), dict) and (
                        isinstance(choice['delta'].get('content'), str) and bool(choice['delta']['content'])
                        or isinstance(choice['delta'].get('refusal'), str) and bool(choice['delta']['refusal'])
                        or isinstance(choice['delta'].get('tool_calls'), list) and bool(choice['delta']['tool_calls']))
                    for choice in choices)
        if name:
            self.first_event = self.first_event or name
            self.last_event = name
        if self.terminal:
            return
        response = data.get("response") if data else None
        if isinstance(response, dict):
            note_reported_model(response.get('model'))
        elif data and self.api_type == 'chat':
            note_reported_model(data.get('model'))
        elif data and kind == 'message_start' and isinstance(data.get('message'), dict):
            note_reported_model(data['message'].get('model'))
        if self.api_type == "responses" and data:
            # Fields in pinned ResponsesStreamEvent are typed even on terminals.
            for key in ("item_id", "call_id", "delta", "text"):
                if data.get(key) is not None and not isinstance(data[key], str):
                    return
            for key in ("summary_index", "content_index"):
                if data.get(key) is not None and not _i64(data[key]):
                    return
        error = None
        if self.api_type == "responses":
            if kind == "response.completed" and _valid_responses_completed(response):
                self.terminal = "completed"
                self._usage(response.get("usage"), "input_tokens", "output_tokens", "input_tokens_details")
            elif kind in ("response.failed", "response.incomplete"):
                # Pinned Codex surfaces these discriminators as errors even when
                # their optional error/reason details are absent or malformed.
                self.terminal = kind.split(".")[1]
                response = response if isinstance(response, dict) else {}
                self._usage(response.get('usage'))
                error = response.get("error")
                details = response.get("incomplete_details")
                self.neutral = (kind == "response.incomplete" and isinstance(details, dict)
                                and details.get("reason") == "max_output_tokens")
        elif self.api_type == "chat":
            if done:
                self.terminal = "completed"
            elif data:
                self._usage(data.get("usage"), "prompt_tokens", "completion_tokens", "prompt_tokens_details")
                for choice in data.get('choices', []) if isinstance(data.get('choices'), list) else []:
                    if isinstance(choice, dict) and choice.get('finish_reason') in ('length', 'content_filter'):
                        self.finish_reason = choice['finish_reason']
        else:
            if kind == "message_stop":
                self.terminal = "completed"
            elif kind == "message_start":
                message = data.get("message")
                self._usage(message.get("usage") if isinstance(message, dict) else None)
            elif kind == "message_delta":
                self._usage(data.get("usage"))
                if isinstance(data.get('delta'), dict):
                    self.finish_reason = data['delta'].get('stop_reason') or self.finish_reason
        if data and (kind == "error" or self.api_type == "chat" and isinstance(data.get("error"), dict)):
            self.terminal = "error"
            error = data.get("error", data)
        if isinstance(error, dict):
            # Bounded identifiers only; never the upstream message text.
            self.upstream_error_code = safe_identifier(str(error.get('code') or ''), 'unknown') if error.get('code') is not None else None
            self.upstream_error_type = safe_identifier(str(error.get('type') or ''), 'unknown') if error.get('type') is not None else None
            reason = failure_reason({'error':error})
            note_failure(reason, origin='upstream_stream')
            # Narrow request-local evidence only. Auth/quota/overload/server and
            # unknown EOF/errors remain conservative endpoint failures.
            self.neutral = self.neutral or reason in ('context_window_exceeded','invalid_input','output_limit')
        elif self.terminal == "failed":
            # Upstream declared failure without usable detail (observed 2026-10-10:
            # bare response.failed, no error object, no usage). "Upstream said it
            # failed" is stronger evidence than the 'unknown' default, so record it
            # rather than losing the distinction. No cause is invented beyond that,
            # and with no detail to localise the fault this stays endpoint-scoped.
            note_failure('upstream_failure', origin='upstream_stream')

    def _usage(self, usage, input_key="input_tokens", output_key="output_tokens", details_key="input_tokens_details"):
        if not isinstance(usage, dict):
            return
        self.usage.update(reported_usage({'usage':usage},self.api_type))
        for source, target in ((input_key, "input_tokens"), (output_key, "output_tokens"),
                               ("cache_read_input_tokens", "cache_read_tokens"),
                               ("cache_creation_input_tokens", "cache_creation_tokens")):
            value = usage.get(source)
            if _i64(value):
                setattr(self, target, value)
        details = usage.get(details_key)
        if isinstance(details, dict) and _i64(details.get("cached_tokens")):
            self.cache_read_tokens = details["cached_tokens"]


# ==================== 模型名称映射 ====================

# 只有「没写版本号」时才需要代码里的默认值；写了版本号一律规范化后透传，
# 由上游决定该版本是否存在。这样新版本上线当天无需改码即可用，而不存在的
# 版本会明确报错，不会被静默降级成另一个模型。
#
# 2026-10-10 用最小真实请求逐个核对过的上游清单：
#   opus   4-5 4-6 4-7 4-8 5 5-5    （5-1、6、*-fast 均被拒绝）
#   sonnet 4-6 5 5-5                （5-1 被拒绝）
#   haiku  4-5 5-5                  （没有 haiku-5，直接跳过）
#   fable  5 5-1                    （受 region 限制，见下）
# opus/sonnet/haiku 的 5-5 在全部端点 6/6 稳定；fable-5-1 只有 2/6，其余返回
# NOT_FOUND "not available in your region"，即只有部分 workspace 有该模型。
# 要稳定使用 fable 需要在配置里用 endpoints[].models 把它限定到有该模型的端点，
# 这是配置动作而非代码问题。此处仍保留 fable 家族默认值，否则 "claude-fable"
# 会落到 DEFAULT_MODEL，变成更糟的跨家族静默替换。
DATABRICKS_FAMILY_DEFAULTS = {
    "opus":   "databricks-claude-opus-5-5",
    "sonnet": "databricks-claude-sonnet-5-5",
    "haiku":  "databricks-claude-haiku-5-5",
    "fable":  "databricks-claude-fable-5-1",
}

DEFAULT_MODEL = "databricks-claude-sonnet-5-5"

# 模型定价（USD per 1M tokens）
# - Anthropic：Anthropic 官方 API 公开价
# - OpenAI / Google：OpenAI / Google API 公开价
# - 此表保留通用 API/历史累计参考口径；Copilot 实时估算使用独立的 copilot_pricing 官方表。
# - 子串匹配（按 key 长度降序优先），所以 "gpt-4o-mini" 必须排在 "gpt-4o" 之前才能被 specific 匹配；
#   实际靠 get_model_pricing() 的排序保障，dict 顺序仅作可读性
MODEL_PRICING = {
    # 数据源：Anthropic https://claude.com/pricing、OpenAI https://developers.openai.com/api/docs/pricing
    # 最近核对：2026-10-10（Claude 5.5 与 Fable 系列）。不作为 GitHub Copilot 当前分档计费表。
    #
    # 定价 key 约定：
    #   - input / output：USD per 1M tokens
    #   - cache_write：Anthropic 独有（5-min TTL cache 写入），OpenAI 侧一律 0
    #   - cache_read：cached input token 折扣价（Anthropic 的 cache_read / OpenAI 的 cached input）
    # 子串匹配靠 _PRICING_KEYS_BY_LENGTH 按 key 长度降序，长 key 先命中。

    # ---------- Anthropic Claude ----------
    "fable-5-1":  {"input": 10.00, "output": 50.00, "cache_write": 12.50, "cache_read": 0.25},
    "fable-5":    {"input": 10.00, "output": 50.00, "cache_write": 12.50, "cache_read": 1.00},
    # 5.6 与 5.5 同价（2026-12-28 核对官方价目页）；不收录会被子串 "opus-5" 按 $5/$25 计。
    "opus-5-6":   {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20},
    "sonnet-5-6": {"input": 2.00, "output": 10.00, "cache_write": 2.50, "cache_read": 0.10},
    "opus-5-5":   {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20},
    "opus-5":     {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50},
    "opus-4-8":   {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50},   # 2026 legacy tier
    "opus-4-7":   {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50},
    "opus-4-6":   {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50},
    "opus-4-5":   {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50},
    "opus-4-1":   {"input": 15.00, "output": 75.00, "cache_write": 18.75, "cache_read": 1.50},  # older tier, 3x price
    "sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_write": 2.50, "cache_read": 0.10},
    "sonnet-5":   {"input": 2.00, "output": 10.00, "cache_write": 2.50, "cache_read": 0.20},   # NEW 2026-09
    "sonnet-4-6": {"input": 3.00, "output": 15.00, "cache_write": 3.75, "cache_read": 0.30},
    "sonnet-4-5": {"input": 3.00, "output": 15.00, "cache_write": 3.75, "cache_read": 0.30},
    # Haiku 5.5 官方按 prompt 大小分两档，这张表是平价结构，只收 ≤100K 档。
    # >100K 档为 5×（0.50 / 2.50 / cw 0.625 / cr 0.05），本表不覆盖，会低估；
    # 同 gpt-5.4/5.5 只收短上下文价的既有处理。不收录则成本完全不计入，更差。
    "haiku-5-5":  {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01},
    "haiku-4-5":  {"input": 1.00, "output": 5.00,  "cache_write": 1.25, "cache_read": 0.10},

    # ---------- OpenAI GPT-5 系列 ----------
    # 注意 5.4/5.5 是短上下文 (<272K) 价；长上下文 tier 约 2× (未在这张表覆盖)
    "gpt-5.1-codex-mini": {"input": 0.15, "output": 0.60,  "cache_write": 0.0, "cache_read": 0.075},
    "gpt-5.1-codex-max":  {"input": 5.00, "output": 40.00, "cache_write": 0.0, "cache_read": 0.50},
    "gpt-5.1-codex":      {"input": 1.25, "output": 10.00, "cache_write": 0.0, "cache_read": 0.125},
    "gpt-5.3-codex":      {"input": 1.75, "output": 14.00, "cache_write": 0.0, "cache_read": 0.175},  # NEW
    "gpt-5-codex":        {"input": 1.25, "output": 10.00, "cache_write": 0.0, "cache_read": 0.125},
    "gpt-5-mini":         {"input": 0.25, "output": 2.00,  "cache_write": 0.0, "cache_read": 0.025},
    "gpt-5-nano":         {"input": 0.05, "output": 0.40,  "cache_write": 0.0, "cache_read": 0.005},
    "gpt-5-pro":          {"input": 15.00, "output": 120.00, "cache_write": 0.0, "cache_read": 0.0},   # NEW high tier
    "gpt-5.6-cyber":      {"input": 12.50, "output": 75.00, "cache_write": 0.0, "cache_read": 1.25},   # NEW
    "gpt-5.6-sol":        {"input": 4.00,  "output": 20.00, "cache_write": 0.0, "cache_read": 0.40},   # was 5/30 → corrected
    "gpt-5.6-terra":      {"input": 2.00,  "output": 12.00, "cache_write": 0.0, "cache_read": 0.20},   # was 2.5/15 → corrected
    "gpt-5.6-luna":       {"input": 0.20,  "output": 1.20,  "cache_write": 0.0, "cache_read": 0.02},   # was 1/6 → 大幅下调
    "gpt-5.5-pro":        {"input": 30.00, "output": 180.00, "cache_write": 0.0, "cache_read": 0.0},   # NEW
    "gpt-5.5":            {"input": 5.00,  "output": 30.00, "cache_write": 0.0, "cache_read": 0.50},   # was 1.25/10 → corrected
    "gpt-5.4-nano":       {"input": 0.20,  "output": 1.25,  "cache_write": 0.0, "cache_read": 0.02},   # NEW
    "gpt-5.4-mini":       {"input": 0.75,  "output": 4.50,  "cache_write": 0.0, "cache_read": 0.075},  # NEW
    "gpt-5.4-pro":        {"input": 30.00, "output": 180.00, "cache_write": 0.0, "cache_read": 0.0},   # NEW
    "gpt-5.4":            {"input": 2.50,  "output": 15.00, "cache_write": 0.0, "cache_read": 0.25},   # was 1.25/10 → corrected
    "gpt-5.2-pro":        {"input": 21.00, "output": 168.00, "cache_write": 0.0, "cache_read": 0.0},   # NEW
    "gpt-5.2":            {"input": 1.75,  "output": 14.00, "cache_write": 0.0, "cache_read": 0.175},  # was 1.25/10 → corrected
    "gpt-5.1":            {"input": 1.25,  "output": 10.00, "cache_write": 0.0, "cache_read": 0.125},
    "gpt-5":              {"input": 1.25,  "output": 10.00, "cache_write": 0.0, "cache_read": 0.125},

    # ---------- OpenAI GPT-4 系列 ----------
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40,  "cache_write": 0.0, "cache_read": 0.025},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60,  "cache_write": 0.0, "cache_read": 0.10},
    "gpt-4.1":      {"input": 2.00, "output": 8.00,  "cache_write": 0.0, "cache_read": 0.50},
    "gpt-4o-mini":  {"input": 0.15, "output": 0.60,  "cache_write": 0.0, "cache_read": 0.075},
    "gpt-4o":       {"input": 2.50, "output": 10.00, "cache_write": 0.0, "cache_read": 1.25},
    "gpt-4-turbo":  {"input": 10.00, "output": 30.00, "cache_write": 0.0, "cache_read": 0.0},
    "gpt-4":        {"input": 30.00, "output": 60.00, "cache_write": 0.0, "cache_read": 0.0},

    # ---------- OpenAI o-series（reasoning） ----------
    "o4-mini": {"input": 1.10, "output": 4.40, "cache_write": 0.0, "cache_read": 0.275},  # NEW（之前 catalog 里有但缺定价）
    "o3-mini": {"input": 1.10, "output": 4.40, "cache_write": 0.0, "cache_read": 0.55},
    "o1-mini": {"input": 1.10, "output": 4.40, "cache_write": 0.0, "cache_read": 0.55},
    "o3-pro":  {"input": 20.00, "output": 80.00, "cache_write": 0.0, "cache_read": 0.0},   # NEW high tier
    "o3":      {"input": 2.00, "output": 8.00, "cache_write": 0.0, "cache_read": 0.50},
    "o1":      {"input": 15.00, "output": 60.00, "cache_write": 0.0, "cache_read": 7.50},

    # ---------- Microsoft Decision（Azure Foundry 判定模型） ----------
    # Azure Retail Prices API，eastus2「Decision 1.1 Gl 1M Tokens」= $0.042 / 1M，
    # 输入输出同价（2026-11-26 核对；DataZone 部署为 0.046–0.05，本表只收 Global）。
    # key 用对外名 `mai-decision-1.1`：子串匹配，`Decision-1.1` 这类部署名不会命中，
    # 所以对外名与部署名分开配置时用量按对外名记账。
    "mai-decision-1.1": {"input": 0.042, "output": 0.042, "cache_write": 0.0, "cache_read": 0.0},

    # ---------- Google Gemini（GHCP 提供） ----------
    "gemini-2.5-pro":   {"input": 1.25, "output": 10.00, "cache_write": 0.0, "cache_read": 0.125},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50,  "cache_write": 0.0, "cache_read": 0.075},
}

# 预排序：按 key 长度降序，确保 "gpt-4o-mini" 优先于 "gpt-4o"，"opus-4-7" 优先于 "opus" 等
_PRICING_KEYS_BY_LENGTH = sorted(MODEL_PRICING.keys(), key=len, reverse=True)


def get_model_pricing(model_name: str) -> Optional[dict]:
    """子串匹配定价。按 key 长度降序优先匹配，避免 'gpt-4o-mini' 被 'gpt-4o' 截胡。"""
    model_lower = model_name.lower()
    for key in _PRICING_KEYS_BY_LENGTH:
        if key in model_lower:
            return MODEL_PRICING[key]
    return None


def calculate_cost(model_name: str, input_tokens: int, output_tokens: int,
                   cache_creation_tokens: int = 0, cache_read_tokens: int = 0) -> Optional[float]:
    pricing = get_model_pricing(model_name)
    if not pricing:
        return None
    cost = (
        input_tokens * pricing["input"] / 1_000_000 +
        output_tokens * pricing["output"] / 1_000_000 +
        cache_creation_tokens * pricing["cache_write"] / 1_000_000 +
        cache_read_tokens * pricing["cache_read"] / 1_000_000
    )
    return round(cost, 6)


def historical_model_cost(model, stats):
    """Price a read-only aggregate view, per attributed provider where known.

    `by_provider` exists because the recorded name cannot always say which
    upstream served the request: `claude-opus-5` is spelled **identically** by
    GHCP and Foundry. Pricing them alike套 the wrong tariff on one of them, and
    Foundry's CCU metering has no per-token price at all — so an attributed
    Foundry segment stays unknown rather than borrowing GHCP's tiers.

    Rows written before attribution existed carry no `by_provider` and keep the
    original name-based behaviour exactly, so no stored row changes basis.
    """
    breakdown = stats.get('by_provider')
    if not breakdown:
        return _historical_cost_by_name(model, stats)
    segments = []
    for provider in sorted(breakdown):
        pstats = breakdown[provider]
        if provider in _PROVIDERS_WITHOUT_LIST_PRICING:
            requests = pstats.get('requests', 0)
            covered = requests if type(requests) is int and requests >= 0 else 0
            segments.append({'known_cost_subtotal_usd': 0, 'known_cost_subtotal_max_usd': 0,
                             'priced_requests': 0, 'unpriced_requests': covered,
                             'pricing_status': 'unknown', 'pricing_basis': 'ccu_not_per_token',
                             'estimate_kind': 'unknown', 'pricing_reason': 'ccu_metered_upstream'})
        else:
            segments.append(_historical_cost_by_name(model, pstats, provider=provider))
    statuses = {s['pricing_status'] for s in segments}
    complete = statuses == {'complete'}
    bases = {s['pricing_basis'] for s in segments}
    lower = sum(s['known_cost_subtotal_usd'] for s in segments)
    upper = sum(s['known_cost_subtotal_max_usd'] for s in segments)
    return {**stats,
            'estimated_cost_usd': lower if complete and lower == upper else None,
            'estimated_cost_min_usd': lower if complete else None,
            'estimated_cost_max_usd': upper if complete else None,
            'pricing_status': 'complete' if complete else
                              'unknown' if statuses == {'unknown'} else 'partial',
            'pricing_basis': bases.pop() if len(bases) == 1 else 'mixed_provider_basis',
            'estimate_kind': 'point' if complete and lower == upper else
                             'unknown' if statuses == {'unknown'} else 'partial',
            'pricing_reason': 'per_provider_attribution',
            'priced_requests': sum(s['priced_requests'] for s in segments),
            'unpriced_requests': sum(s['unpriced_requests'] for s in segments),
            'known_cost_subtotal_usd': lower, 'known_cost_subtotal_max_usd': upper}


def _historical_cost_by_name(model, stats, *, provider=None):
    """The original name-based basis — the fallback for legacy rows.

    `provider` is only used to pick how `input_tokens` counts cache. Copilot
    speaks **two** protocols: the OpenAI-style entries report inclusive input,
    while `/v1/messages` (served since 2026-10-17) reports the Anthropic shape
    where input excludes cache. The daily ledger has no `api_type` column, so
    the model's **identity** stands in for it: a Claude model attributed to
    Copilot was served by the messages pool, because the OpenAI-style entries
    reject `claude-*` unless an operator opts that one model in.

    That opt-in is the stated boundary: such a row reports inclusive input and
    would be priced on the exclusive basis, overstating it by the cached
    portion. It is a narrow, explicitly-configured case, and the alternative —
    pricing every GHCP messages day as «unknown», which is what happened until
    2026-10-19 — is worse than a documented edge.
    """
    messages_basis = (provider == 'copilot'
                      and claude_identity.canonical(model) is not None)
    basis = 'exclusive_input' if messages_basis else 'inclusive_input'
    # Anthropic input excludes caches; the OpenAI-style adapters report inclusive
    # input. Daily storage has no provider column, so the recorded name is the
    # only signal — and the two channels use different names: Databricks records
    # the mapped `databricks-` form while Copilot records its own id.
    #
    # A bare `claude-*` row therefore comes from Copilot and must be priced on
    # the Copilot basis, not the public Anthropic API price. Verified against
    # production on 2026-10-12: usage_daily held 14 Claude rows, every one
    # `databricks-` prefixed, and zero bare `claude-*` rows, so no existing row
    # changes basis here. Bare family names (opus-/sonnet-/…) stay on the
    # Anthropic basis — those are legacy Databricks aliases, not Copilot ids.
    anthropic = model.lower().startswith(('databricks-', 'opus-', 'sonnet-', 'haiku-', 'fable-'))
    quote = None if anthropic else estimate_history_reference(model, stats, basis=basis)
    requests = stats.get('requests', 0)
    if quote is None:
        normalized = re.sub(r'(?<=\d)\.(?=\d)', '-', model.lower())
        for prefix in ('databricks-claude-', 'claude-'):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):]
                break
        # Explicit legacy IDs only: gpt-5.6-future must not inherit gpt-5 prices.
        key = next((k for k in MODEL_PRICING if re.sub(r'(?<=\d)\.(?=\d)', '-', k) == normalized), None)
        counts = tuple(stats.get(k, 0) for k in ('input_tokens', 'output_tokens', 'cache_creation_tokens', 'cache_read_tokens'))
        valid = (all(type(v) is int and 0 <= v < 2**63 for v in (*counts, requests))
                 and {'input_tokens', 'output_tokens'}.issubset(stats)
                 and (requests > 0 or not any(counts)))
        cost = None
        if key is not None and valid:
            if anthropic:
                cost = calculate_cost(key, *counts)
            elif counts[0] >= counts[2] + counts[3]:
                rate = MODEL_PRICING[key]
                cost = ((counts[0]-counts[2]-counts[3])*rate['input'] + counts[1]*rate['output']
                        + counts[2]*(rate['cache_write'] or rate['input']) + counts[3]*rate['cache_read'])/1000000
        quote = {'estimated_cost_usd': cost, 'estimated_cost_min_usd': cost, 'estimated_cost_max_usd': cost,
                 'pricing_status': 'complete' if cost is not None else 'unknown',
                 'pricing_basis': 'legacy_model_reference' if cost is not None else 'unknown',
                 'estimate_kind': 'point' if cost is not None else 'unknown',
                 'pricing_reason': 'legacy_reference' if cost is not None else 'no_valid_reference'}
    known = quote['pricing_status'] == 'complete'
    covered_requests = requests if type(requests) is int and requests >= 0 else 0
    return {**stats, **quote, 'priced_requests': covered_requests if known else 0,
            'unpriced_requests': 0 if known else covered_requests,
            'known_cost_subtotal_usd': quote['estimated_cost_min_usd'] if known else 0,
            'known_cost_subtotal_max_usd': quote['estimated_cost_max_usd'] if known else 0}


def historical_cost_summary(models):
    rows = list(models.values())
    complete = all(s['pricing_status'] == 'complete' for s in rows)
    # A per-provider row can be `partial` — half GHCP (priceable), half Foundry
    # (CCU, unknown) — and it still carries a real known subtotal. Counting only
    # `complete` would report the whole day as unknown and drop that subtotal,
    # which is the opposite of «unknown stays unknown, partial keeps its known
    # subtotal».
    known = any(s['pricing_status'] in ('complete', 'partial') for s in rows)
    lower = sum(s['known_cost_subtotal_usd'] for s in rows)
    upper = sum(s['known_cost_subtotal_max_usd'] for s in rows)
    return {'estimated_total_cost_usd': lower if complete and lower == upper else None,
            'estimated_cost_min_usd': lower if complete else None,
            'estimated_cost_max_usd': upper if complete else None,
            'known_cost_subtotal_usd': lower, 'known_cost_subtotal_max_usd': upper,
            'pricing_status': 'complete' if complete else 'partial' if known else 'unknown',
            'priced_requests': sum(s['priced_requests'] for s in rows),
            'unpriced_requests': sum(s['unpriced_requests'] for s in rows)}


def supports_adaptive_thinking(databricks_model: str) -> bool:
    """判断给定的 Databricks 内部模型名是否支持 adaptive thinking。

    Adaptive 是 Anthropic 官方推荐的当前协议。采用黑名单：显式列出仍需
    enabled+budget_tokens 的旧模型，其它默认支持 adaptive。这样未来新模型
    (Opus 5 / Sonnet 5 / 更高版本) 无需改代码即可走 adaptive。
    """
    if not isinstance(databricks_model, str):
        return False
    legacy_non_adaptive_markers = ("opus-4-5", "sonnet-4-5")
    return not any(marker in databricks_model for marker in legacy_non_adaptive_markers)


# 日期戳与 "latest" 不是模型身份的一部分，剥掉；其余尾缀一律保留，
# 这样 "opus-5-5-fast" 会去问上游，而不是被吞成 "opus-5-5" 后按一半价格计费。
_MODEL_NON_IDENTITY_SEGMENT = re.compile(r"^(?:\d{8}|latest)$")


def get_databricks_model(model: str) -> str:
    """将 Claude 模型名称规范化为 Databricks 模型名称。

    规范化而不猜测：定家族 → 剥离非身份尾缀 → 统一分隔符 → 拼名字。显式写了
    版本号就按写的转发，由上游裁决该版本是否存在；只有完全没写版本号时才落到
    家族默认值。旧实现靠 if/elif 嗅探版本，其分隔符字符类同时匹配 "5.5" 里的
    第二个点，于是显式请求 Opus 5.5 被静默降级成 Opus 5。
    """
    model_lower = model.lower()

    # 已经是 Databricks 模型名称，直接返回
    if model_lower.startswith("databricks-"):
        return model

    family = next((f for f in DATABRICKS_FAMILY_DEFAULTS if f in model_lower), None)
    if family is None:
        logger.warning(f"Unknown model '{model}', using default: {DEFAULT_MODEL}")
        mapped = DEFAULT_MODEL
    else:
        tail = model_lower.split(family, 1)[1]
        segments = [s for s in re.split(r"[-_.]+", tail)
                    if s and not _MODEL_NON_IDENTITY_SEGMENT.match(s)]
        mapped = (f"databricks-claude-{family}-{'-'.join(segments)}" if segments
                  else DATABRICKS_FAMILY_DEFAULTS[family])

    if mapped != model:
        logger.info(f"Model mapping: {model} -> {mapped}")

    return mapped


def _system_content_to_blocks(content) -> list:
    """Convert Claude-style system content into Anthropic system text blocks."""
    blocks = []

    def _append_text(text, cache_control=None):
        if not isinstance(text, str) or not text:
            return
        block = {"type": "text", "text": text}
        if isinstance(cache_control, dict):
            block["cache_control"] = cache_control
        blocks.append(block)

    if isinstance(content, str):
        _append_text(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                _append_text(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    blocks.append(item)
                elif isinstance(item.get("text"), str):
                    _append_text(item["text"], item.get("cache_control"))
                else:
                    _append_text(json.dumps(item, ensure_ascii=False), item.get("cache_control"))
    elif isinstance(content, dict):
        if isinstance(content.get("text"), str):
            _append_text(content["text"], content.get("cache_control"))
        else:
            _append_text(json.dumps(content, ensure_ascii=False), content.get("cache_control"))
    elif content is not None:
        _append_text(str(content))

    return blocks


def promote_system_messages(body: dict) -> int:
    """Move messages with role=system to top-level system.

    Newer Claude Code versions may send Anthropic requests with system prompts
    in messages[]. Databricks' Anthropic endpoint rejects role "system", but it
    accepts the standard top-level system field.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return 0

    promoted_blocks = []
    kept_messages = []
    promoted_count = 0

    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "system":
            promoted_blocks.extend(_system_content_to_blocks(msg.get("content")))
            promoted_count += 1
        else:
            kept_messages.append(msg)

    if promoted_count == 0:
        return 0

    existing_blocks = _system_content_to_blocks(body.get("system")) if "system" in body else []
    body["system"] = existing_blocks + promoted_blocks
    body["messages"] = kept_messages
    return promoted_count


def strip_cache_control_extras(body: dict) -> int:
    """Strip extra fields from cache_control, keeping only 'type'.
    Databricks 仅接受 cache_control: {"type": "ephemeral"}，
    但 Claude Code 会发送额外字段如 scope。
    返回被清理的 cache_control 对象数量。"""
    stripped_count = 0

    def _clean(obj: dict):
        nonlocal stripped_count
        cc = obj.get("cache_control")
        if isinstance(cc, dict):
            extra_keys = [k for k in cc if k != "type"]
            if extra_keys:
                for k in extra_keys:
                    del cc[k]
                stripped_count += 1

    # system blocks（system 为数组格式时）
    system = body.get("system")
    if isinstance(system, list):
        for block in system:
            if isinstance(block, dict):
                _clean(block)

    # tools
    if isinstance(body.get("tools"), list):
        for tool in body["tools"]:
            if isinstance(tool, dict):
                _clean(tool)

    # messages -> content blocks（含 tool_result 内嵌 content）
    if isinstance(body.get("messages"), list):
        for msg in body["messages"]:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        _clean(block)
                        if block.get("type") == "tool_result":
                            inner = block.get("content")
                            if isinstance(inner, list):
                                for item in inner:
                                    if isinstance(item, dict):
                                        _clean(item)

    return stripped_count


# ==================== Image Auto-Compression ====================
# 大图自动压缩：超过 200KB 或长边超过 1280px 的内联图片缩到 ≤1280px JPEG q=82。
# 原图先受单图/累计解码工作量预算约束，压缩后复核总像素，保留全部图片节点。
# 让 30MB 的 Chrome
# fullPage 截图能塞进 ADB / GHCP 上游。仅压缩 messages 内容里的图，对其他字段无副作用。
# 同时支持两种载荷格式：
#   - Anthropic: {"type":"image","source":{"type":"base64","media_type":...,"data":"<b64>"}}
#   - OpenAI / Responses: 任意值为 "data:image/...;base64,..." 的字符串
_IMG_COMPRESS_THRESHOLD = 200 * 1024  # 小于此字节数且尺寸合规时不压
_IMG_MAX_DIM = 1280
_IMG_JPEG_QUALITY = 82
_DATA_URL_RE = re.compile(r"^data:image/([a-zA-Z0-9+.\-]+);base64,(.+)$", re.DOTALL)

# 源图单张预算限制解码峰值；源图累计预算限制 CPU 工作量；输出预算限制转发像素。
# 这些不是进程 RSS 的硬上限：Pillow 仍有源位图、重采样和颜色转换临时缓冲。
_IMG_MAX_COUNT = int(os.environ.get("IMG_MAX_COUNT", "50"))          # 单请求图片张数上限
_IMG_MAX_TOTAL_PIXELS = int(os.environ.get("IMG_MAX_TOTAL_PIXELS", str(100_000_000)))
_IMG_MAX_SINGLE_PIXELS = int(os.environ.get("IMG_MAX_SINGLE_PIXELS", str(40_000_000)))
_IMG_MAX_SOURCE_PIXELS = int(os.environ.get("IMG_MAX_SOURCE_PIXELS", str(400_000_000)))
_IMG_COMPRESS_CONCURRENCY = int(os.environ.get("IMG_COMPRESS_CONCURRENCY", "2"))       # 同时解码张数（削峰）
_IMG_ADMISSION_ENABLED = os.environ.get("IMG_ADMISSION_ENABLED", "1") not in ("0", "false", "False")

# Pillow 的 bomb 阈值与累计预算解耦；显式单图检查在任何全量解码之前执行。
if _PIL_AVAILABLE:
    try:
        Image.MAX_IMAGE_PIXELS = _IMG_MAX_SINGLE_PIXELS
    except Exception:
        pass

_img_compress_sem = None  # 延迟到事件循环内创建


class ImageAdmissionError(Exception):
    """图片准入超限，携带面向客户端的报错信息。"""
    def __init__(self, message: str, *, reason: str = "pixels"):
        super().__init__(message)
        self.message = message
        self.reason = reason


def _check_single_image_size(size) -> None:
    if size and size[0] * size[1] > _IMG_MAX_SINGLE_PIXELS:
        raise ImageAdmissionError(
            f"Single image pixels exceed decode budget (~{_IMG_MAX_SINGLE_PIXELS/1e6:g}M px). "
            "Please downscale this image before sending it.", reason="single_pixels")


def _peek_image_size(raw: bytes):
    """只读图片 header 拿 (w, h)，不调用 .load()，几乎零内存。失败返回 None。"""
    if not _PIL_AVAILABLE:
        return None
    try:
        with Image.open(BytesIO(raw)) as im:
            return im.size  # (w, h)，此时尚未解码像素
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageAdmissionError(
            f"Single image pixels exceed decode budget (~{_IMG_MAX_SINGLE_PIXELS/1e6:g}M px). "
            "Image decompression safety limit exceeded; please downscale it.",
            reason="single_pixels") from exc
    except Exception:
        return None


def _try_b64(data: str) -> Optional[bytes]:
    """尽力解 base64；解不开返回 None（调用方仍会把它算作一张图）。"""
    try:
        return base64.b64decode(data, validate=False)
    except Exception:
        return None


def check_image_admission(payload, *, source: bool = False) -> Optional[dict]:
    """解码前遍历 payload 统计图片张数与总像素，超限抛 ImageAdmissionError。
    仅 peek header，不触发全量解码，本身内存开销极小。"""
    if not _IMG_ADMISSION_ENABLED or not _PIL_AVAILABLE:
        return None
    count = 0
    total_px = 0
    limit = _IMG_MAX_SOURCE_PIXELS if source else _IMG_MAX_TOTAL_PIXELS

    def account(raw: Optional[bytes]):
        """记一张图。``raw=None`` 表示 base64 解不开 —— 仍然计入张数。

        张数必须在「尝试解码之前」就记，否则畸形 base64 会整体绕过张数预算：
        解码抛异常 → 压根走不到计数 → 客户端可以塞任意多个 image 节点。
        像素数无从统计（PIL 同样解不开它，压缩阶段也不会解码，所以不构成 OOM 风险），
        但预算本身不能被畸形输入绕过。
        """
        nonlocal count, total_px
        count += 1
        if count > _IMG_MAX_COUNT:
            raise ImageAdmissionError(
                f"Too many images in request: >{_IMG_MAX_COUNT} (limit for LB memory safety). "
                f"Please split the request or remove images.", reason="count"
            )
        if raw is None:
            return
        size = _peek_image_size(raw)
        if size:
            _check_single_image_size(size)
            total_px += size[0] * size[1]
            if total_px > limit:
                label = "Source image pixels exceed processing budget" if source else "Total image pixels exceed budget"
                raise ImageAdmissionError(
                    f"{label} (~{limit/1e6:g}M px). "
                    f"Images are too large/too many for LB to process safely. "
                    f"Please downscale or remove images.",
                    reason="source_pixels" if source else "pixels"
                )

    def visit(node):
        if isinstance(node, dict):
            if node.get("type") == "image" and isinstance(node.get("source"), dict):
                src = node["source"]
                data = src.get("data") if src.get("type") == "base64" else None
                if isinstance(data, str) and data:
                    account(_try_b64(data))
                return
            for v in node.values():
                visit(v)
            return
        if isinstance(node, list):
            for v in node:
                visit(v)
            return
        if isinstance(node, str):
            if not node.startswith("data:image/"):
                return
            m = _DATA_URL_RE.match(node)
            if not m:
                return
            account(_try_b64(m.group(2)))

    visit(payload)
    return {"count": count, "pixels": total_px}


def trim_excess_images(payload, max_count: Optional[int] = None) -> int:
    """Walk payload and remove oldest images beyond max_count, keeping the most recent ones.
    Returns number of images removed. Images are replaced with a text placeholder."""
    max_count = _IMG_MAX_COUNT if max_count is None else max_count
    if type(max_count) is not int or max_count < 1:
        raise ValueError('Image retention count must be positive')
    # Collect all image node locations: (parent_list, index) in traversal order
    image_locations: list = []

    def collect(node, parent=None, idx=None):
        if isinstance(node, dict):
            # Anthropic image block
            if node.get("type") == "image" and isinstance(node.get("source"), dict):
                if parent is not None and idx is not None:
                    image_locations.append((parent, idx))
                return
            # OpenAI image_url block
            if node.get("type") == "image_url":
                if parent is not None and idx is not None:
                    image_locations.append((parent, idx))
                return
            # OpenAI input_image block (Responses API)
            if node.get("type") == "input_image":
                if parent is not None and idx is not None:
                    image_locations.append((parent, idx))
                return
            for v in node.values():
                collect(v)
            return
        if isinstance(node, list):
            for i, v in enumerate(node):
                collect(v, parent=node, idx=i)
            return
        if isinstance(node, str) and node.startswith("data:image/"):
            if parent is not None and idx is not None:
                image_locations.append((parent, idx))

    collect(payload)

    if len(image_locations) <= max_count:
        return 0
    require_image_trim_consent(len(image_locations), max_count)

    # Remove oldest (earliest in traversal), keep the last max_count
    to_remove = image_locations[:-max_count]
    # Process in reverse index order to avoid shifting
    # Group by parent list to handle index shifts correctly
    from collections import defaultdict
    removals_by_parent: dict = defaultdict(list)
    for parent, idx in to_remove:
        removals_by_parent[id(parent)].append((parent, idx))

    removed = 0
    for _, items in removals_by_parent.items():
        # Sort by index descending so removal doesn't shift earlier indices
        items.sort(key=lambda x: x[1], reverse=True)
        for parent, idx in items:
            # Detect the correct text type based on the original node format
            original = parent[idx]
            if isinstance(original, dict):
                orig_type = original.get("type", "")
                if orig_type == "input_image":
                    # OpenAI Responses API format
                    parent[idx] = {"type": "input_text", "text": "[image omitted for context length]"}
                elif orig_type == "image_url":
                    # OpenAI Chat Completions format
                    parent[idx] = {"type": "text", "text": "[image omitted for context length]"}
                else:
                    # Anthropic format (type=image) or fallback
                    parent[idx] = {"type": "text", "text": "[image omitted for context length]"}
            else:
                # data URL string - replace with text type (Chat Completions)
                parent[idx] = {"type": "text", "text": "[image omitted for context length]"}
            removed += 1

    return removed


def _compress_image_bytes(raw: bytes) -> Optional[bytes]:
    """先核实单图预算，再缩图；尺寸超限时即使编码字节变大也保留缩图。"""
    if not _PIL_AVAILABLE:
        return None
    try:
        with ExitStack() as images:
            img = images.enter_context(closing(Image.open(BytesIO(raw))))
            _check_single_image_size(img.size)
            must_resize = max(img.size) > _IMG_MAX_DIM
            if len(raw) < _IMG_COMPRESS_THRESHOLD and not must_resize:
                return None
            # thumbnail may use JPEG draft decoding. EXIF transpose happens only
            # after shrinking, avoiding a full-resolution transpose copy.
            img.thumbnail((_IMG_MAX_DIM, _IMG_MAX_DIM), Image.Resampling.LANCZOS)
            try:
                transposed = ImageOps.exif_transpose(img)
                if transposed is not None and transposed is not img:
                    img = images.enter_context(closing(transposed))
            except Exception:
                pass
            if img.mode == "P":
                img = images.enter_context(closing(img.convert("RGBA")))
            if img.mode in ("RGBA", "LA"):
                bg = images.enter_context(closing(Image.new("RGB", img.size, (255, 255, 255))))
                with closing(img.getchannel("A")) as alpha:
                    bg.paste(img, mask=alpha)
                img = bg
            elif img.mode != "RGB":
                img = images.enter_context(closing(img.convert("RGB")))
            with BytesIO() as out:
                img.save(out, format="JPEG", quality=_IMG_JPEG_QUALITY, optimize=True)
                compressed = out.getvalue()
            if not must_resize and len(compressed) >= len(raw):
                return None
            return compressed
    except ImageAdmissionError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageAdmissionError(
            f"Single image pixels exceed decode budget (~{_IMG_MAX_SINGLE_PIXELS/1e6:g}M px). "
            "Image decompression safety limit exceeded; please downscale it.",
            reason="single_pixels") from exc
    except Exception as e:
        # 压坏不抛错，原图过路即可
        try:
            logger.warning(f"[image-compress] PIL failed: {type(e).__name__}: {e}")
        except Exception:
            pass
        return None


def _compress_data_url(s: str) -> Optional[str]:
    m = _DATA_URL_RE.match(s)
    if not m:
        return None
    try:
        raw = base64.b64decode(m.group(2), validate=False)
    except Exception:
        return None
    compressed = _compress_image_bytes(raw)
    if compressed is None:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(compressed).decode("ascii")


def compress_images_in_payload(payload) -> dict:
    """递归遍历 payload，原地替换大图。返回 {count, before, after}。"""
    stats = {"count": 0, "before": 0, "after": 0}
    if not _PIL_AVAILABLE:
        return stats

    def visit(node, parent, key):
        if isinstance(node, dict):
            # Anthropic image block
            if node.get("type") == "image" and isinstance(node.get("source"), dict):
                src = node["source"]
                data = src.get("data") if src.get("type") == "base64" else None
                if isinstance(data, str) and data:
                    try:
                        raw = base64.b64decode(data, validate=False)
                    except Exception:
                        raw = None
                    if raw is not None:
                        compressed = _compress_image_bytes(raw)
                        if compressed is not None:
                            src["data"] = base64.b64encode(compressed).decode("ascii")
                            src["media_type"] = "image/jpeg"
                            stats["count"] += 1
                            stats["before"] += len(raw)
                            stats["after"] += len(compressed)
                # image block 内不再下钻，避免重复
                return
            for k in list(node.keys()):
                visit(node[k], node, k)
            return
        if isinstance(node, list):
            for i in range(len(node)):
                visit(node[i], node, i)
            return
        if isinstance(node, str):
            if not node.startswith("data:image/"):
                return
            new = _compress_data_url(node)
            if new is None:
                return
            old_size = (len(node) - node.find(",") - 1) * 3 // 4
            new_size = (len(new) - new.find(",") - 1) * 3 // 4
            parent[key] = new
            stats["count"] += 1
            stats["before"] += max(old_size, 0)
            stats["after"] += max(new_size, 0)

    if isinstance(payload, (dict, list)):
        root = {"_root": payload}
        visit(payload, root, "_root")
    return stats


async def compress_images_async(payload) -> dict:
    """在线程池执行压缩，避免阻塞 event loop。无图片时近乎零开销。

    每个请求逐张处理，单图和源累计预算分别约束解码尺寸及 CPU 工作量。Pillow
    仍可能同时保留源位图和重采样临时缓冲，不能把单张像素预算等同于 RSS 硬上限。
    取消不会停止底层线程，必须等实际线程结束后才释放 semaphore 和请求所有权。
    """
    if not _PIL_AVAILABLE:
        return {"count": 0, "before": 0, "after": 0}
    global _img_compress_sem
    if _img_compress_sem is None:
        _img_compress_sem = asyncio.Semaphore(max(1, _IMG_COMPRESS_CONCURRENCY))
    async with _img_compress_sem:
        worker = asyncio.create_task(asyncio.to_thread(compress_images_in_payload, payload))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            try:
                await _join_cleanup_task(worker)
            except Exception:
                # Consume a worker error, but preserve the caller's cancellation.
                pass
            raise


async def prepare_images_async(payload, *, route: str) -> dict:
    """Bound source decode work, retain image nodes, and recheck normalized pixels.

    Only the existing explicit image-trim policy permits replacing old images.
    Source or single-image safety failures never trigger automatic trimming.
    """
    trimmed = 0
    try:
        try:
            source = check_image_admission(payload, source=True)
        except ImageAdmissionError as exc:
            if exc.reason != "count":
                raise
            trimmed = trim_excess_images(payload)
            if not trimmed:
                raise
            source = check_image_admission(payload, source=True)
            logger.warning(f"[image-trim] {route}: explicitly permitted removal of {trimmed} oldest images")
        if source is not None and not source["count"]:
            return {"count": 0, "before": 0, "after": 0, "trimmed": trimmed,
                    "source_pixels": 0, "output_pixels": 0}
        stats = await compress_images_async(payload)
        output = check_image_admission(payload)
    except ImageAdmissionError as exc:
        logger.warning(f"[image-admission] {route} rejected: {exc.message}")
        raise HTTPException(status_code=413, detail={"error": {
            "type": "request_too_large", "message": exc.message}}) from exc
    stats.update(trimmed=trimmed, source_pixels=source["pixels"] if source else None,
                 output_pixels=output["pixels"] if output else None)
    if stats["count"]:
        note_parameter_transforms({'images.compressed'})
        logger.info(
            f"[image-compress] {route}: {stats['count']} imgs "
            f"{stats['before']/1024:.0f}KB -> {stats['after']/1024:.0f}KB "
            f"pixels={stats['source_pixels']}->{stats['output_pixels']}")
    return stats


# ==================== Load Balancer ====================

@dataclass
class WorkspaceEndpoint:
    name: str
    api_base: str
    # repr=False：凭据绝不能出现在 repr 里。任何 `logger.info(f"{endpoint}")`、
    # 异常回溯或 dataclass 默认 repr 都会把它带进日志 —— 2026-10-17 一次只读诊断
    # 打印 endpoint 时就实测泄漏过一次 long-lived token。
    token: str = field(repr=False)
    weight: int = 1
    
    active_requests: int = field(default=0, repr=False)
    total_requests: int = field(default=0, repr=False)
    total_errors: int = field(default=0, repr=False)
    last_error_time: Optional[float] = field(default=None, repr=False)
    circuit_open: bool = field(default=False, repr=False)
    consecutive_errors: int = field(default=0, repr=False)
    circuit_generation: int = field(default=0, repr=False)
    circuit_retry_at: float = field(default=0.0, repr=False)
    half_open_in_flight: bool = field(default=False, repr=False)
    cancelled_requests: int = field(default=0, repr=False)
    neutral_requests: int = field(default=0, repr=False)
    completed_requests: int = field(default=0, repr=False)
    rejected_requests: int = field(default=0, repr=False)
    usage_record_errors: int = field(default=0, repr=False)

    # Token 用量
    total_input_tokens: int = field(default=0, repr=False)
    total_output_tokens: int = field(default=0, repr=False)
    total_cache_creation_tokens: int = field(default=0, repr=False)
    total_cache_read_tokens: int = field(default=0, repr=False)

    # 延迟追踪
    total_response_time: float = field(default=0.0, repr=False)
    successful_requests: int = field(default=0, repr=False)

    # 按模型维度统计: {"model_name": {"input_tokens": int, "output_tokens": int, "cache_creation_tokens": int, "cache_read_tokens": int, "requests": int}}
    model_stats: dict = field(default_factory=dict, repr=False)

    # HTML 软熔断窗口（P1.3：三条 proxy 统一）。上游返 HTML 时短时跳过该 endpoint，
    # 30s 到期即脱敏；不动 total_errors / circuit_open，语义与 CopilotEndpoint 对齐。
    html_soft_cooldown_until: float = field(default=0.0, repr=False)
    upstream_html_events_total: int = field(default=0, repr=False)
    # Append new configuration fields to preserve legacy positional callers.
    models: list = field(default_factory=list)
    # Which provider this endpoint belongs to, and how it wants to be
    # authenticated. Both Databricks and Microsoft Foundry serve Anthropic
    # Messages at `{api_base}/anthropic/v1/messages`; the difference is the
    # header. Foundry rejects `api-key` with 401 despite its documentation
    # listing it — verified 2026-10-17 — so `x-api-key` is the one to send.
    provider: str = 'databricks'
    auth_style: str = 'bearer'
    anthropic_version: Optional[str] = None
    # Databricks 专用：'token' 用静态 PAT；'aad' 用 workload identity 换 Entra token。
    auth: str = 'token'
    # Databricks 专用：本工作区经 Unity Gateway 服务的模型（`databricks-claude-*` 拼法）。
    # 可用性按工作区不同（2026-12-28 eastus 没有 5.6，其余八个有），所以由运维逐端点声明。
    unity_gateway_models: list = field(default_factory=list)

    def __post_init__(self):
        if (not isinstance(self.unity_gateway_models, list)
                or not all(isinstance(m, str) and m.startswith('databricks-claude-')
                           for m in self.unity_gateway_models)):
            raise ValueError('unity_gateway_models must be a list of databricks-claude-* model names')
        if not isinstance(self.models, list) or not all(isinstance(m, str) and m.strip() for m in self.models):
            raise ValueError('Databricks models must be a list of nonempty native model names')
        self.models = [m.strip().lower() for m in self.models]
        if self.auth_style not in ('bearer', 'x-api-key'):
            raise ValueError('Anthropic Messages endpoints authenticate with bearer or x-api-key')


@dataclass
class AzureOpenAIEndpoint:
    name: str
    endpoint: str   # 完整的 Azure 端点 URL，如 https://xxx.cognitiveservices.azure.com
    api_key: str
    deployments: list = field(default_factory=list)  # 可服务的模型/部署列表
    weight: int = 1
    # 'key' 走 `api-key` 头；'aad' 走 Entra（workload identity）bearer token。
    # 资源被策略设置 disableLocalAuth 后 key 一律 401，只能用 'aad'。
    auth: str = 'key'
    # 判定类部署（Microsoft Decision）：对外模型名 -> 部署名。它们只说
    # `/providers/microsoft/v1/systemone`，与 `deployments`（chat/responses）是两个
    # 不相交的候选集 —— 混进去会让两个生成式入口把请求发给一个只会回 404 的部署。
    decision_deployments: dict = field(default_factory=dict)
    # 图像类部署（gpt-image-*）：对外名 -> 部署名，只说 `/openai/v1/images/*`。
    # 与上面两张表同理，是第三个不相交的候选集。
    image_deployments: dict = field(default_factory=dict)

    # 运行时统计字段（与 WorkspaceEndpoint 保持一致）
    active_requests: int = field(default=0, repr=False)
    total_requests: int = field(default=0, repr=False)
    total_errors: int = field(default=0, repr=False)
    last_error_time: Optional[float] = field(default=None, repr=False)
    circuit_open: bool = field(default=False, repr=False)
    consecutive_errors: int = field(default=0, repr=False)
    circuit_generation: int = field(default=0, repr=False)
    circuit_retry_at: float = field(default=0.0, repr=False)
    half_open_in_flight: bool = field(default=False, repr=False)
    cancelled_requests: int = field(default=0, repr=False)
    neutral_requests: int = field(default=0, repr=False)
    completed_requests: int = field(default=0, repr=False)
    rejected_requests: int = field(default=0, repr=False)
    usage_record_errors: int = field(default=0, repr=False)
    total_input_tokens: int = field(default=0, repr=False)
    total_output_tokens: int = field(default=0, repr=False)
    total_cache_creation_tokens: int = field(default=0, repr=False)
    total_cache_read_tokens: int = field(default=0, repr=False)
    total_response_time: float = field(default=0.0, repr=False)
    successful_requests: int = field(default=0, repr=False)
    model_stats: dict = field(default_factory=dict, repr=False)

    # HTML 软熔断窗口（P1.3：三条 proxy 统一，语义同 WorkspaceEndpoint / CopilotEndpoint）
    html_soft_cooldown_until: float = field(default=0.0, repr=False)
    upstream_html_events_total: int = field(default=0, repr=False)


# ==================== GitHub Copilot 常量 ====================
# 模仿 VS Code Copilot Chat 扩展的请求头；GitHub 上游会校验这些头，请勿删除。
# 默认值从早期的 vscode/1.95.3 + copilot-chat/0.22.4 (2024-11 版本) 抬到 2025
# stable 中期版本组合，避免被 Cloudflare bot management 归类为 legacy client。
# 三个 env 变量允许运维随 VS Code / Copilot Chat 官方版本自行滚动，无需改代码。
#   COPILOT_EDITOR_VERSION        默认 vscode/1.104.0
#   COPILOT_EDITOR_PLUGIN_VERSION 默认 copilot-chat/0.30.0
#   COPILOT_USER_AGENT            默认 GitHubCopilotChat/0.30.0
COPILOT_EDITOR_VERSION = os.getenv("COPILOT_EDITOR_VERSION", "vscode/1.104.0")
COPILOT_EDITOR_PLUGIN_VERSION = os.getenv("COPILOT_EDITOR_PLUGIN_VERSION", "copilot-chat/0.30.0")
COPILOT_USER_AGENT = os.getenv("COPILOT_USER_AGENT", "GitHubCopilotChat/0.30.0")
COPILOT_HEADERS = {
    "Editor-Version": COPILOT_EDITOR_VERSION,
    "Editor-Plugin-Version": COPILOT_EDITOR_PLUGIN_VERSION,
    "Copilot-Integration-Id": "vscode-chat",
    "User-Agent": COPILOT_USER_AGENT,
    "Openai-Organization": "github-copilot",
}

# HTML 软熔断窗口秒数。检测到上游返回 HTML challenge / 错误页时，把该 endpoint
# 加入软熔断池 N 秒（默认 30s），期间 `_select_endpoint` 优先跳过它。0 = 关闭该
# 功能（回到旧行为）。相比硬熔断：不清 total_errors 也不置 circuit_open，30s 到
# 期即自动脱敏，比 circuit_breaker_timeout (60s+) 更适合 CDN 抖动场景。
# P1.3 起：三条 proxy（Copilot / Databricks / Azure）共享同一 env 变量与语义。
COPILOT_HTML_SOFT_COOLDOWN = float(os.getenv("COPILOT_HTML_SOFT_COOLDOWN", "30"))
UPSTREAM_HTML_SOFT_COOLDOWN = COPILOT_HTML_SOFT_COOLDOWN  # provider-agnostic alias
# VS Code Copilot 官方公开的 OAuth Client ID（device flow 用）
COPILOT_CLIENT_ID = "Iv1.b507a08c87ecfe98"
COPILOT_DEVICE_CODE_URL = "https://github.com/login/device/code"
COPILOT_ACCESS_TOKEN_URL = "https://github.com/login/oauth/access_token"
COPILOT_TOKEN_URL = "https://api.github.com/copilot_internal/v2/token"
COPILOT_DEFAULT_BASE_URL = "https://api.githubcopilot.com"
COPILOT_AUTH_DIR = Path.home() / ".config" / "databricks-claude-lb"
COPILOT_LEGACY_AUTH_FILE = Path.home() / ".config" / "copilot-lb" / "auth.json"


AZURE_V1_PATHS = {"responses": "/openai/v1/responses", "chat": "/openai/v1/chat/completions"}
# Microsoft Decision 的唯一入口（Learn 文档，2026-11-26 对 eastus2 实测 200）。它不是
# OpenAI v1 面的一部分，所以不进上表 —— 那张表的约定是「全部在 /openai/v1/ 下」。
AZURE_DECISION_PATH = "/providers/microsoft/v1/systemone"


AZURE_AUTH_MODES = ('key', 'aad')
DATABRICKS_AUTH_MODES = ('token', 'aad')
# Azure Databricks 的固定 Entra 应用 id（全租户通用）。
DATABRICKS_ENTRA_SCOPE = '2ff814a6-3304-4ab8-85cb-cd0e6f879c1d/.default'
_AZURE_CREDENTIAL = None


def _azure_credential():
    """进程内共享一个 DefaultAzureCredential：它自带 token 缓存，按请求新建会让缓存失效。"""
    global _AZURE_CREDENTIAL
    if _AZURE_CREDENTIAL is None:
        from azure.identity import DefaultAzureCredential
        _AZURE_CREDENTIAL = DefaultAzureCredential()
    return _AZURE_CREDENTIAL


async def azure_auth_headers(endpoint) -> dict:
    """Azure OpenAI 请求头的唯一收口；三个调用点（首发与两条重试路径）共用。

    get_token 是同步调用（缓存命中时不发网络请求），放到线程里避免阻塞事件循环。
    """
    if getattr(endpoint, 'auth', 'key') == 'aad':
        token = await asyncio.to_thread(
            _azure_credential().get_token, 'https://cognitiveservices.azure.com/.default')
        return {"Authorization": f"Bearer {token.token}", "Content-Type": "application/json"}
    return {"api-key": endpoint.api_key, "Content-Type": "application/json"}


def _azure_models_for(endpoint, api_type=None):
    """端点在这个协议面上能服务的模型名：判定面与生成面是不相交的两张表。"""
    if api_type == 'decision':
        return getattr(endpoint, 'decision_deployments', None) or {}
    if api_type == 'images':
        return getattr(endpoint, 'image_deployments', None) or {}
    return endpoint.deployments


def _image_models() -> set:
    """图像模型的全集：GHCP 核验表 ∪ Azure 运维声明的 image_deployments。"""
    endpoints = getattr(getattr(azure_proxy, "load_balancer", None), "endpoints", None) or []
    return set(COPILOT_IMAGE_MODELS) | {m for ep in endpoints
                                        for m in (getattr(ep, "image_deployments", None) or {})}


DECISION_QUESTION_TYPES = ('noul', 'choice', 'score')


def decision_request_error(body) -> Optional[str]:
    """`/v1/decision` 请求体的形状校验；合法返回 None。

    只挡**确定**会失败或网关服务不了的形状（问题类型、空问题集、流式），具体语义
    （criteria 的写法、图片引用）留给上游判 —— 在这里重写一份上游的校验只会漂移。
    """
    if not isinstance(body, dict):
        return 'JSON body must be an object'
    if not isinstance(body.get('model'), str) or not body['model'].strip():
        return 'model must be a nonempty string'
    if not isinstance(body.get('state'), (str, dict, list)):
        return 'state must be text or JSON'
    questions = body.get('questions')
    if not isinstance(questions, dict) or not questions:
        return 'questions must be a nonempty object'
    for name, question in questions.items():
        if not isinstance(question, dict) or question.get('type') not in DECISION_QUESTION_TYPES:
            return f'questions[{name!r}].type must be one of {DECISION_QUESTION_TYPES}'
    if 'assets' in body and not isinstance(body['assets'], dict):
        return 'assets must be an object'
    if body.get('stream'):
        return 'decision models do not stream'
    return None


def _image_request_error(message: str) -> HTTPException:
    note_failure('invalid_input', origin='client')
    return HTTPException(status_code=400, detail={"error": {"code": "invalid_request", "message": message}})


@dataclass
class ImageRequest:
    """`/v1/images/*` 的请求体，JSON 或 multipart 两种形状之一。

    两个上游（GHCP、Azure）都只需要改写 `model` 一个字段，其余原样透传：
    multipart 的文件部分按字节转发，不解码、不重压缩 —— 重写一份上游的图片
    校验只会漂移。`files` 是 (字段名, 文件名, 字节, content-type) 的有序列表，
    保留顺序与重复字段名（`image[]` 多图编辑）。
    """
    fields: dict
    files: list = field(default_factory=list)
    multipart: bool = False

    @property
    def model(self) -> str:
        return self.fields["model"]

    @property
    def has_image(self) -> bool:
        return bool(self.files) or model_capabilities.payload_has_image(self.fields)

    @classmethod
    def from_json(cls, body) -> "ImageRequest":
        if not isinstance(body, dict):
            raise _image_request_error("JSON body must be an object")
        return cls._validated(dict(body), [], False)

    @classmethod
    def from_multipart(cls, raw: bytes, content_type: str) -> "ImageRequest":
        from email.parser import BytesParser
        from email import policy
        try:
            message = BytesParser(policy=policy.HTTP).parsebytes(
                b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + raw)
            parts = list(message.iter_parts()) if message.is_multipart() else []
        except Exception:
            parts = []
        if not parts:
            raise _image_request_error("Malformed multipart/form-data body")
        fields, files = {}, []
        for part in parts:
            name = part.get_param("name", header="content-disposition")
            if not name:
                raise _image_request_error("Every multipart part needs a name")
            payload = part.get_payload(decode=True) or b""
            filename = part.get_filename()
            if filename is None:
                charset = part.get_content_charset() or "utf-8"
                try:
                    fields[name] = payload.decode(charset)
                except (LookupError, UnicodeDecodeError):
                    raise _image_request_error(f"Field {name!r} is not valid {charset}") from None
            else:
                # RFC 7578：缺省是 application/octet-stream，不是 email 库默认的 text/plain。
                ctype = part.get_content_type() if part.get("content-type") else "application/octet-stream"
                files.append((name, filename, payload, ctype))
        return cls._validated(fields, files, True)

    @classmethod
    def _validated(cls, fields: dict, files: list, multipart: bool) -> "ImageRequest":
        model = fields.get("model")
        if not isinstance(model, str) or not model.strip():
            raise _image_request_error("model must be a nonempty string")
        stream = fields.get("stream")
        if stream is True or (isinstance(stream, str) and stream.strip().lower() == "true"):
            # 2026-12-17 GHCP 实测回 400 "streaming image generation is not supported"。
            raise _image_request_error("image models do not stream")
        return cls(fields, files, multipart)

    def encode(self, upstream_model: str) -> tuple:
        """(content bytes, 内容相关请求头)；只把 model 换成上游部署名。"""
        fields = {**self.fields, "model": upstream_model}
        if not self.multipart:
            return json.dumps(fields).encode(), {"Content-Type": "application/json"}
        # 文本字段也以 (None, value) 走 files：没有文件时 httpx 会把 data= 编成
        # urlencoded，改变了调用方选的线上格式。
        request = httpx.Request(
            "POST", "http://lb.invalid",
            files=[(k, (None, v if isinstance(v, str) else json.dumps(v))) for k, v in fields.items()]
            + [(name, (filename, data, ctype)) for name, filename, data, ctype in self.files])
        return request.read(), {"Content-Type": request.headers["content-type"]}

    def log_view(self) -> dict:
        return {"model": self.model, "multipart": self.multipart, "files": len(self.files)}


def azure_request_url(endpoint, api_type: str, operation: Optional[str] = None) -> str:
    """Azure Foundry 的 v1 GA 请求 URL。

    v1 GA **不带 `api-version`**，部署名作为 body 里的 `model` 而非 URL 路径的一段
    （Microsoft api-version lifecycle 文档，2026-10-13 核对）。body 原样透传且已含
    model —— Responses 路径本来就依赖这一点，所以 chat 切过来不需要改造 body。

    三个调用点（首发与两条重试路径）共用这里，避免再出现版本号只改了一半的情况。
    """
    if api_type == 'images':
        path = f"/openai/v1/images/{operation}" if operation in IMAGE_OPERATIONS else None
    else:
        path = AZURE_DECISION_PATH if api_type == 'decision' else AZURE_V1_PATHS.get(api_type)
    if path is None:
        raise ValueError(f'unsupported Azure api_type: {api_type!r}')
    return f"{str(endpoint.endpoint).rstrip('/')}{path}"


def _copilot_account_policy(name: str) -> dict:
    """账户的生效策略视图；无存储时等价于「启用且不限制」。"""
    store = key_policy_store
    if store is None:
        return {"enabled": True, "enabled_decided": False, "allowed_models": None,
                "capability": (), "capability_at": None, "configured": False}
    return store.account_policy(name)


def _copilot_account_exclusion_reason(name: str, model: str) -> Optional[str]:
    """账户侧策略把这个账户从该模型上摘掉的原因，没摘掉则 None。

    策略存储未配置或从未加载成功时一律放行（返回 None），既有配置行为不变。
    """
    store = key_policy_store
    if store is None:
        return None
    return store.account_exclusion_reason(name, model)


def _copilot_account_allows(name: str, model: str) -> bool:
    """运行时 Copilot 账户策略：禁用或未勾选则移出候选，只做减法。

    策略存储未配置或从未加载成功时一律放行，既有配置行为不变。定义在
    CopilotEndpoint 之前，因为 supports() 会调用它。
    """
    return _copilot_account_exclusion_reason(name, model) is None


def _copilot_model_selection_reason(model: str, name: str) -> Optional[str]:
    """per-model 账户选择把这个账户摘掉的原因，没摘掉则 None。

    运行时的 per-model 账户选择只做减法。它与 `_copilot_account_exclusion_reason`
    是同一件事的两个方向 —— 那个回答「这个账户允许哪些模型」，这个回答「这个模型
    用哪些账户」，两者取交集。从模型侧表达一次意图不该要求去改每个账户的
    allowlist（那会连带动到别的模型）。

    筛的是**同一 provider 内的哪个账户**，不是哪个 provider，所以 provider 级的
    Copilot 优先 → Azure fallback 不受影响。选到的账户都服务不了该模型时，
    Copilot 候选集为空，请求按既有逻辑落到 Azure —— 与那些账户全部熔断同效。

    存储未配置或从未加载成功时一律返回 None，即回落配置基线（不限定）。
    """
    store = key_policy_store
    if store is None:
        return None
    return store.model_accounts_exclusion_reason(model, name)


def _copilot_account_enabled(endpoint) -> bool:
    """账户是否在服务中：配置是基线，运维的显式决定接管之后的状态。

    这是全项目统一的那条降级规则的一个实例：**overlay 缺失或未加载时回落到
    配置基线**。provider allowlist 回落到「config 配了哪些 provider」、模型偏好
    回落到默认顺序、allowed_models 回落到 config 的 models 列表 —— 它们看着像
    fail-open 只是因为那些基线恰好宽松。这里的基线是 ``enabled: false``，所以
    同一条规则给出的是「保持 inert」，不是例外。

    合并发生在这里而不是 key_policy，因为策略存储不认识配置 —— 它只知道运维
    做过什么决定。两个方向都由存储裁决：启用能抬起 inert 基线，停用也能压下
    启用的基线。判据是 ``enabled_decided`` 而非「有记录」：发现能力也会建记录，
    拿它当启用依据会让一次只读的上游查询把账户推上线。
    """
    policy = _copilot_account_policy(getattr(endpoint, "name", ""))
    if policy.get("enabled_decided"):
        return policy["enabled"]
    return bool(getattr(endpoint, "enabled_in_config", True))


# 「还没发现过能力」不在这个集合里，这是有意的：没有 capability 的账户服务
# **所有**模型，那是通配而不是排除。它是启用前该看见的警告，由
# `capability_known` 单独表达 —— 塞进排除原因会让诊断说反话。
COPILOT_EXCLUSION_REASONS = EXCLUSION_REASONS | {
    # 配置声明 inert、运维还没决定过。与 account_disabled 分开报：后者是
    # 有人关过，前者是从没开过，两者指向不同的下一步。
    'account_never_enabled',
    # config 的 models 列表。唯一一个要改配置 + 滚动重启才能解决的，
    # 所以不能混进那些改一下勾选就生效的 overlay 原因里。
    'not_in_configured_models',
    'api_type_unsupported',
}


def _copilot_support_reason(endpoint, model, api_type=None, *,
                           ignore_model_selection: bool = False) -> Optional[str]:
    """哪一层把这个账户从该模型的候选里摘掉；None = 它在候选里。

    这是候选判断的**唯一实现**，`supports()` 退化成「没有原因」。反过来写
    （supports 判断、另一个函数解释）会产出两份策略逻辑，而漂移的那份恰好是
    被人当真的诊断 —— 那比没有诊断更糟。

    `ignore_model_selection=True` 回答的是「若把它选上，它能服务吗」。
    Dashboard 用它预览**尚未保存**的勾选：服务端给出「能否服务」，客户端只做
    一次平凡的交集，不必复制任何策略。它只跳过这一层，其余层照常生效。

    分支顺序即诊断优先级，并与下面 `supports()` 原先的 and 链逐项对应。
    """
    if not _copilot_account_enabled(endpoint):
        policy = _copilot_account_policy(getattr(endpoint, "name", ""))
        return 'account_disabled' if policy.get("enabled_decided") else 'account_never_enabled'
    if not ignore_model_selection:
        reason = _copilot_model_selection_reason(model, endpoint.name)
        if reason:
            return reason
    reason = _copilot_account_exclusion_reason(endpoint.name, model)
    if reason:
        return reason
    if endpoint.models and model not in endpoint.models:
        return 'not_in_configured_models'
    if api_type is None:
        return None
    # 图像模型与对话模型互不相通：任何一侧走错入口都只会换来上游 400。
    # `api_types` 只约束两个对话入口，图像入口不受它限制。
    is_image = model in _image_models()
    if api_type == 'images':
        return None if is_image else 'api_type_unsupported'
    if api_type not in endpoint.api_types or is_image:
        return 'api_type_unsupported'
    return None


def _validate_copilot_api_types(value):
    if (not isinstance(value, (list, tuple)) or not value
            or any(not isinstance(v, str) or v not in ("responses", "chat") for v in value)
            or len(set(value)) != len(value)):
        raise ValueError("Copilot api_types must be a nonempty unique list of responses/chat")
    return tuple(value)


@dataclass
class CopilotEndpoint:
    name: str
    # repr=False 同 WorkspaceEndpoint.token：凭据绝不进 repr。
    github_token: str = field(repr=False)  # long-lived OAuth token（device flow 拿到的；运行时可被 reload_github_token 替换）
    weight: int = 1
    # 可选限定模型；空列表 = 接受所有模型，遇到不支持的 400 再降级 Azure
    # 初始启用态见文件末尾的 enabled_in_config（追加在那里以保留位置参数顺序）。
    models: list = field(default_factory=list)

    def __post_init__(self):
        self.api_types = _validate_copilot_api_types(self.api_types)

    def supports(self, model, api_type=None):
        # 运行时账户策略放在这里，而不是逐个调用点 —— supports() 是所有候选判断
        # 的唯一收口（含会话亲和用的「配置态合格集合」）。漏掉亲和那一处会让
        # 已禁用账户仍参与哈希，再回落时把所有会话重新洗牌。
        #
        # 条件本体住在 `_copilot_support_reason` 里：Dashboard 要说出是哪一层
        # 摘掉了某个账户，而那个解释必须和这里是同一份代码。收口没有变 ——
        # 新的筛选条件仍然只能加在那个函数里，加别处一样会漏掉亲和。
        return _copilot_support_reason(self, model, api_type) is None

    # long-lived token 来源记录（用于运行时按需重读，支持 K8s Secret rotation）
    # 形如 {"type": "env", "key": "GITHUB_COPILOT_TOKEN_1"}
    #     {"type": "file", "path": "/home/app/.config/.../copilot-auth-X.json"}
    #     {"type": "literal"}（写死在 config 里，无法重读）
    token_source: dict = field(default_factory=dict, repr=False)

    # short-lived Copilot session token 内存缓存
    session_token: Optional[str] = field(default=None, repr=False)
    session_token_expires_at: int = field(default=0, repr=False)
    session_base_url: str = field(default=COPILOT_DEFAULT_BASE_URL, repr=False)
    last_token_refresh_at: int = field(default=0, repr=False)

    auth_unhealthy: bool = field(default=False, repr=False)

    # Token refresh metrics（供 /metrics 暴露）
    token_refresh_total: int = field(default=0, repr=False)
    token_refresh_failed_total: int = field(default=0, repr=False)
    token_reload_total: int = field(default=0, repr=False)  # long-lived 热加载次数

    # 运行时统计字段（与 AzureOpenAIEndpoint 保持一致）
    active_requests: int = field(default=0, repr=False)
    total_requests: int = field(default=0, repr=False)
    total_errors: int = field(default=0, repr=False)
    last_error_time: Optional[float] = field(default=None, repr=False)
    circuit_open: bool = field(default=False, repr=False)
    consecutive_errors: int = field(default=0, repr=False)
    circuit_generation: int = field(default=0, repr=False)
    circuit_retry_at: float = field(default=0.0, repr=False)
    half_open_in_flight: bool = field(default=False, repr=False)
    cancelled_requests: int = field(default=0, repr=False)
    neutral_requests: int = field(default=0, repr=False)
    completed_requests: int = field(default=0, repr=False)
    rejected_requests: int = field(default=0, repr=False)
    usage_record_errors: int = field(default=0, repr=False)
    total_input_tokens: int = field(default=0, repr=False)
    total_output_tokens: int = field(default=0, repr=False)
    total_cache_creation_tokens: int = field(default=0, repr=False)
    total_cache_read_tokens: int = field(default=0, repr=False)
    total_response_time: float = field(default=0.0, repr=False)
    successful_requests: int = field(default=0, repr=False)
    model_stats: dict = field(default_factory=dict, repr=False)

    # HTML 软熔断窗口。上游返回 HTML challenge 页（如 Cloudflare "Just a moment"）
    # 或 4xx/5xx HTML 时，把 `time.time() + COPILOT_HTML_SOFT_COOLDOWN` 写到这里；
    # `CopilotProxy._select_endpoint` 在 `time.time() < html_soft_cooldown_until`
    # 时先跳过该 endpoint，避免同一 socket 反复踩同一 CDN challenge session。
    # 不动 `total_errors` / `circuit_open`，以免打乱现有硬熔断的统计口径。
    html_soft_cooldown_until: float = field(default=0.0, repr=False)
    # HTML 事件累计计数（供 /metrics 与 /stats）
    upstream_html_events_total: int = field(default=0, repr=False)
    # Append to preserve legacy positional construction of existing fields.
    api_types: tuple = ("responses", "chat")
    # 配置声明的初始启用态。写 false 表示「部署但不投入服务」：端点照常构建、
    # 在 /admin/copilot/accounts 里可见可操作，但在被显式启用前不进任何候选集。
    # 这是账户唯一「先落地再启用」的途径 —— token 来自只读 Secret 挂载，端点又
    # 只在启动时构建，所以不写进配置就根本没有可供 Dashboard 操作的对象。
    enabled_in_config: bool = True


@dataclass
class GlobalStats:
    total_requests: int = 0
    total_errors: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_creation_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_response_time: float = 0.0
    successful_requests: int = 0
    start_time: float = field(default_factory=time.time)


# ==================== Usage Data Persistence ====================
# P2.2: moved to usage_store.py (base + JSON + MySQL). Re-import here so
# any `main.UsageDataStore` reference keeps working.
# 只 import 真正被引用的两个：JsonUsageStore / MysqlUsageStore 由
# create_usage_store 内部选择，main.py 不直接触碰它们。
from usage_store import UsageDataStore, create_usage_store



def _record_usage_best_effort(proxy_instance, endpoint, *args, **kwargs):
    # Local telemetry failure cannot authorize replay of a successful inference.
    try:
        proxy_instance._record_usage(endpoint, *args, **kwargs)
    except Exception as exc:
        endpoint.usage_record_errors += 1
        logger.error("Usage accounting failed: %s", type(exc).__name__)


class _SemanticResponseError(HTTPException):
    def __init__(self, detail, *, neutral=False):
        super().__init__(status_code=502, detail=detail, headers={'X-Should-Retry':'false'})
        self.neutral = neutral


def _account_assessed_usage(instance, endpoint, model, elapsed, api_type, outcome, usage):
    if not usage and outcome != 'completed':
        return
    values = {k:usage.get(k,0) for k in ('input_tokens','output_tokens','cache_creation_tokens','cache_read_tokens')}
    kwargs = dict(cache_creation_tokens=values['cache_creation_tokens'],cache_read_tokens=values['cache_read_tokens'],
                  generation_outcome=outcome,usage_fields=list(usage))
    if api_type != 'messages':
        kwargs['api_type'] = api_type
    if api_type == 'images':
        # 账本字段不变；文本/图像拆分只供 GHCP 实时估算使用。
        kwargs['usage_fields'] = [k for k in usage if k in values]
        if isinstance(instance, CopilotProxy):
            kwargs['image_tokens'] = (usage.get('image_input_tokens'), usage.get('image_output_tokens'))
    _record_usage_best_effort(instance,endpoint,model,values['input_tokens'],values['output_tokens'],elapsed,**kwargs)


def _record_observation_usage(instance,endpoint,model,start_time,observation):
    if observation is None or observation.usage_recorded:
        return
    observation.usage_recorded = True
    outcome = observation.outcome
    if observation.terminal is None and asyncio.current_task() and asyncio.current_task().cancelling():
        outcome = 'cancelled'
    _account_assessed_usage(instance,endpoint,model,time.time()-start_time,observation.api_type,outcome,observation.usage)


def _account_terminal_http_error(instance,endpoint,model,start_time,api_type,response):
    try:payload=decode_json_response(response)
    except (ValueError,AttributeError):return
    usage=reported_usage(payload,api_type)
    if usage:
        _account_assessed_usage(instance,endpoint,model,time.time()-start_time,api_type,'failed',usage)


def _buffered_result(instance, endpoint, response, model, api_type, start_time, response_headers=None, upstream_model=None):
    try:
        payload = decode_json_response(response)
    except (ValueError, UnicodeError):
        payload = None
    if is_html_content_type(response.headers.get('content-type','')) or not isinstance(payload,dict):
        code = 'upstream_html_error' if is_html_content_type(response.headers.get('content-type','')) else 'invalid_upstream_response'
        detail = enrich_error({'error':{'code':code,'message':'Upstream response does not match the requested protocol.'}},
                              status=response.status_code,headers=response.headers,request_id=telemetry_request_id())
        note_generation('failed');note_reason('invalid_protocol')
        raise _SemanticResponseError(detail)
    assessment = assess_json(payload,api_type)
    note_json_result(payload,api_type)
    _account_assessed_usage(instance,endpoint,model,time.time()-start_time,api_type,assessment.outcome,assessment.usage)
    if assessment.outcome == 'failed':
        detail = _build_upstream_error_detail(response.status_code,response.text,type(instance).__name__,endpoint.name,
                                              content_type=response.headers.get('content-type'),upstream_headers=response.headers,
                                              lb_request_id=telemetry_request_id())
        if assessment.reason == 'invalid_protocol':
            detail['error'].update(code='invalid_upstream_response',reason='invalid_protocol')
            note_reason('invalid_protocol')
        raise _SemanticResponseError(detail,neutral=assessment.neutral)
    if upstream_model and payload.get('model') == upstream_model:
        payload['model'] = model  # 遥测已在上面记下上游自报名；对外与经典路径同名
    result = JSONResponse(content=payload,status_code=response.status_code,headers=response_headers)
    result.lb_assessment = assessment
    return result


def _buffered_settlement(result):
    assessment = getattr(result,'lb_assessment',None)
    return (assessment.outcome == 'completed', assessment.neutral) if assessment else (True,False)


def _http_error_headers(response):
    headers={'Retry-After':response.headers['Retry-After']} if 'Retry-After' in response.headers else {}
    if response.status_code!=429:headers['X-Should-Retry']='false'
    return headers


def _request_local_rejection(detail):
    return detail.get('error',{}).get('reason') in (
        'context_window_exceeded','invalid_input','output_limit')


# Prometheus histogram bucket edges in seconds. Covers sub-100ms (fast chat
# completion) → 100ms-1s (typical) → 1-30s (thinking) → 30s+ (long thinking /
# large output). Chosen so p50/p95/p99 quantiles remain meaningful for the
# mixed traffic profile Copilot / Databricks / Azure see.
LATENCY_BUCKETS_SECONDS = (
    0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0,
)


class LatencyHistogram:
    """Per-(provider, api_type, tenant) Prometheus-shaped histogram of successful requests.

    Not concurrent-safe under threads, but the whole LB runs in a single asyncio
    loop — so incrementing counters here is race-free between coroutines.

    P3.2: 增加 `tenant` label 维度让多租户环境下能按租户拆分 p99 观测。
    tenant=None 默认写 "default"（兼容旧单-key 配置）。
    """
    __slots__ = ("buckets", "counts", "totals")

    def __init__(self, buckets=LATENCY_BUCKETS_SECONDS):
        self.buckets = tuple(buckets)
        # key = (provider, api_type, tenant)
        self.counts: dict[tuple[str, str, str], list[int]] = {}
        self.totals: dict[tuple[str, str, str], tuple[int, float]] = {}

    def observe(self, provider: str, api_type: str, seconds: float, tenant: str = "default") -> None:
        key = (provider, api_type, tenant)
        row = self.counts.get(key)
        if row is None:
            row = [0] * (len(self.buckets) + 1)  # +1 for +Inf bucket
            self.counts[key] = row
            self.totals[key] = (0, 0.0)
        for i, edge in enumerate(self.buckets):
            if seconds <= edge:
                row[i] += 1
        row[-1] += 1  # +Inf bucket = total count
        c, s = self.totals[key]
        self.totals[key] = (c + 1, s + seconds)

    def render_prom(self, metric_name: str) -> str:
        """Emit Prometheus text format with le="..." + tenant label + _sum + _count."""
        lines = [
            f"# HELP {metric_name}_seconds Successful request latency histogram (end-to-end, from admission to record).",
            f"# TYPE {metric_name}_seconds histogram",
        ]
        for (provider, api_type, tenant), row in self.counts.items():
            # observe() already stores cumulative counts (each obs increments every
            # bucket where seconds <= edge), so print row[i] directly per bucket.
            base_labels = f'provider="{provider}",api_type="{api_type}",tenant="{tenant}"'
            for i, edge in enumerate(self.buckets):
                lines.append(
                    f'{metric_name}_seconds_bucket{{{base_labels},le="{edge}"}} {row[i]}'
                )
            lines.append(
                f'{metric_name}_seconds_bucket{{{base_labels},le="+Inf"}} {row[-1]}'
            )
            count, total = self.totals[(provider, api_type, tenant)]
            lines.append(f'{metric_name}_seconds_sum{{{base_labels}}} {total:.6f}')
            lines.append(f'{metric_name}_seconds_count{{{base_labels}}} {count}')
        return "\n".join(lines) + ("\n" if lines else "")


# Global histogram shared across proxies; each _record_usage feeds it once per
# successful request. Failed / cancelled / neutral requests do NOT populate this
# — they're a separate distribution and mixing them hides real p99 latency.
LATENCY_HISTOGRAM = LatencyHistogram()

# P3.2: current-request tenant name via contextvar. asyncio 会自动把 ContextVar
# 沿 await 链传递，所以在 _record_usage 这种深调用里读到的还是发起请求时设置的值。
_CURRENT_TENANT: contextvars.ContextVar[str] = contextvars.ContextVar("current_tenant", default="default")


def _replay_safe_transport_failure(exc):
    # POST is not idempotent. Read/write/EOF/protocol/internal failures can occur
    # after execution, even when no response content has reached the client.
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
        return True
    # RFC 7540 §8.1.4: a remote RST_STREAM carrying REFUSED_STREAM means the stream
    # closed "prior to any processing having occurred", so the request "can be
    # safely retried". Execution state here is known rather than unknown, which is
    # what the no-replay invariant actually guards against. Evidence comes from the
    # typed h2 event only: a locally initiated reset proves nothing about upstream,
    # a connection-scoped GOAWAY is not a per-stream guarantee, and every other
    # code (including ENHANCE_YOUR_CALM) stays excluded. Callers additionally
    # require response is None and no delivered content, and keep their budget.
    details = transport_details(exc)
    return (details['protocol_error_kind'] == 'http2_stream_reset'
            and details.get('http2_error_code') == 7)


def _protocol_evidence_retires_connection(exc) -> bool:
    """Does this failure prove the **connection** will refuse further streams?

    Only a remote REFUSED_STREAM does. RFC 7540 §8.1.4 makes it a statement
    about the connection — the stream closed before any processing — whereas
    CANCEL, INTERNAL_ERROR and the rest describe one stream's fate and say
    nothing about the next one. A locally initiated reset proves nothing about
    the peer, and a GOAWAY already retires the connection inside httpcore.

    This shares its evidence with `_replay_safe_transport_failure` today but
    answers a different question: that one decides whether replaying is safe,
    this one whether replaying on the *same connection* is pointless. On
    2026-10-17 both were true and only the first was acted on, so three
    requests each retried onto the connection that had just refused them
    (streams 685→689, 695→699, 697→701) and doubled the circuit's error count.
    """
    details = transport_details(exc)
    return (details['protocol_error_kind'] == 'http2_stream_reset'
            and details.get('http2_error_code') == 7)


def _h2_pooled_connections(client):
    """Pooled HTTP/2 connection objects behind an httpx client.

    Private httpx/httpcore attributes by necessity: there is no public API for
    "stop giving this connection new streams", and the only public alternative —
    rebuilding the client — aborts unrelated live streams. The shape is pinned
    by `tests/test_h2_connection_lifecycle.py::PoolContractTests` so a library
    upgrade fails there rather than silently disabling retirement here.

    Duck-typed rather than isinstance: an h2 connection is one carrying both the
    reuse gate and the h2 state machine. HTTP/1.1 connections and not-yet-
    connected lazy wrappers simply do not match.
    """
    transport = getattr(client, '_transport', None)
    pool = getattr(transport, '_pool', None) if transport is not None else None
    connections = []
    for wrapper in list(getattr(pool, '_connections', None) or []):
        inner = getattr(wrapper, '_connection', None)
        if inner is not None and hasattr(inner, '_used_all_stream_ids') and hasattr(inner, '_h2_state'):
            connections.append(inner)
    return connections


def _h2_stream_id_watermark(client):
    """Highest outbound stream id across pooled h2 connections, else None.

    The signal that was missing on 2026-10-17: failures began at stream 683 on a
    connection nobody was watching. Exposed as a gauge so «this connection is
    approaching the server's ceiling» is visible before it starts refusing.
    """
    try:
        values = [getattr(conn._h2_state, 'highest_outbound_stream_id', None)
                  for conn in _h2_pooled_connections(client)]
        values = [value for value in values if isinstance(value, int)]
        return max(values) if values else None
    except Exception:  # noqa: BLE001 - introspection is diagnostic, never load-bearing
        return None


def _retire_h2_connections(client, *, reason, min_stream_id=None):
    """Stop assigning NEW streams to pooled h2 connections; in-flight ones drain.

    Deliberately graceful. Setting httpcore's reuse gate makes `is_available()`
    false, which only removes the connection from request assignment — httpcore
    closes a connection when it is closed, expired, or a surplus idle one, never
    merely because it is unavailable. So a live response finishes on the retired
    connection while every new request opens a fresh one. That is precisely the
    GOAWAY the server never sent; rebuilding the client would instead abort
    those live responses.

    `min_stream_id` retires only connections at or past that outbound stream id,
    for proactive rotation before the server's own undocumented ceiling.
    """
    result = {'retired': 0, 'stream_id_watermark': None, 'reason': reason, 'error': None}
    try:
        connections = _h2_pooled_connections(client)
    except Exception as exc:  # noqa: BLE001
        result['error'] = type(exc).__name__
        return result
    watermarks = []
    for conn in connections:
        try:
            watermark = getattr(conn._h2_state, 'highest_outbound_stream_id', None)
            if isinstance(watermark, int):
                watermarks.append(watermark)
            if conn._used_all_stream_ids:
                continue
            if min_stream_id is not None and not (isinstance(watermark, int) and watermark >= min_stream_id):
                continue
            conn._used_all_stream_ids = True
            result['retired'] += 1
            # Nothing is streaming on an idle connection, so there is no reason
            # to keep it until keepalive expiry only to never use it again.
            if conn.is_idle():
                conn._expire_at = time.monotonic()
        except Exception as exc:  # noqa: BLE001
            result['error'] = type(exc).__name__
    if watermarks:
        result['stream_id_watermark'] = max(watermarks)
    return result


def _graceful_shutdown_failure(exc):
    """RFC 7540 §6.8: GOAWAY with NO_ERROR is an orderly shutdown, not a fault.

    The stream is still lost and the client still sees a failure, but the endpoint
    is not unhealthy — a new connection works — so this must not accumulate
    circuit-breaker errors. It is not replay-safe: unlike REFUSED_STREAM, a clean
    connection close says nothing about whether this stream was already processed.
    """
    details = transport_details(exc)
    return (details['protocol_error_kind'] == 'http2_goaway'
            and details.get('http2_error_code') == 0)


def _upstream_headers_seen():
    """Did upstream answer with response headers on this request's last attempt?

    The one fact that separates «we learned nothing» from «upstream accepted the
    stream» when a trial ends without a result. Returns None outside a measured
    request rather than guessing False.
    """
    timeline = CURRENT_TIMING.get()
    attempt = getattr(timeline, 'active_attempt', None) if timeline is not None else None
    return attempt.header_seconds is not None if attempt is not None else None


def _may_replay_transport(exc, attempt, max_retries):
    """Replay-safe **and** still worth starting.

    Safety and budget are separate questions and stay separate functions:
    `_replay_safe_transport_failure` also decides the terminal status code,
    where time left is irrelevant. But a retry that cannot finish inside the
    request's remaining deadline is pure cost — tail latency, upstream load and
    replay exposure for a result nobody will receive. The 2026-10-16 GHCP event
    spent 367 seconds on three attempts of one small request before answering
    503.
    """
    if not (_replay_safe_transport_failure(exc) and attempt < max_retries - 1):
        return False
    if retry_within_budget():
        return True
    log_event({'kind': 'lb_retry_decision', 'reason': 'attempt_budget_exhausted',
               'retry_allowed': False, 'execution_certainty': 'known_not_executed',
               'remaining_loop_attempts': max(0, max_retries - attempt - 1),
               'remaining_seconds': remaining_seconds()})
    return False


def _copilot_failure_scope(*, exception=None, reason=None):
    # Typed RST_STREAM confines the failure to one stream; REFUSED_STREAM and
    # ENHANCE_YOUR_CALM are overload signals, so retain shared account protection.
    # Generic EOF/protocol exceptions have no such evidence. Never infer scope
    # from size, elapsed time, prompt, or an exception string.
    details = transport_details(exception)
    if details['protocol_scope'] == 'stream' and details.get('http2_error_code') in (1, 2, 8):
        return 'model_api'
    if reason == 'invalid_protocol':
        return 'model_api'
    return 'endpoint'


def _retry_rejected_response(response, attempt, max_attempts):
    # Only explicit admission rejection is safe. If upstream supplies Retry-After,
    # return it rather than holding a request or shortening its requested cooldown.
    retry_after = getattr(response, "headers", {}).get("Retry-After")
    allowed = response.status_code == 429 and attempt < max_attempts - 1 and not retry_after
    note_retry_decision(response.status_code, attempt, max_attempts, retry_after, allowed)
    return allowed


def _upstream_html_status_bucket(status: int) -> str:
    """按上游 HTTP 状态分桶：200 (Cloudflare challenge) vs 4xx vs 5xx vs other，
    分别对应完全不同的处理线索——展示在 metrics label 里给运维用。"""
    if status == 200:
        return "200"
    if 400 <= status < 500:
        return "4xx"
    if 500 <= status < 600:
        return "5xx"
    return "other"


# ---- dict 驱动的 label 指标：已知 label 全集 ----
# 这些计数器由运行期事件填充，健康态下 dict 是空的。若直接按 dict 生成样本，
# Prometheus 里就只剩 HELP/TYPE 而**一条 sample 都没有** —— 运维分不清「零事件」
# 和「LB 没部署 / 指标没发出来」，只能写 absent()。尤其 orphaned_item_id_events
# 是 67e91cd 的金丝雀（要求恒 0），没有 0 序列就等于没有金丝雀。
# 因此在 exposition 层用这些常量补零（见 _labeled_counter_samples）。
# 注意：**只补零，不给 dict 播种** —— 若在 __init__ 里播种，dict 自身语义就变了，
# 现有断言（如 assertNotIn("unrecoverable", ...)）会被打破。
_ORPHANED_ITEM_ID_STAGES = ("detected", "recovered", "unrecoverable")
_STATEFUL_PIN_REASONS = ("http_5xx", "network_error", "pinned_unavailable",
                         "pool_acquire_timeout")
_UPSTREAM_HTML_BUCKETS = ("200", "4xx", "5xx", "other")
_UPSTREAM_401_SCOPES = ("endpoint", "request")
# 上游拒绝 opaque state 的两类（实测上游是两级独立校验，见
# CopilotProxy._classify_opaque_state_rejection 的 docstring）与恢复阶梯的三种结局。
_OPAQUE_STATE_KINDS = ("orphaned_id", "unverifiable_content")
_OPAQUE_STATE_RECOVERY_OUTCOMES = ("attempted", "exhausted", "succeeded")
# 会话亲和的三种结局：命中 / 亲和目标不可用而落回常规策略 / 请求没带会话键
_SESSION_AFFINITY_OUTCOMES = ("absent", "hit", "unavailable")


def _labeled_counter_samples(name: str, label: str, counts: dict,
                             known: tuple) -> List[str]:
    """把 {label_value: count} 渲染成 Prometheus 样本行，已知 label 缺失时补 0。

    未预置的 label 仍会照常出现（`merged.update(counts)` 在补零之后），所以新增
    一个 reason/stage 而忘了更新常量只会少一条零样本，不会把真实计数吞掉。
    """
    merged = {key: 0 for key in known}
    merged.update(counts or {})
    return [f'{name}{{{label}="{_escape_label(str(key))}"}} {value}'
            for key, value in sorted(merged.items())]


def _note_upstream_html(proxy, endpoint, provider_label: str, api_type: str, status: int,
                        upstream_ids: Optional[dict] = None) -> None:
    """Provider-agnostic HTML 检测入口（P1.3：三条 proxy 统一）：
    - 累加 proxy 与 endpoint 上的 `upstream_html_events_total` 计数
    - 累加 `upstream_html_events_by_status[bucket]`（若 proxy 有该字段）
    - 设置 `endpoint.html_soft_cooldown_until`（`UPSTREAM_HTML_SOFT_COOLDOWN=0` 则跳过）
    - 打一行 `kind=<provider>_upstream_html` 结构化日志（带 upstream_ids 便于关联）
    调用点使用 `getattr(..., default)` 兼容 endpoint 字段可能不存在的情况——
    生产上三条 proxy 的 endpoint 都已加齐 html_soft_cooldown_until，但 defensive
    default 让本函数在 legacy 配置下不会 raise。
    """
    if hasattr(proxy, "upstream_html_events_total"):
        proxy.upstream_html_events_total = getattr(proxy, "upstream_html_events_total", 0) + 1
    endpoint.upstream_html_events_total = getattr(endpoint, "upstream_html_events_total", 0) + 1
    bucket = _upstream_html_status_bucket(status)
    by_status = getattr(proxy, "upstream_html_events_by_status", None)
    if by_status is not None:
        by_status[bucket] = by_status.get(bucket, 0) + 1
    cooldown = UPSTREAM_HTML_SOFT_COOLDOWN
    if cooldown > 0 and hasattr(endpoint, "html_soft_cooldown_until"):
        endpoint.html_soft_cooldown_until = time.time() + cooldown
    ids_payload = upstream_ids or {}
    logger.warning(
        "[%s] upstream HTML response detected (endpoint=%s api=%s status=%s cooldown=%.1fs upstream_ids=%s)",
        provider_label, endpoint.name, api_type, status, cooldown, ids_payload,
        extra={
            "kind": f"{provider_label.lower()}_upstream_html",
            "endpoint": endpoint.name,
            "provider": provider_label.lower(),
            "api_type": api_type,
            "upstream_status": status,
            "html_soft_cooldown_seconds": cooldown,
            "upstream_ids": ids_payload,
        },
    )


@dataclass(eq=False)
class RequestAttempt:
    """Per-admission identity; endpoint reference is excluded from repr/logging."""
    endpoint: object = field(repr=False)
    generation: int
    probe: bool = False
    ended: bool = False
    route_circuit: object = field(default=None, repr=False)
    route_generation: int = 0
    route_probe: bool = False
    payload_fingerprint: Optional[str] = None


_PAYLOAD_FINGERPRINT_KEY = secrets.token_bytes(16)


def payload_fingerprint(payload):
    """Process-keyed 12-hex digest of a request body; never comparable across
    restarts or reversible to content. None when there is no body to compare."""
    if not isinstance(payload, dict):
        return None
    try:
        raw = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                         default=str).encode('utf-8', 'surrogatepass')
    except (TypeError, ValueError):
        return None
    return hashlib.blake2b(raw, digest_size=6, key=_PAYLOAD_FINGERPRINT_KEY).hexdigest()


@dataclass(eq=False)
class CircuitRecovery:
    """Per-circuit recovery evidence: who tried, when, and how it ended.

    Recovery depends on a suitable business request arriving, so «how long has
    the cooldown been over with nobody trying» is a real operational number. The
    2026-10-16 GHCP review had to reconstruct a nine-minute gap from logs
    because nothing reported it.

    `contributing` holds the business request ids behind the current error
    streak. Five failed *attempts* can come from two *requests* — one
    replay-safe failure is retried up to three times — and conflating them makes
    a threshold of five read as five independent health signals.
    """
    last_trial_at: Optional[float] = None
    last_trial_outcome: Optional[str] = None
    trial_started_at: Optional[float] = None
    contributing: set = field(default_factory=set)
    contributing_attempts: int = 0
    # Payload fingerprints already counted in the current streak. A client that
    # resends one deterministic-failure conversation (2026-10-22: five identical
    # 4,428,689-byte bodies) is one health signal, not five.
    failed_payloads: set = field(default_factory=set)

    def note_failure(self, request_id):
        self.contributing_attempts += 1
        # A missing id (routes outside the telemetry middleware) must not merge
        # distinct requests into one bucket, so fall back to a unique object.
        self.contributing.add(request_id if request_id else object())

    def reset_streak(self):
        self.contributing.clear()
        self.contributing_attempts = 0
        self.failed_payloads.clear()

    def is_repeat_payload(self, fingerprint):
        """True when this payload already counted in the current streak."""
        if fingerprint is None:
            return False
        if fingerprint in self.failed_payloads:
            return True
        if len(self.failed_payloads) < 64:
            self.failed_payloads.add(fingerprint)
        return False


@dataclass(eq=False)
class ModelAPICircuit:
    owner: object = field(repr=False)
    model: str
    api_type: str
    circuit_open: bool = False
    circuit_generation: int = 0
    circuit_retry_at: float = 0.0
    half_open_in_flight: bool = False
    consecutive_errors: int = 0
    active_requests: int = 0

    @property
    def name(self):
        return self.owner.name


def endpoint_permits_model(endpoint, model) -> bool:
    """Whether this endpoint may serve `model` — the one predicate for候选判断.

    `CopilotEndpoint.supports()` is the single choke point for every candidate
    decision: account enablement, `allowed_models`, the per-model account
    selection and the discovered capability all live behind it. Asking only the
    config-declared `models` list skipped all four for the Anthropic Messages
    pool, because Copilot accounts declare `models: []` (= all) and the
    predicate was therefore vacuously true. Observed in production on
    2026-10-19: a forced `copilot` messages request landed on an account the
    operator had left inert, while `/admin/model-routing/{model}` reported that
    account as excluded — the diagnostic and the runtime disagreeing, which is
    worse than having no diagnostic.

    `supports()` is called **without** `api_type`: Copilot's `api_types` can
    only name `responses`/`chat`, so passing one here would exclude every
    account from a surface it does serve. That matches what
    `_messages_path_views` already asks.

    Endpoints without `supports()` (Databricks and Foundry `WorkspaceEndpoint`)
    keep the existing `models`-list behaviour unchanged.
    """
    if model is None:
        return True
    if hasattr(endpoint, 'supports'):
        return endpoint.supports(model)
    if model in (getattr(endpoint, 'unity_gateway_models', None) or ()):
        return True
    if getattr(endpoint, 'provider', None) == 'databricks' and model in UNITY_GATEWAY_ONLY_MODELS:
        return False
    models = getattr(endpoint, 'models', []) or []
    return not models or model in models


# `serving-endpoints` 对这些模型回 403「available only via Unity Gateway」（2026-12-28 九个
# 工作区实测）。没声明 `unity_gateway_models` 的端点因此不是候选 —— 否则通配端点会把
# 请求发给一条必然 403/404 的路径，而那种 4xx 不触发跨 provider 转移。
UNITY_GATEWAY_ONLY_MODELS = frozenset({'databricks-claude-opus-5-6', 'databricks-claude-sonnet-5-6'})


def _unity_gateway_model(endpoint, model) -> Optional[str]:
    """该端点经 Unity Gateway 服务此模型时返回上游模型名（`system.ai.claude-*`），否则 None。"""
    if model in (getattr(endpoint, 'unity_gateway_models', None) or ()):
        return 'system.ai.' + model.removeprefix('databricks-')
    return None


def _restore_reported_model(frame: bytes, endpoint, model) -> bytes:
    """把 `message_start` 帧里的 `system.ai.claude-*` 换回 `databricks-claude-*`。

    经典路径报的就是后者，同一个模型不该因为走哪条路径而换名字。只替换我们自己换上去的
    那个完整带引号的值，其余字节原样；调用方只对 `message_start` 调用它。"""
    native = _unity_gateway_model(endpoint, model)
    return frame.replace(f'"{native}"'.encode(), f'"{model}"'.encode(), 1) if native else frame


class LoadBalancer:
    def __init__(
        self,
        endpoints: list,
        strategy: str = "least_requests",
        circuit_breaker_threshold: int = 5,
        circuit_breaker_timeout: float = 60,
    ):
        self.endpoints = endpoints
        self.strategy = strategy
        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.circuit_breaker_timeout = circuit_breaker_timeout
        self._rr_index = 0  # round_robin 计数器
        self._attempts = {}
        self._route_circuits = {}
        # id(state) -> circuit_generation that saw a qualifying small request.
        # Keyed on generation so a new cooldown never inherits stale evidence.
        self._small_input_evidence = {}
        # id(state) -> CircuitRecovery. Same id()-keyed lifecycle as the evidence
        # above rather than new dataclass fields: CopilotEndpoint is built with
        # positional arguments in places, so inserting fields there is a trap.
        self._recovery = {}

    def _route_circuit(self, ep, model, api_type, *, create=False):
        if (not LB_SETTINGS.copilot_scoped_circuits or not isinstance(ep, CopilotEndpoint) or api_type not in ep.api_types
                or safe_id(model) is None or not ep.supports(model, api_type)):
            return None
        key = (id(ep), model, api_type)
        state = self._route_circuits.get(key)
        if state is None and create:
            if len(self._route_circuits) >= 128:
                discard = next((k for k, v in self._route_circuits.items()
                                if not v.circuit_open and not v.active_requests and not v.consecutive_errors), None)
                if discard is None:
                    return None  # Bounded cache full: retain shared protection.
                # Drop the evidence with the state so a reused id() cannot revive it.
                self._small_input_evidence.pop(id(self._route_circuits[discard]), None)
                self._recovery.pop(id(self._route_circuits[discard]), None)
                del self._route_circuits[discard]
            state = self._route_circuits[key] = ModelAPICircuit(ep, model, api_type)
        return state

    def circuit_state(self, ep) -> str:
        if not ep.circuit_open:
            return "CLOSED"
        return "HALF_OPEN" if time.monotonic() >= ep.circuit_retry_at else "OPEN"

    def recovery(self, state) -> "CircuitRecovery":
        record = self._recovery.get(id(state))
        if record is None:
            record = self._recovery[id(state)] = CircuitRecovery()
        return record

    def _is_small_input(self, payload):
        # Unknown image/opaque/prior-state size is never small: an incomplete
        # estimate cannot establish that the request is cheap to trial with.
        estimate = estimate_payload(payload)
        return bool(estimate['estimate_complete']
                    and estimate['text_bytes'] <= LB_SETTINGS.copilot_recovery_small_input_bytes)

    def _note_small_input(self, state, payload):
        """Record that a qualifying small request arrived during this cooldown.

        Deferring a large request only buys something when a small one actually
        arrives. A workload of exclusively large requests would otherwise be
        deferred in every HALF_OPEN window of a repeatedly reopening circuit.
        """
        if payload is None or not state.circuit_open:
            return
        if self._is_small_input(payload):
            self._small_input_evidence[id(state)] = state.circuit_generation

    def _has_small_input_evidence(self, state):
        return self._small_input_evidence.get(id(state)) == state.circuit_generation

    def _trial_preference_wait(self, state, payload):
        owner = state.owner if isinstance(state, ModelAPICircuit) else state
        if (not isinstance(owner, CopilotEndpoint) or payload is None
                or self.circuit_state(state) != 'HALF_OPEN' or state.half_open_in_flight
                or not self._has_small_input_evidence(state)):
            return 0
        wait = state.circuit_retry_at + LB_SETTINGS.copilot_recovery_preference_seconds - time.monotonic()
        if wait <= 0:
            return 0
        return 0 if self._is_small_input(payload) else max(1, math.ceil(wait))

    def is_available(self, ep, *, readiness=False, model=None, api_type=None, payload=None) -> bool:
        # Read-only eligibility: health/routing checks never consume the trial slot.
        if isinstance(ep, CopilotEndpoint) and model is not None and api_type is None:
            return any(self.is_available(ep, readiness=readiness, model=model, api_type=api, payload=payload)
                       for api in ep.api_types)
        state = self.circuit_state(ep)
        available = state == "CLOSED" or (state == "HALF_OPEN" and
                                         (readiness or not ep.half_open_in_flight))
        route = self._route_circuit(ep, model, api_type)
        return (available and (readiness or not self._trial_preference_wait(ep, payload))
                and (route is None or self.is_available(route, readiness=readiness, payload=payload)))

    def get_available_endpoints(self, *, model=None, api_type=None, payload=None) -> list[WorkspaceEndpoint]:
        return [ep for ep in self.endpoints if self.is_available(ep, model=model, api_type=api_type, payload=payload)]

    def retry_after(self, endpoints=None, *, model=None, api_type=None, payload=None) -> int:
        candidates = self.endpoints if endpoints is None else endpoints
        waits = []
        for ep in candidates:
            states = [s for s in (ep, self._route_circuit(ep, model, api_type)) if s is not None and s.circuit_open]
            if states:
                waits.append(max(max(1, math.ceil(s.circuit_retry_at - time.monotonic()),
                                      self._trial_preference_wait(s, payload)) for s in states))
        return min(waits, default=1)

    def unavailable(self, endpoints=None, *, model=None, api_type=None, payload=None):
        candidates = self.endpoints if endpoints is None else endpoints
        # Every rejection path funnels through here, so this is where a cooldown
        # observes the workload. Readiness probes never reach it.
        for ep in candidates:
            self._note_small_input(ep, payload)
            route = self._route_circuit(ep, model, api_type)
            if route is not None:
                self._note_small_input(route, payload)
        deferred = any(self.is_available(ep, model=model, api_type=api_type)
                       and not self.is_available(ep, model=model, api_type=api_type, payload=payload)
                       for ep in candidates)
        if deferred:
            note_failure('recovery_preference', origin='local')
            log_event({'kind': 'lb_recovery_deferred', 'provider': 'copilot', 'api_type': api_type,
                       'forwarded_model': model, 'reason': 'recovery_preference',
                       'retry_after_seconds': self.retry_after(candidates, model=model, api_type=api_type, payload=payload)})
        return HTTPException(status_code=503, headers={"Retry-After": str(self.retry_after(endpoints, model=model, api_type=api_type, payload=payload))},
                             detail={"error": {"code": "recovery_prefers_small_request" if deferred else "endpoint_unavailable",
                                               "message": "Recovery briefly prefers small complete-input requests; retry after the preference window."
                                               if deferred else "Configured upstream temporarily unavailable; retry after cooldown."}})

    def _circuit_event(self, ep, previous, reason, extra=None):
        provider = 'copilot' if isinstance(ep, (CopilotEndpoint, ModelAPICircuit)) else 'azure_openai' if isinstance(ep, AzureOpenAIEndpoint) else 'databricks'
        fields = {'kind': 'lb_circuit_transition', 'provider': provider, 'endpoint_alias': ep.name,
                  'circuit_scope': 'model_api' if isinstance(ep, ModelAPICircuit) else 'endpoint',
                  'previous_state': previous, 'circuit_state': self.circuit_state(ep),
                  'transition_reason': reason, 'circuit_generation': ep.circuit_generation,
                  'consecutive_errors': ep.consecutive_errors}
        if isinstance(ep, ModelAPICircuit):
            fields.update(forwarded_model=ep.model, api_type=ep.api_type)
        if reason in ('trial_admitted', 'administrative_reset'):
            fields['upstream_attempt_id'] = None
        if reason == 'failure_threshold':
            # Attempts and requests are different numbers: one replay-safe
            # failure is retried up to three times, so a threshold of five can
            # be filled by two business requests. Reported rather than silently
            # recounted — see docs/RESILIENCE.md for why the counting stands.
            record = self.recovery(ep)
            fields.update(contributing_attempts=record.contributing_attempts,
                          contributing_requests=len(record.contributing))
        if extra:
            fields.update(extra)
        log_event(fields)

    def _open(self, ep, *, reason='failure_threshold', extra=None):
        previous = self.circuit_state(ep)
        ep.circuit_open = True
        ep.circuit_generation += 1
        ep.circuit_retry_at = time.monotonic() + self.circuit_breaker_timeout
        ep.half_open_in_flight = False
        self._circuit_event(ep, previous, reason, extra)
        logger.warning("Circuit breaker opened for %s", ep.name)

    def reset_circuit(self, ep):
        self._reset_circuit(ep)
        for state in self._route_circuits.values():
            if state.owner is ep:
                self._reset_circuit(state)

    def _reset_circuit(self, ep):
        # Administrative reset invalidates old admission generations, not their ownership.
        previous = self.circuit_state(ep)
        ep.circuit_open = False
        ep.consecutive_errors = 0
        ep.circuit_generation += 1
        ep.half_open_in_flight = False
        ep.circuit_retry_at = 0.0
        self._circuit_event(ep, previous, 'administrative_reset')

    def current_attempt(self, ep):
        # Compatibility for direct low-level callers with one outstanding admission.
        # Production callers always pass the explicit identity across task transfer.
        attempts = list(self._attempts.get(id(ep), {}).values())
        if len(attempts) != 1:
            raise RuntimeError("Explicit request attempt required for concurrent completion")
        return attempts[0]

    @staticmethod
    def _prefer_html_fresh(candidates: list) -> list:
        """P1.3: 优先选未在 HTML 软熔断窗口内的 endpoint；全部命中冷却时
        降级返回原候选（保可用性，让 _apply_html_cooldown 刷新窗口）。"""
        if not candidates:
            return candidates
        now = time.time()
        fresh = [ep for ep in candidates if getattr(ep, "html_soft_cooldown_until", 0.0) <= now]
        return fresh if fresh else candidates

    @staticmethod
    def _prefer_untried(candidates, tried):
        if not tried:
            return candidates
        untried = [ep for ep in candidates if ep.name not in tried]
        note_candidate_selection(len(candidates), len(tried), len(untried))
        # All preferred candidates have been tried: retain the existing bounded
        # same-endpoint policy, rather than inventing a new retry or fallback.
        return untried or candidates

    def select_endpoint(self, *, model=None, tried=None) -> Optional[WorkspaceEndpoint]:
        compatible = [ep for ep in self.get_available_endpoints()
                      if endpoint_permits_model(ep, model)]
        available = self._prefer_untried(self._prefer_html_fresh(compatible), tried)
        if not available:
            logger.error("No available endpoints!")
            return None

        if len(available) == 1:
            return available[0]

        if self.strategy == "least_requests":
            # 加权最少请求: active_requests / weight 最小的优先
            # 平局时用 total_requests / weight 作为二级排序（均摊历史负载）
            # 仍然平局则随机打散，避免总是选第一个
            min_active = min(ep.active_requests / ep.weight for ep in available)
            # 筛选出 active_requests 最少的一组
            candidates = [ep for ep in available if ep.active_requests / ep.weight == min_active]
            if len(candidates) == 1:
                return candidates[0]
            # 在候选中选 total_requests / weight 最少的（均摊历史负载）
            min_total = min(ep.total_requests / ep.weight for ep in candidates)
            finalists = [ep for ep in candidates if ep.total_requests / ep.weight == min_total]
            return random.choice(finalists)

        elif self.strategy == "round_robin":
            # 加权轮询: 按 weight 展开
            total_weight = sum(ep.weight for ep in available)
            idx = self._rr_index % total_weight
            self._rr_index += 1
            cumulative = 0
            for ep in available:
                cumulative += ep.weight
                if idx < cumulative:
                    return ep
            return available[-1]

        else:  # random / weighted_random
            # 加权随机
            weights = [ep.weight for ep in available]
            return random.choices(available, weights=weights, k=1)[0]

    def select_endpoint_for_model(self, model: str, *, tried=None, api_type=None):
        """从可用端点中筛选支持指定模型的端点，再按策略选择。
        P1.3: HTML 软熔断优先跳过；全冷却时降级到"最小活跃"（同 CopilotProxy._select_endpoint 语义）。
        `api_type='decision'` 换用判定类部署表；其他调用方看不到那张表。"""
        available = self.get_available_endpoints()
        matched = self._prefer_untried(self._prefer_html_fresh(
            [ep for ep in available if model in _azure_models_for(ep, api_type)]), tried)
        if not matched:
            return None

        if len(matched) == 1:
            return matched[0]

        if self.strategy == "least_requests":
            min_active = min(ep.active_requests / ep.weight for ep in matched)
            candidates = [ep for ep in matched if ep.active_requests / ep.weight == min_active]
            if len(candidates) == 1:
                return candidates[0]
            min_total = min(ep.total_requests / ep.weight for ep in candidates)
            finalists = [ep for ep in candidates if ep.total_requests / ep.weight == min_total]
            return random.choice(finalists)
        elif self.strategy == "round_robin":
            total_weight = sum(ep.weight for ep in matched)
            idx = self._rr_index % total_weight
            self._rr_index += 1
            cumulative = 0
            for ep in matched:
                cumulative += ep.weight
                if idx < cumulative:
                    return ep
            return matched[-1]
        else:
            weights = [ep.weight for ep in matched]
            return random.choices(matched, weights=weights, k=1)[0]

    async def on_request_start(self, endpoint: WorkspaceEndpoint, *, model=None, api_type=None, payload=None):
        # No await between check and claim: atomic within the application's event loop.
        if not self.is_available(endpoint, model=model, api_type=api_type, payload=payload):
            endpoint.rejected_requests += 1
            raise self.unavailable([endpoint], model=model, api_type=api_type, payload=payload)
        route = self._route_circuit(endpoint, model, api_type, create=True)
        probe = endpoint.circuit_open
        if probe:
            endpoint.half_open_in_flight = True
            self._note_trial_started(endpoint)
            self._circuit_event(endpoint, 'OPEN', 'trial_admitted',
                                self._admission_evidence(endpoint, payload))
        lease = RequestAttempt(endpoint, endpoint.circuit_generation, probe,
                               payload_fingerprint=payload_fingerprint(payload))
        if route is not None:
            lease.route_circuit = route
            lease.route_generation = route.circuit_generation
            lease.route_probe = route.circuit_open
            route.active_requests += 1
            if lease.route_probe:
                route.half_open_in_flight = True
                self._note_trial_started(route)
                self._circuit_event(route, 'OPEN', 'trial_admitted',
                                    self._admission_evidence(route, payload))
        self._attempts.setdefault(id(endpoint), {})[id(lease)] = lease
        endpoint.active_requests += 1
        endpoint.total_requests += 1
        note_admission()
        return lease

    async def on_request_end(self, endpoint: WorkspaceEndpoint, success: bool,
                             is_client_error: bool = False, *, lease=None, cancelled=False, failure_scope='endpoint',
                             payload_scoped=False):
        lease = lease if lease is not None else self.current_attempt(endpoint)
        if lease.endpoint is not endpoint:
            raise RuntimeError("Request attempt endpoint mismatch")
        if lease.ended:
            return
        lease.ended = True
        note_admission_end(success, cancelled=cancelled, neutral=is_client_error)
        self._attempts.get(id(endpoint), {}).pop(id(lease), None)
        endpoint.active_requests = max(0, endpoint.active_requests - 1)
        failed = not success and not is_client_error and not cancelled
        if cancelled:
            endpoint.cancelled_requests += 1
        elif success:
            endpoint.completed_requests += 1
        elif failed:
            endpoint.total_errors += 1
            endpoint.last_error_time = time.time()
        else:
            endpoint.neutral_requests += 1
        request_id = telemetry_request_id()
        route = lease.route_circuit
        if route is not None:
            route.active_requests = max(0, route.active_requests - 1)
            self._settle_circuit(route, lease.route_generation, lease.route_probe, success,
                                 failed and failure_scope == 'model_api',
                                 cancelled=cancelled, request_id=request_id,
                                 fingerprint=lease.payload_fingerprint if payload_scoped else None)
        self._settle_circuit(endpoint, lease.generation, lease.probe, success,
                             failed and (failure_scope != 'model_api' or route is None),
                             cancelled=cancelled, request_id=request_id,
                             fingerprint=lease.payload_fingerprint if payload_scoped else None)

    def _settle_circuit(self, endpoint, generation, probe, success, failed,
                        *, cancelled=False, request_id=None, fingerprint=None):
        # Old in-flight results still count in telemetry, never override a newer trip/trial.
        if generation != endpoint.circuit_generation:
            return
        record = self.recovery(endpoint)
        if probe:
            endpoint.half_open_in_flight = False
            record.trial_started_at = None
            record.last_trial_at = time.monotonic()
            record.last_trial_outcome = ('succeeded' if success
                                         else 'failed' if failed else 'inconclusive')
            if success:
                endpoint.circuit_open = False
                endpoint.consecutive_errors = 0
                endpoint.circuit_generation += 1
                record.reset_streak()
                self._circuit_event(endpoint, 'HALF_OPEN', 'trial_succeeded')
                logger.info("Circuit breaker recovered for %s", endpoint.name)
            else:
                # A cancelled/client-rejected trial is inconclusive, not recovery.
                # Delay the next real trial to prevent repeated cancellation storms.
                if failed:
                    record.note_failure(request_id)
                    endpoint.consecutive_errors += 1
                # Which kind, and whether upstream ever answered, is the
                # discriminator for deciding later whether this full cooldown is
                # the right price: a cancellation before any response header
                # says nothing about upstream, while one after headers at least
                # proves it accepted the stream. Recorded, not acted on yet.
                extra = None if failed else {
                    'inconclusive_kind': 'cancelled' if cancelled else 'neutral',
                    'upstream_headers_received': _upstream_headers_seen()}
                self._open(endpoint, reason='trial_failed' if failed else 'trial_inconclusive',
                           extra=extra)
        elif success:
            endpoint.consecutive_errors = 0
            record.reset_streak()
        elif failed:
            if record.is_repeat_payload(fingerprint):
                # Telemetry (total_errors) already counted it; health does not.
                log_event({'kind': 'lb_repeat_payload_failure', 'endpoint_alias': endpoint.name,
                           'payload_fingerprint': fingerprint, 'repeat_payload_failure': True,
                           'consecutive_errors': endpoint.consecutive_errors})
                return
            record.note_failure(request_id)
            endpoint.consecutive_errors += 1
            if endpoint.consecutive_errors >= self.circuit_breaker_threshold:
                self._open(endpoint)

    def _note_trial_started(self, state):
        record = self.recovery(state)
        record.trial_started_at = record.last_trial_at = time.monotonic()

    def _admission_evidence(self, state, payload):
        """Why this trial was admitted, as fields rather than as an inference.

        The small-request preference already existed; nothing reported whether
        it had evidence to act on, so «did it work» was unanswerable from logs.
        """
        estimate = estimate_payload(payload) if payload is not None else None
        return {'small_input_evidence': self._has_small_input_evidence(state),
                'preference_window_remaining': self._trial_preference_wait(state, payload),
                'admitted_payload_small': (self._is_small_input(payload)
                                           if payload is not None else None),
                'admitted_estimate_complete': (bool(estimate['estimate_complete'])
                                               if estimate else None)}

    def recovery_stats(self, ep):
        """How long recovery has been waiting, and what the last trial did.

        Recovery needs a suitable business request to arrive, so «the cooldown
        ended N seconds ago and nobody has tried» is a real operational number.
        The 2026-10-16 GHCP review had to reconstruct a nine-minute gap from
        logs because nothing exposed it.
        """
        now = time.monotonic()
        record = self.recovery(ep)
        overdue = (ep.circuit_open and not ep.half_open_in_flight
                   and now >= ep.circuit_retry_at)
        return {"cooldown_elapsed_seconds": round(now - ep.circuit_retry_at, 3) if overdue else 0,
                "seconds_since_last_trial": (round(now - record.last_trial_at, 3)
                                             if record.last_trial_at is not None else None),
                "last_trial_outcome": record.last_trial_outcome,
                "last_trial_age_seconds": (round(now - record.last_trial_at, 3)
                                           if record.last_trial_outcome else None),
                "trial_in_flight_age_seconds": (round(now - record.trial_started_at, 3)
                                                if record.trial_started_at is not None else None)}

    def resilience_stats(self, ep):
        return {"circuit_state": self.circuit_state(ep),
                "consecutive_errors": ep.consecutive_errors,
                "half_open_in_flight": ep.half_open_in_flight,
                "retry_after_seconds": self.retry_after([ep]) if ep.circuit_open else 0,
                **self.recovery_stats(ep),
                "cancelled_requests": ep.cancelled_requests,
                "neutral_requests": ep.neutral_requests,
                "completed_requests": ep.completed_requests,
                "rejected_requests": ep.rejected_requests,
                "usage_record_errors": ep.usage_record_errors,
                "model_api_circuits": [{'model': v.model, 'api_type': v.api_type,
                    'circuit_state': self.circuit_state(v), 'consecutive_errors': v.consecutive_errors,
                    'half_open_in_flight': v.half_open_in_flight,
                    'retry_after_seconds': self.retry_after([v]) if v.circuit_open else 0}
                    for v in self._route_circuits.values() if v.owner is ep]}

    def get_stats(self) -> dict:
        endpoints_stats = []
        for ep in self.endpoints:
            stat = {
                "name": ep.name,
                "active_requests": ep.active_requests,
                "total_requests": ep.total_requests,
                "total_errors": ep.total_errors,
                "successful_requests": ep.successful_requests,
                "error_rate": round(ep.total_errors / ep.total_requests * 100, 2) if ep.total_requests > 0 else 0,
                "circuit_open": ep.circuit_open,
                **self.resilience_stats(ep),
                "total_input_tokens": ep.total_input_tokens,
                "total_output_tokens": ep.total_output_tokens,
                "total_cache_creation_tokens": ep.total_cache_creation_tokens,
                "total_cache_read_tokens": ep.total_cache_read_tokens,
                "total_tokens": ep.total_input_tokens + ep.total_output_tokens,
                "avg_response_time_ms": round(ep.total_response_time / ep.successful_requests * 1000, 1) if ep.successful_requests > 0 else 0,
                "model_stats": ep.model_stats,
            }
            if hasattr(ep, "deployments"):
                stat["deployments"] = ep.deployments
                if getattr(ep, "decision_deployments", None):
                    stat["decision_deployments"] = dict(ep.decision_deployments)
            elif getattr(ep, "provider", None) == "azure_anthropic" and ep.models:
                # Foundry declares its models as `deployments` in config and has
                # no Models API to ask, so this list is the only statement of
                # what it serves — and it is the spelling most easily got wrong
                # (dashes, not dots). Reported under the same key the Azure
                # OpenAI face uses, so one column renders both.
                stat["deployments"] = list(ep.models)
            endpoints_stats.append(stat)
        return {"endpoints": endpoints_stats}


# ==================== Claude Proxy (使用原生 Anthropic 端点) ====================

class ClaudeProxy:
    """An Anthropic Messages upstream pool.

    Serves `/v1/messages` against endpoints that speak the Anthropic Messages
    protocol at `{api_base}/anthropic/v1/messages`. Databricks and Microsoft
    Foundry both do (verified 2026-10-17), so one class serves both — they
    differ only in the auth header and in whether the Databricks-specific
    payload normalisation applies.
    """

    def __init__(self, load_balancer: LoadBalancer, api_key: str, provider: str = "databricks"):
        self.load_balancer = load_balancer
        self.api_key = api_key
        # Which provider this pool represents. Drives the payload normalisation
        # and the pricing口径; never inferred from the model name, because the
        # same canonical model exists on several providers at different prices.
        self.provider = provider
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=None, write=60.0, pool=30.0),
            limits=httpx.Limits(
                max_connections=200,
                max_keepalive_connections=50,
                keepalive_expiry=30.0,
            ),
            http2=False,
            event_hooks={'response': [_guard_upstream_error_response]},
        )
        self.global_stats = GlobalStats()
        self.today_model_stats: dict = {}
        self.today_date: str = date.today().isoformat()
        # P1.3: HTML soft cooldown counters（与 CopilotProxy 对齐）
        self.upstream_html_events_total = 0
        self.upstream_html_events_by_status: Dict[str, int] = {}

    def _record_usage(self, endpoint: WorkspaceEndpoint, model: str, input_tokens: int, output_tokens: int, elapsed: float,
                      cache_creation_tokens: int = 0, cache_read_tokens: int = 0, *, generation_outcome="completed", usage_fields=None):
        """记录 token 用量和延迟指标"""
        # Prometheus histogram（提供 p50/p95/p99 分位数观测）
        if generation_outcome == "completed":
            LATENCY_HISTOGRAM.observe("databricks", "messages", elapsed, tenant=_CURRENT_TENANT.get())
        # 端点级别
        endpoint.total_input_tokens += input_tokens
        endpoint.total_output_tokens += output_tokens
        endpoint.total_cache_creation_tokens += cache_creation_tokens
        endpoint.total_cache_read_tokens += cache_read_tokens
        endpoint.total_response_time += elapsed
        endpoint.successful_requests += int(generation_outcome == "completed")
        if model not in endpoint.model_stats:
            endpoint.model_stats[model] = {"input_tokens": 0, "output_tokens": 0, "cache_creation_tokens": 0, "cache_read_tokens": 0, "requests": 0}
        endpoint.model_stats[model]["input_tokens"] += input_tokens
        endpoint.model_stats[model]["output_tokens"] += output_tokens
        endpoint.model_stats[model]["cache_creation_tokens"] += cache_creation_tokens
        endpoint.model_stats[model]["cache_read_tokens"] += cache_read_tokens
        endpoint.model_stats[model]["requests"] += 1
        # 全局级别
        self.global_stats.total_input_tokens += input_tokens
        self.global_stats.total_output_tokens += output_tokens
        self.global_stats.total_cache_creation_tokens += cache_creation_tokens
        self.global_stats.total_cache_read_tokens += cache_read_tokens
        self.global_stats.total_response_time += elapsed
        self.global_stats.successful_requests += int(generation_outcome == "completed")
        self.global_stats.total_requests += 1
        # 当天 per-model 累加（跨 0 点自动滚动）
        today_iso = date.today().isoformat()
        if today_iso != self.today_date:
            self.today_model_stats = {}
            self.today_date = today_iso
        tm = self.today_model_stats.setdefault(model, {"input_tokens": 0, "output_tokens": 0, "cache_creation_tokens": 0, "cache_read_tokens": 0, "requests": 0})
        tm["input_tokens"] += input_tokens
        tm["output_tokens"] += output_tokens
        tm["cache_creation_tokens"] += cache_creation_tokens
        tm["cache_read_tokens"] += cache_read_tokens
        tm["requests"] += 1
        if usage_store and (usage_fields is None or usage_fields):
            # 三个 Anthropic Messages 池**都是** ClaudeProxy（CopilotMessagesProxy
            # 直接继承它），所以硬编码 'databricks' 会把 Foundry 与 GHCP-messages
            # 的每一条用量都记成 Databricks —— 计价口径从源头就错，日聚合加列也
            # 救不回来。getattr 兜住 object.__new__ 构造的测试替身。
            usage_store.record(model, input_tokens, output_tokens,
                               cache_creation_tokens, cache_read_tokens,
                               provider=getattr(self, "provider", "databricks"),
                               tenant=_CURRENT_TENANT.get(), request_id=telemetry_request_id(),
                               generation_outcome=generation_outcome,usage_fields=usage_fields,
                               is_error=generation_outcome != "completed")

    async def close(self):
        await self.client.aclose()

    def verify_api_key(self, key: str) -> bool:
        # P3.2: empty key never matches, even if self.api_key was configured empty
        # (which can happen when auth.api_key is unset and only auth.api_keys is used).
        return bool(key) and key == self.api_key

    def _normalize_for_databricks(self, body: dict) -> None:
        """移除这些 Anthropic Messages 上游不接受的字段，原地修改 body。

        这套规整是对着 Databricks 写的（它只接受顶层 system、不认
        `context_management` / `tool_reference`、tools 里不认 `defer_loading`）。

        **我原先假设 Foundry 作为 Anthropic 原生面不需要这些，实测推翻了：**
        2026-10-17 用真凭据直连，带 `context_management` 的请求被 Foundry 回
        `400 invalid_request_error: context_management: Extra inputs are not
        permitted`。所以 Foundry 至少共享其中一项拒绝，不是 Databricks 的超集。

        由此采取保守做法：两个 provider 都施加同一套规整（`_NORMALISING_MESSAGES_PROVIDERS`）。
        规整只做删减、不增不改，对不拒绝该字段的上游最多是少发一个字段；而漏删会
        换来一个 400。要按 provider 放宽某一项，先对那个上游实测该字段被接受。

        规整仍然**按 provider 施加在各自的 body 副本上**，不是在入口统一做掉 ——
        这样将来逐项放宽时不必重构，且一个 provider 的删减不会影响另一个的判断。
        """

        # 转换模型名称
        # 模型名转换**只对 Databricks**：它用 `databricks-claude-*` 的命名，而
        # Foundry 用短横、GHCP 用点号，跨 provider 的改写已由编排器经
        # claude_model_identity 完成。对 copilot/Foundry 再套一次 Databricks 转换，
        # 会把一个它们认识的 id 变成它们不认识的，表现为 404 unsupported_model ——
        # 实测踩到过。
        if getattr(self, "provider", "databricks") == "databricks" and "model" in body:
            body["model"] = get_databricks_model(body["model"])
        
        # 移除 Databricks 不支持的顶层字段（如新版 Claude Code 发送的 context_management 等）
        note_parameter_drops(databricks_parameter_drops(body,adaptive_supported=supports_adaptive_thinking(body.get('model',''))))
        unsupported_fields = ["context_management"]
        preserve_native_effort(body)
        for field_name in unsupported_fields:
            if field_name in body:
                logger.info(f"Removing unsupported field_name: {field_name}")
                del body[field_name]

        # 新版 Claude Code 可能把 system prompt 作为 messages[].role=system 发送；
        # Databricks Anthropic endpoint 只接受顶层 system，不接受 system role message。
        promoted_system_messages = promote_system_messages(body)
        if promoted_system_messages > 0:
            logger.info(f"Promoted {promoted_system_messages} system messages to top-level system")

        # 清理 tools 中 Databricks 不支持的嵌套字段
        # Claude Code 2.1.69+ 新增了 defer_loading, input_examples 等字段
        unsupported_tool_fields = ["defer_loading", "input_examples"]
        if "tools" in body and isinstance(body["tools"], list):
            cleaned_count = 0
            for tool in body["tools"]:
                if isinstance(tool, dict):
                    for tf in unsupported_tool_fields:
                        if tf in tool:
                            del tool[tf]
                            cleaned_count += 1
                        # 也检查 custom 子对象（错误信息指向 tools.0.custom.defer_loading）
                        if "custom" in tool and isinstance(tool["custom"], dict) and tf in tool["custom"]:
                            del tool["custom"][tf]
                            cleaned_count += 1
            if cleaned_count > 0:
                logger.info(f"Cleaned {cleaned_count} unsupported fields from tools")

        # 清理 messages 中 Databricks 不支持的 content type
        # Databricks 仅支持: document, image, search_result, text
        # Claude Code 2.1.69+ 新增了 tool_reference 等类型
        # 注意: tool_reference 可能嵌套在 tool_result.content 内部
        # 错误路径示例: messages.3.content.0.tool_result.content.0
        unsupported_content_types = {"tool_reference"}
        if "messages" in body and isinstance(body["messages"], list):
            for msg in body["messages"]:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, list):
                    # 清理顶层 content blocks
                    original_len = len(content)
                    msg["content"] = [
                        block for block in content
                        if not (isinstance(block, dict) and block.get("type") in unsupported_content_types)
                    ]
                    removed = original_len - len(msg["content"])
                    if removed > 0:
                        logger.info(f"Removed {removed} unsupported content blocks from message")
                    # 清理 tool_result 内部嵌套的 content blocks
                    for block in msg["content"]:
                        if isinstance(block, dict) and block.get("type") == "tool_result":
                            inner_content = block.get("content")
                            if isinstance(inner_content, list):
                                original_inner = len(inner_content)
                                block["content"] = [
                                    inner for inner in inner_content
                                    if not (isinstance(inner, dict) and inner.get("type") in unsupported_content_types)
                                ]
                                inner_removed = original_inner - len(block["content"])
                                if inner_removed > 0:
                                    logger.info(f"Removed {inner_removed} unsupported content blocks from tool_result")

        # 清理 cache_control 中 Databricks 不支持的额外字段
        # Claude Code 发送 {"type": "ephemeral", "scope": "turn"}，Databricks 仅接受 {"type": "ephemeral"}
        cc_cleaned = strip_cache_control_extras(body)
        if cc_cleaned > 0:
            logger.info(f"Stripped extra fields from {cc_cleaned} cache_control objects")

        # 处理 thinking 参数兼容性 —— 判断逻辑抽到模块级 `supports_adaptive_thinking()`
        # 便于独立单元测试和未来扩展。Adaptive 是 Anthropic 官方推荐的当前协议；
        # 采用黑名单策略后 Opus 5 / Sonnet 5 及未来更高版本自动走 adaptive。
        # 注意：`body["model"]` 已被 get_databricks_model() 替换为 databricks 内部名。
        if "thinking" in body and isinstance(body["thinking"], dict):
            thinking_type = body["thinking"].get("type")
            model = body.get("model", "")
            supports_adaptive = supports_adaptive_thinking(model)

            if supports_adaptive:
                # 新模型: 使用 adaptive，移除多余的 budget_tokens
                if thinking_type == "adaptive" and "budget_tokens" in body["thinking"]:
                    del body["thinking"]["budget_tokens"]
                    logger.info(f"Removed budget_tokens for adaptive thinking ({model})")
            else:
                # 旧模型: 不支持 adaptive，需转换为 enabled + budget_tokens
                if thinking_type == "adaptive":
                    body["thinking"]["type"] = "enabled"
                    max_tokens = body.get("max_tokens", 16000)
                    budget = body["thinking"].pop("budget_tokens", None) or max(1024, int(max_tokens * 0.8))
                    if max_tokens <= budget:
                        body["max_tokens"] = budget + 1
                    body["thinking"]["budget_tokens"] = budget
                    logger.info(f"Converted adaptive -> enabled with budget_tokens={budget} for {model}")
                elif thinking_type == "enabled" and "budget_tokens" not in body["thinking"]:
                    max_tokens = body.get("max_tokens", 16000)
                    budget = max(1024, int(max_tokens * 0.8))
                    if max_tokens <= budget:
                        body["max_tokens"] = budget + 1
                    body["thinking"]["budget_tokens"] = budget
                    logger.info(f"Added missing budget_tokens: {budget}")
        

    async def _upstream_target(self, endpoint, model=None) -> tuple:
        """这次尝试要打的 URL 与请求头。

        三个 Anthropic Messages provider 的差异都收在这一个钩子里：
        Databricks 与 Foundry 都是 `{api_base}/anthropic/v1/messages` 加一个静态
        凭据；GitHub Copilot 是 `{session_base_url}/v1/messages`，凭据是需要异步
        交换、会过期的会话 token，另外还要带 editor 头部（缺了 GitHub 会以
        「Please only use approved clients」回 403）。所以这个钩子是 async。
        """
        headers = _messages_auth_headers(endpoint)
        if getattr(endpoint, 'auth', 'token') == 'aad':
            # PAT 会过期且九个工作区会同时失效（2026-12-22 实测）；Entra token 由
            # DefaultAzureCredential 缓存与续期。get_token 同步，放线程里。
            token = await asyncio.to_thread(_azure_credential().get_token, DATABRICKS_ENTRA_SCOPE)
            headers["Authorization"] = f"Bearer {token.token}"
        if _unity_gateway_model(endpoint, model):
            root = endpoint.api_base.rstrip('/').removesuffix('/serving-endpoints')
            return f"{root}/ai-gateway/anthropic/v1/messages", headers
        return f"{endpoint.api_base}/anthropic/v1/messages", headers

    @staticmethod
    def _upstream_body(endpoint, body: dict) -> dict:
        """发给这个端点的 body。只有 Unity Gateway 需要另一种模型名；`body` 本身不改，
        因为重试可能换到另一个端点，且用量与计价按 `databricks-claude-*` 记。"""
        native = _unity_gateway_model(endpoint, body.get('model'))
        return {**body, 'model': native} if native else body

    async def proxy_request(self, body: dict, stream: bool = False, request_id: Optional[str] = None):
        """代理请求到 Databricks 原生 Anthropic 端点。P1.4: request_id 沿路传到
        _stream_request/_normal_request，让 SSE error 与结构化日志能关联 X-Request-Id。"""
        # Harnesses build this proxy via object.__new__ and set attributes by
        # hand, so a new field must degrade rather than crash there.
        if getattr(self, "provider", "databricks") in _NORMALISING_MESSAGES_PROVIDERS:
            self._normalize_for_databricks(body)

        max_retries = 3
        last_error = None
        model = body.get("model", "unknown")
        start_time = time.time()
        tried = set()

        for attempt in range(max_retries):
            endpoint = self.load_balancer.select_endpoint(model=model, tried=tried)
            if not endpoint:
                if self.load_balancer.endpoints and not any(
                        endpoint_permits_model(ep, model) for ep in self.load_balancer.endpoints):
                    # 404 unsupported_model（而不是 unavailable）是**有意**的：它在
                    # `_messages_failover_allowed` 的白名单里，所以「这个 provider 的账户
                    # 一个都不合格」会交给下一条路径，而不是变成客户端看到的终局错误。
                    raise HTTPException(status_code=404, detail={'error': {'code': 'unsupported_model',
                        'message': f'No configured {getattr(self, "provider", "databricks")} '
                                   'endpoint permits this model'}})
                raise self.load_balancer.unavailable()
            tried.add(endpoint.name)

            observe_route_budget(getattr(self, 'provider', 'databricks'), 'messages', model, body, endpoint.name)
            attempt_lease = await self.load_balancer.on_request_start(endpoint)

            try:
                url, headers = await self._upstream_target(endpoint, model)
            except BaseException as e:
                # 取凭据失败时请求没有发出，但准入租约已经拿了；不归还会让
                # active_requests 永久虚高，发布排空等不到 0。
                await _finish_cleanup(self.load_balancer.on_request_end(
                    endpoint, success=False, lease=attempt_lease,
                    cancelled=isinstance(e, asyncio.CancelledError)))
                raise

            logger.info(f"[{body.get('model')}] -> {endpoint.name} (attempt {attempt + 1})")

            try:

                if stream:
                    return await self._stream_request(endpoint, url, body, headers, model=model, start_time=start_time, attempt_lease=attempt_lease, request_id=request_id)
                else:
                    result = await self._normal_request(endpoint, url, body, headers, model=model, start_time=start_time, request_id=request_id)
                    success,neutral = _buffered_settlement(result)
                    await self.load_balancer.on_request_end(endpoint, success=success, is_client_error=neutral, lease=attempt_lease)
                    return result
                    
            except asyncio.CancelledError:
                await _finish_cleanup(self.load_balancer.on_request_end(
                    endpoint, success=False, lease=attempt_lease, cancelled=True))
                raise
            except _SemanticResponseError as exc:
                await self.load_balancer.on_request_end(endpoint,success=False,is_client_error=exc.neutral,lease=attempt_lease)
                raise
            except httpx.HTTPStatusError as e:
                last_error = e
                self.global_stats.total_errors += 1
                # 429 rate limit 也应该触发熔断，因为表示服务端过载
                is_client_error = 400 <= e.response.status_code < 500 and e.response.status_code not in (401, 403, 429)
                await self.load_balancer.on_request_end(endpoint, success=False, is_client_error=is_client_error, lease=attempt_lease)

                if _retry_rejected_response(e.response, attempt, max_retries):
                    logger.warning(f"{endpoint.name} returned {e.response.status_code}, retrying...")
                    await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                    continue
                else:
                    try:
                        body_text = e.response.text
                    except Exception:
                        body_text = ""
                    upstream_ct = e.response.headers.get("content-type", "")
                    upstream_hdrs = e.response.headers
                    error_body = _build_upstream_error_detail(
                        e.response.status_code, body_text, "Databricks", endpoint.name,
                        content_type=upstream_ct, upstream_headers=upstream_hdrs,
                        lb_request_id=request_id,   # P1.4: 透传 X-Request-Id
                    )
                    # P1.3: HTML 检测触发软熔断 + 结构化日志
                    if error_body.get("error", {}).get("code") == "upstream_html_error":
                        ids = error_body["error"].get("upstream_ids") or {}
                        _note_upstream_html(self, endpoint, "Databricks", "messages",
                                            e.response.status_code, upstream_ids=ids)
                    logger.error("Upstream HTTP request rejected (%s)", e.response.status_code)
                    _account_terminal_http_error(self,endpoint,model,start_time,'messages',e.response)
                    raise HTTPException(status_code=e.response.status_code, detail=error_body,
                                        headers=_http_error_headers(e.response))

            except Exception as e:
                last_error = e
                self.global_stats.total_errors += 1
                logger.error(f"{endpoint.name} failed: {e}")
                await self.load_balancer.on_request_end(endpoint, success=False, lease=attempt_lease,
                                                        is_client_error=isinstance(e, httpx.PoolTimeout) or _graceful_shutdown_failure(e))
                if _may_replay_transport(e, attempt, max_retries):
                    await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                    continue
                break
        
        # 与 CopilotProxy._proxy 的收尾对齐：从前这里丢掉 last_error，无条件抛一个
        # 固定文案的 502 —— PoolTimeout / ConnectError / RemoteProtocolError 在客户端
        # 看来完全一样，而 docs/RESILIENCE.md 里 503（连接获取/建立失败，未执行，可重放）
        # 与 502（执行不明，禁止重放）的语义区分在这条路径上整个丢失了。
        if _replay_safe_transport_failure(last_error):
            raise HTTPException(
                status_code=503,
                detail={"error": {
                    "code": "upstream_connect_failed",
                    "message": ("Could not establish a connection to any Databricks endpoint. "
                                "The request was not executed upstream."),
                    "failure_type": type(last_error).__name__ if last_error else "unknown",
                }})
        raise HTTPException(
            status_code=502,
            detail={"error": {
                "code": "upstream_request_failed",
                "message": ("Upstream request failed; execution may have occurred. "
                            "Not replayed after ambiguous failure."),
                "failure_type": type(last_error).__name__ if last_error else "unknown",
            }})

    async def _normal_request(self, endpoint, url, body, headers, model: str = "unknown", start_time: float = 0,
                                request_id: Optional[str] = None) -> JSONResponse:
        """非流式请求 - 直接透传"""
        # getattr 与同一函数里的 observe_route_budget 一致：真正的 __init__ 一定设了
        # provider，但测试里有用 object.__new__ 手搭的 proxy，硬取会变成 AttributeError。
        response = await inference_call(self.client.post(url, json=self._upstream_body(endpoint, body), headers=headers),
                                        getattr(self, 'provider', 'databricks'), 'messages',
                                        model=model, endpoint=endpoint.name)
        response.raise_for_status()

        return _buffered_result(self,endpoint,response,model,'messages',start_time,effort_response_headers(body),
                                upstream_model=_unity_gateway_model(endpoint, model))

    async def _stream_request(self, endpoint, url, body, headers, max_retries: int = 3, model: str = "unknown", start_time: float = 0, attempt_lease=None,
                                request_id: Optional[str] = None) -> StreamingResponse:
        """流式请求 - 直接透传 Databricks 的 Anthropic 格式响应，支持重试"""

        proxy_self = self
        tried = {endpoint.name}

        request_lease = {"endpoint": endpoint, "active": True,
                         "lease": attempt_lease if attempt_lease is not None else self.load_balancer.current_attempt(endpoint)}

        async def end_current_request(success: bool, is_client_error: bool = False, *, cancelled=False):
            if not request_lease["active"]:
                return
            await proxy_self.load_balancer.on_request_end(
                request_lease["endpoint"], success=success, is_client_error=is_client_error,
                lease=request_lease["lease"], cancelled=cancelled
            )
            request_lease["active"] = False

        async def start_current_request(current):
            if request_lease["active"]:
                raise RuntimeError("Databricks stream request lease already active")
            rejection = _stream_capability_error('databricks', 'messages', model, body, current.name,
                metadata={'request_id': request_id} if request_id else None)
            if rejection is not None:
                return rejection
            request_lease["endpoint"] = current
            tried.add(current.name)
            request_lease["lease"] = await proxy_self.load_balancer.on_request_start(current)
            request_lease["active"] = True

        async def release_abandoned_request():
            await end_current_request(success=False, is_client_error=True, cancelled=True)

        async def stream_generator():
            current_endpoint = endpoint
            current_url = url
            current_headers = headers
            sent_any_content = False

            HEARTBEAT = b": keep-alive\n\n"
            wire_output = _SSEWireOutput()

            for attempt in range(max_retries):
                response = None
                observation = None
                pump_task = None

                try:
                    req = proxy_self.client.build_request("POST", current_url, json=proxy_self._upstream_body(current_endpoint, body), headers=current_headers)
                    async with aclosing(_await_with_heartbeat(
                        inference_call(proxy_self.client.send(req, stream=True),
                                       getattr(proxy_self, 'provider', 'databricks'),
                                       'messages', model=model, endpoint=current_endpoint.name, stream=True), HEARTBEAT
                    )) as pending_headers:
                        async for kind, payload in pending_headers:
                            if kind == "heartbeat":
                                yield wire_output.heartbeat(payload)
                            else:
                                response = payload

                    if response.status_code >= 400 or invalid_stream_type(response.headers.get('content-type','')):
                        error_body = await _bounded_error_body(response)
                        # 429 rate limit 也触发熔断
                        is_client_error = 400 <= response.status_code < 500 and response.status_code not in (401, 403, 429)

                        upstream_ct = response.headers.get("content-type", "")
                        # 只记状态码：上游错误正文不进日志（见 safe_diagnostics 的边界）。
                        logger.error("Upstream stream request rejected (%s)", response.status_code)

                        # P1.3: 用 _build_upstream_error_detail 复用 HTML 识别通道，然后
                        # 只把 upstream_html_error 触发软熔断（不改 event: error 帧的 shape）
                        _detail_probe = _build_upstream_error_detail(
                            response.status_code, error_body.decode('utf-8',errors='replace') if isinstance(error_body,bytes) else str(error_body), "Databricks", current_endpoint.name,
                            content_type=upstream_ct, upstream_headers=response.headers,
                        )
                        is_client_error = is_client_error or _request_local_rejection(_detail_probe)
                        if _detail_probe.get("error", {}).get("code") == "upstream_html_error":
                            ids = _detail_probe["error"].get("upstream_ids") or {}
                            _note_upstream_html(proxy_self, current_endpoint, "Databricks", "messages",
                                                response.status_code, upstream_ids=ids)

                        await end_current_request(success=False, is_client_error=is_client_error)

                        # 可重试的状态码
                        if _retry_rejected_response(response, attempt, max_retries):
                            logger.warning(f"{current_endpoint.name} returned {response.status_code}, retrying stream...")
                            await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                            new_endpoint = proxy_self.load_balancer.select_endpoint(model=model, tried=tried)
                            if new_endpoint:
                                current_endpoint = new_endpoint
                                current_url, current_headers = await self._upstream_target(current_endpoint, model)
                                rejection = await start_current_request(current_endpoint)
                                if rejection is not None:
                                    yield rejection
                                    return
                                logger.info(f"[{body.get('model')}] -> {current_endpoint.name} (stream attempt {attempt + 2})")
                                continue

                        # P1.4: 把 [req=...] 前缀到 error.message，与 Copilot 侧对齐
                        _account_terminal_http_error(proxy_self,current_endpoint,model,start_time,'messages',response)
                        yield _sse_terminal_from_upstream_detail('messages',_detail_probe,
                                                                metadata={'request_id':request_id} if request_id else None)
                        return

                    def own_pump(task, owned_queue):
                        nonlocal pump_task, queue
                        pump_task, queue = task, owned_queue
                    queue = None
                    observation = _SSEObservation("messages")
                    async with aclosing(_framed_sse(response, on_pump=own_pump)) as frames:
                        async for frame in frames:
                            if frame is None:
                                yield wire_output.heartbeat(HEARTBEAT)
                                continue
                            sent_any_content = True
                            observation.observe(frame)
                            if observation.last_event == 'message_start':
                                frame = _restore_reported_model(frame, current_endpoint, model)
                            if observation.terminal:
                                success = observation.outcome == "completed"
                                await end_current_request(success=success, is_client_error=observation.neutral or observation.outcome == "incomplete")
                                _record_observation_usage(proxy_self,current_endpoint,model,start_time,observation)
                                note_content_offered(observation.frame_has_content)
                                yield wire_output.frame(frame)
                                return
                            note_content_offered(observation.frame_has_content)
                            yield wire_output.frame(frame)
                    await end_current_request(success=False)
                    # P1.4: 透传 request_id 到 truncated error
                    _trunc_msg = _apply_request_id_prefix(
                        "Upstream ended without message_stop; cause undetermined",
                        {"request_id": request_id} if request_id else None,
                    )
                    yield _sse_terminal_error('messages','upstream_truncated',_trunc_msg)
                    return

                except (_LocalStreamLimit, _LocalObserverError) as e:
                    note_local_terminal(e.code)
                    await end_current_request(success=False, is_client_error=True)
                    _msg = _apply_request_id_prefix(str(e), {"request_id": request_id} if request_id else None)
                    payload = {"type": "error", "error": {"code": e.code, "type": "local_resource_limit" if isinstance(e, _LocalStreamLimit) else "local_observer_error", "message": _msg,
                              "retryable": False, "execution_certainty": "unknown"}}
                    yield f"event: error\ndata: {json.dumps(payload)}\n\n".encode()
                    return

                except (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout,
                        httpx.ConnectError, httpx.RemoteProtocolError,
                        httpx.ReadError, httpx.WriteError) as e:
                    note_exception(e)
                    # 网络超时/连接错误/上游中断 - 触发熔断, 可重试
                    note_exception(e)
                    error_detail = f"{type(e).__name__}: Upstream request could not complete; execution may have occurred."
                    logger.error(f"Stream network error on {current_endpoint.name}: {error_detail}")
                    await end_current_request(success=False, is_client_error=False)

                    if response is None and not sent_any_content and _may_replay_transport(e, attempt, max_retries):
                        await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                        new_endpoint = proxy_self.load_balancer.select_endpoint(model=model, tried=tried)
                        if new_endpoint:
                            current_endpoint = new_endpoint
                            current_url, current_headers = await self._upstream_target(current_endpoint, model)
                            rejection = await start_current_request(current_endpoint)
                            if rejection is not None:
                                yield rejection
                                return
                            logger.info(f"[{body.get('model')}] -> {current_endpoint.name} (stream retry {attempt + 2})")
                            continue

                    # P1.4: request_id 前缀到 network-error message
                    _detail = _apply_request_id_prefix(error_detail, {"request_id": request_id} if request_id else None)
                    yield _sse_terminal_error('messages','upstream_transport_error',_detail)
                    return

                except Exception as e:
                    note_exception(e)
                    error_detail = f"{type(e).__name__}: Upstream request could not complete; execution may have occurred."
                    logger.error("Stream failed (%s)", type(e).__name__)
                    await end_current_request(success=False, is_client_error=isinstance(e, httpx.PoolTimeout) or _graceful_shutdown_failure(e))
                    _detail = _apply_request_id_prefix(error_detail, {"request_id": request_id} if request_id else None)
                    yield _sse_terminal_error('messages','upstream_stream_error',_detail)
                    return

                finally:
                    timing_end_stream()
                    note_stream_end(observation)
                    _record_observation_usage(proxy_self,current_endpoint,model,start_time,observation)
                    await _finish_cleanup(_close_stream_resources(pump_task, response))

        return _LifecycleStreamingResponse(
            _LifecycleAsyncIterator(stream_generator(), release_abandoned_request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
        )
    
    def get_stats(self) -> dict:
        gs = self.global_stats
        uptime = time.time() - gs.start_time
        return {
            "global": {
                "uptime_seconds": round(uptime, 1),
                "total_requests": gs.total_requests,
                "total_errors": gs.total_errors,
                "total_input_tokens": gs.total_input_tokens,
                "total_output_tokens": gs.total_output_tokens,
                "total_cache_creation_tokens": gs.total_cache_creation_tokens,
                "total_cache_read_tokens": gs.total_cache_read_tokens,
                "total_tokens": gs.total_input_tokens + gs.total_output_tokens,
                "avg_response_time_ms": round(gs.total_response_time / gs.successful_requests * 1000, 1) if gs.successful_requests > 0 else 0,
                "requests_per_minute": round(gs.total_requests / (uptime / 60), 2) if uptime > 0 else 0,
            },
            **self.load_balancer.get_stats(),
        }


# ==================== Azure OpenAI Proxy ====================

class AzureOpenAIProxy:
    def __init__(self, load_balancer: LoadBalancer, api_key: str):
        self.load_balancer = load_balancer
        self.api_key = api_key
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=None, write=60.0, pool=30.0),
            limits=httpx.Limits(
                max_connections=200,
                max_keepalive_connections=50,
                keepalive_expiry=30.0,
            ),
            http2=False,
            event_hooks={'response': [_guard_upstream_error_response]},
        )
        self.global_stats = GlobalStats()
        # P1.3: HTML soft cooldown counters（与 CopilotProxy 对齐）
        self.upstream_html_events_total = 0
        self.upstream_html_events_by_status: Dict[str, int] = {}

    def verify_api_key(self, key: str) -> bool:
        # P3.2: empty key never matches, even if self.api_key was configured empty
        # (which can happen when auth.api_key is unset and only auth.api_keys is used).
        return bool(key) and key == self.api_key

    async def close(self):
        await self.client.aclose()

    def _record_usage(self, endpoint: AzureOpenAIEndpoint, model: str, input_tokens: int, output_tokens: int, elapsed: float,
                      cache_creation_tokens: int = 0, cache_read_tokens: int = 0,
                      api_type: str = "chat", *, generation_outcome="completed", usage_fields=None):
        """记录 token 用量和延迟指标"""
        # Prometheus histogram（提供 p50/p95/p99 分位数观测）
        if generation_outcome == "completed":
            LATENCY_HISTOGRAM.observe("azure", api_type, elapsed, tenant=_CURRENT_TENANT.get())
        endpoint.total_input_tokens += input_tokens
        endpoint.total_output_tokens += output_tokens
        endpoint.total_cache_creation_tokens += cache_creation_tokens
        endpoint.total_cache_read_tokens += cache_read_tokens
        endpoint.total_response_time += elapsed
        endpoint.successful_requests += int(generation_outcome == "completed")
        if model not in endpoint.model_stats:
            endpoint.model_stats[model] = {"input_tokens": 0, "output_tokens": 0, "cache_creation_tokens": 0, "cache_read_tokens": 0, "requests": 0}
        endpoint.model_stats[model]["input_tokens"] += input_tokens
        endpoint.model_stats[model]["output_tokens"] += output_tokens
        endpoint.model_stats[model]["cache_creation_tokens"] += cache_creation_tokens
        endpoint.model_stats[model]["cache_read_tokens"] += cache_read_tokens
        endpoint.model_stats[model]["requests"] += 1
        self.global_stats.total_input_tokens += input_tokens
        self.global_stats.total_output_tokens += output_tokens
        self.global_stats.total_cache_creation_tokens += cache_creation_tokens
        self.global_stats.total_cache_read_tokens += cache_read_tokens
        self.global_stats.total_response_time += elapsed
        self.global_stats.successful_requests += int(generation_outcome == "completed")
        self.global_stats.total_requests += 1
        if usage_store and (usage_fields is None or usage_fields):
            usage_store.record(model, input_tokens, output_tokens,
                               cache_creation_tokens, cache_read_tokens,
                               provider='azure_openai', tenant=_CURRENT_TENANT.get(), request_id=telemetry_request_id(),
                               generation_outcome=generation_outcome,usage_fields=usage_fields,
                               is_error=generation_outcome != "completed")

    async def proxy_responses(self, body: dict, stream: bool = False):
        """代理 Azure OpenAI Responses API"""
        return await self._proxy(body, stream=stream, api_type="responses")

    async def proxy_chat_completions(self, body: dict, stream: bool = False):
        """代理 Azure OpenAI Chat Completions API"""
        return await self._proxy(body, stream=stream, api_type="chat")

    async def proxy_decision(self, body: dict):
        """代理 Microsoft Decision（`/providers/microsoft/v1/systemone`），只有非流式。

        与两个生成式入口共用同一条重试/熔断/结算路径，所以「执行状态不明不重放」
        原样适用：判定请求虽然没有工具副作用，但每次执行都计费，不明状态下重放
        等于替调用方多花一次钱。
        """
        return await self._proxy(body, stream=False, api_type="decision")

    async def proxy_images(self, request: "ImageRequest", operation: str):
        """代理 `/openai/v1/images/{generations,edits}`，只有非流式。

        与判定面一样走同一条重试/熔断/结算路径（`_proxy`），区别只在请求体：
        multipart 不能用 `json=` 发，所以以预编码的字节 + 内容头交给 `_proxy`。
        """
        return await self._proxy(request.fields, stream=False, api_type="images",
                                 image_request=request, operation=operation)

    async def _proxy(self, body: dict, stream: bool, api_type: str, *,
                     image_request: Optional["ImageRequest"] = None, operation: Optional[str] = None):
        model = body.get("model", "unknown")
        max_retries = 3
        last_error = None
        start_time = time.time()
        tried = set()

        if stream and api_type == "chat" and "stream_options" not in body:
            body["stream_options"] = {"include_usage": True}

        for attempt in range(max_retries):
            endpoint = self.load_balancer.select_endpoint_for_model(
                model, tried=tried, api_type=api_type if api_type in ("decision", "images") else None)
            if not endpoint:
                declared = [ep for ep in self.load_balancer.endpoints
                            if model in _azure_models_for(ep, api_type)]
                if declared:
                    raise self.load_balancer.unavailable(declared)
                raise HTTPException(
                    status_code=404,
                    detail={"error": {"message": f"No endpoint available for model '{model}'"}},
                )

            # 编码放在取 lease 之前：lease 之后、try 之外的异常不会被结算。
            content, content_headers = (image_request.encode(endpoint.image_deployments[model])
                                        if image_request is not None else (None, {}))
            observe_route_budget('azure_openai', api_type, model, body, endpoint.name)
            attempt_lease = await self.load_balancer.on_request_start(endpoint)
            tried.add(endpoint.name)
            attempt_ended = False

            async def end_attempt(success: bool, is_client_error: bool = False, *, cancelled=False):
                nonlocal attempt_ended
                if attempt_ended:
                    return
                await self.load_balancer.on_request_end(
                    endpoint, success=success, is_client_error=is_client_error,
                    lease=attempt_lease, cancelled=cancelled
                )
                attempt_ended = True

            url = azure_request_url(endpoint, api_type, operation)
            label = {"responses": "Responses", "decision": "Decision", "images": "Images"}.get(api_type, "Chat")
            headers = await azure_auth_headers(endpoint)
            logger.info(f"[Azure {label}][{model}] -> {endpoint.name} (attempt {attempt + 1})")
            # 判定面的对外名与部署名可以不同（`MAI-Decision-1.1` -> `Decision-1.1`），
            # 上游只认部署名；用量与日志仍记对外名，与调用方看到的一致。
            upstream_body = ({**body, "model": endpoint.decision_deployments[model]}
                             if api_type == "decision" else body)
            if image_request is not None:
                headers = {**headers, **content_headers}

            try:
                if stream:
                    # StreamingResponse takes ownership of the active request lease.
                    return await self._stream_response(
                        endpoint, url, body, headers, model, api_type, start_time, attempt_lease=attempt_lease
                    )
                result = await self._normal_request(
                    endpoint, url, upstream_body, headers, model, api_type, start_time,
                    content=content,
                )
                success,neutral = _buffered_settlement(result)
                await end_attempt(success=success,is_client_error=neutral)
                return result
            except asyncio.CancelledError:
                cleanup_task = asyncio.create_task(
                    end_attempt(success=False, is_client_error=True, cancelled=True)
                )
                await asyncio.shield(cleanup_task)
                raise
            except _SemanticResponseError as exc:
                await end_attempt(success=False,is_client_error=exc.neutral)
                raise
            except httpx.HTTPStatusError as e:
                last_error = e
                self.global_stats.total_errors += 1
                status = e.response.status_code
                is_client_error = 400 <= status < 500 and status not in (401, 403, 429)
                await end_attempt(success=False, is_client_error=is_client_error)
                if _retry_rejected_response(e.response, attempt, max_retries):
                    logger.warning(f"{endpoint.name} returned {status}, retrying...")
                    await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                    continue
                try:
                    body_text = e.response.text
                except Exception:
                    body_text = ""
                upstream_ct = e.response.headers.get("content-type", "") if e.response is not None else ""
                upstream_hdrs = e.response.headers if e.response is not None else None
                error_body = _build_upstream_error_detail(
                    status, body_text, "Azure OpenAI", endpoint.name,
                    content_type=upstream_ct, upstream_headers=upstream_hdrs,
                )
                # P1.3: HTML 检测触发软熔断（Azure 侧）
                if error_body.get("error", {}).get("code") == "upstream_html_error":
                    ids = error_body["error"].get("upstream_ids") or {}
                    _note_upstream_html(self, endpoint, "Azure", api_type, status, upstream_ids=ids)
                _account_terminal_http_error(self,endpoint,model,start_time,api_type,e.response)
                raise HTTPException(status_code=status, detail=error_body,
                                    headers=_http_error_headers(e.response))
            except Exception as e:
                last_error = e
                self.global_stats.total_errors += 1
                logger.error(f"{endpoint.name} failed: {e}")
                await end_attempt(success=False,
                                  is_client_error=isinstance(e, httpx.PoolTimeout) or _graceful_shutdown_failure(e))
                if _may_replay_transport(e, attempt, max_retries):
                    await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                    continue
                break

        # 与 ClaudeProxy / CopilotProxy 的收尾对齐：从前这里丢掉 last_error，无条件抛
        # 固定文案的 502，把 503（未执行、可重放）与 502（执行不明）的区分也丢了。
        if _replay_safe_transport_failure(last_error):
            raise HTTPException(
                status_code=503,
                detail={"error": {
                    "code": "upstream_connect_failed",
                    "message": ("Could not establish a connection to any Azure OpenAI endpoint. "
                                "The request was not executed upstream."),
                    "failure_type": type(last_error).__name__ if last_error else "unknown",
                }})
        raise HTTPException(
            status_code=502,
            detail={"error": {
                "code": "upstream_request_failed",
                "message": ("Upstream request failed; execution may have occurred. "
                            "Not replayed after ambiguous failure."),
                "failure_type": type(last_error).__name__ if last_error else "unknown",
            }})

    async def _normal_request(self, endpoint, url, body, headers, model: str, api_type: str, start_time: float,
                              content: Optional[bytes] = None) -> JSONResponse:
        """非流式请求；request lease 由调用方 exactly-once 结算。`content` 是预编码请求体（images）。"""
        send = (self.client.post(url, content=content, headers=headers) if content is not None
                else self.client.post(url, json=body, headers=headers))
        response = await inference_call(send, 'azure_openai', api_type, model=model, endpoint=endpoint.name)
        response.raise_for_status()

        return _buffered_result(self,endpoint,response,model,api_type,start_time)

    async def _stream_response(self, endpoint, url, body, headers, model: str, api_type: str, start_time: float, attempt_lease=None) -> StreamingResponse:
        """流式请求 - 透传 SSE，支持流内重试"""

        proxy_self = self
        tried = {endpoint.name}
        max_retries = 3
        request_lease = {"endpoint": endpoint, "active": True,
                         "lease": attempt_lease if attempt_lease is not None else self.load_balancer.current_attempt(endpoint)}

        async def end_current_request(success: bool, is_client_error: bool = False, *, cancelled=False):
            if not request_lease["active"]:
                return
            current = request_lease["endpoint"]
            await proxy_self.load_balancer.on_request_end(
                current, success=success, is_client_error=is_client_error,
                lease=request_lease["lease"], cancelled=cancelled
            )
            request_lease["active"] = False

        async def start_current_request(current):
            if request_lease["active"]:
                raise RuntimeError("Azure stream request lease already active")
            rejection = _stream_capability_error('azure_openai', api_type, model, body, current.name)
            if rejection is not None:
                return rejection
            request_lease["endpoint"] = current
            tried.add(current.name)
            request_lease["lease"] = await proxy_self.load_balancer.on_request_start(current)
            request_lease["active"] = True

        async def release_abandoned_request():
            await end_current_request(success=False, is_client_error=True, cancelled=True)

        async def stream_generator():
            current_endpoint = endpoint
            current_url = url
            current_headers = headers
            sent_any_chunk = False
            HEARTBEAT = b": keep-alive\n\n"
            wire_output = _SSEWireOutput()

            for attempt in range(max_retries):
                response = None
                observation = None
                pump_task = None

                try:
                    req = proxy_self.client.build_request("POST", current_url, json=body, headers=current_headers)
                    async with aclosing(_await_with_heartbeat(
                        inference_call(proxy_self.client.send(req, stream=True), 'azure_openai', api_type, model=model, endpoint=current_endpoint.name, stream=True), HEARTBEAT
                    )) as pending_headers:
                        async for kind, payload in pending_headers:
                            if kind == "heartbeat":
                                yield wire_output.heartbeat(payload)
                            else:
                                response = payload

                    if response.status_code >= 400 or invalid_stream_type(response.headers.get('content-type','')):
                        error_body = await _bounded_error_body(response)
                        is_client_error = 400 <= response.status_code < 500 and response.status_code not in (401, 403, 429)
                        try:
                            error_text = error_body.decode("utf-8") if isinstance(error_body, bytes) else str(error_body)
                        except Exception:
                            error_text = ""
                        upstream_ct = response.headers.get("content-type", "")
                        upstream_detail = _build_upstream_error_detail(
                            response.status_code, error_text, "Azure OpenAI", current_endpoint.name,
                            content_type=upstream_ct, upstream_headers=response.headers,
                        )
                        is_client_error = is_client_error or _request_local_rejection(upstream_detail)
                        is_html = upstream_detail.get("error", {}).get("code") == "upstream_html_error"
                        # P1.3: HTML 检测触发软熔断（Azure stream 侧）
                        if is_html:
                            ids = upstream_detail["error"].get("upstream_ids") or {}
                            _note_upstream_html(proxy_self, current_endpoint, "Azure", api_type,
                                                response.status_code, upstream_ids=ids)
                        logger.error(
                            "Azure stream request rejected (%s)", response.status_code
                        )
                        await end_current_request(success=False, is_client_error=is_client_error)

                        if _retry_rejected_response(response, attempt, max_retries):
                            logger.warning(f"{current_endpoint.name} returned {response.status_code}, retrying stream...")
                            await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                            new_endpoint = proxy_self.load_balancer.select_endpoint_for_model(model, tried=tried)
                            if new_endpoint:
                                current_endpoint = new_endpoint
                                if api_type == "responses":
                                    current_url = azure_request_url(current_endpoint, "responses")
                                else:
                                    current_url = azure_request_url(current_endpoint, "chat")
                                current_headers = await azure_auth_headers(current_endpoint)
                                rejection = await start_current_request(current_endpoint)
                                if rejection is not None:
                                    yield rejection
                                    return
                                continue

                        _account_terminal_http_error(proxy_self,current_endpoint,model,start_time,api_type,response)
                        yield _sse_terminal_from_upstream_detail(api_type, upstream_detail)
                        return

                    def own_pump(task, owned_queue):
                        nonlocal pump_task, queue
                        pump_task, queue = task, owned_queue
                    queue = None
                    observation = _SSEObservation(api_type)
                    async with aclosing(_framed_sse(response, on_pump=own_pump)) as frames:
                        async for frame in frames:
                            if frame is None:
                                yield wire_output.heartbeat(HEARTBEAT)
                                continue
                            sent_any_chunk = True
                            observation.observe(frame)
                            if observation.terminal:
                                success = observation.outcome == "completed"
                                await end_current_request(success=success, is_client_error=observation.neutral or observation.outcome == "incomplete")
                                _record_observation_usage(proxy_self,current_endpoint,model,start_time,observation)
                                note_content_offered(observation.frame_has_content)
                                yield wire_output.frame(frame)
                                return
                            note_content_offered(observation.frame_has_content)
                            yield wire_output.frame(frame)
                    await end_current_request(success=False)
                    yield _sse_terminal_error(api_type, "upstream_truncated", "Upstream ended without a valid terminal; cause undetermined")
                    return

                except (_LocalStreamLimit, _LocalObserverError) as e:
                    note_local_terminal(e.code)
                    await end_current_request(success=False, is_client_error=True)
                    yield _sse_terminal_error(api_type, e.code, str(e))
                    return

                except (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout,
                        httpx.ConnectError, httpx.RemoteProtocolError,
                        httpx.ReadError, httpx.WriteError) as e:
                    note_exception(e)
                    note_exception(e)
                    error_detail = f"{type(e).__name__}: Upstream request could not complete; execution may have occurred."
                    logger.error(f"Azure stream network error on {current_endpoint.name}: {error_detail}")
                    await end_current_request(success=False)

                    # 已向客户端输出过 chunk 就不能再重放; 否则可以切端点重试
                    if response is None and not sent_any_chunk and _may_replay_transport(e, attempt, max_retries):
                        await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                        new_endpoint = proxy_self.load_balancer.select_endpoint_for_model(model, tried=tried)
                        if new_endpoint:
                            current_endpoint = new_endpoint
                            if api_type == "responses":
                                current_url = azure_request_url(current_endpoint, "responses")
                            else:
                                current_url = azure_request_url(current_endpoint, "chat")
                            current_headers = await azure_auth_headers(current_endpoint)
                            rejection = await start_current_request(current_endpoint)
                            if rejection is not None:
                                yield rejection
                                return
                            continue

                    yield _sse_terminal_error(api_type, "upstream_network_error", error_detail)
                    return

                except Exception as e:
                    note_exception(e)
                    error_detail = f"{type(e).__name__}: Upstream request could not complete; execution may have occurred."
                    logger.error(f"Azure stream error: {error_detail}")
                    await end_current_request(success=False, is_client_error=isinstance(e, httpx.PoolTimeout) or _graceful_shutdown_failure(e))
                    yield _sse_terminal_error(api_type, "upstream_error", error_detail)
                    return

                finally:
                    timing_end_stream()
                    note_stream_end(observation)
                    _record_observation_usage(proxy_self,current_endpoint,model,start_time,observation)
                    await _finish_cleanup(_close_stream_resources(pump_task, response))

        return _LifecycleStreamingResponse(
            _LifecycleAsyncIterator(stream_generator(), release_abandoned_request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            }
        )

    def get_stats(self) -> dict:
        gs = self.global_stats
        uptime = time.time() - gs.start_time
        return {
            "global": {
                "uptime_seconds": round(uptime, 1),
                "total_requests": gs.total_requests,
                "total_errors": gs.total_errors,
                "total_input_tokens": gs.total_input_tokens,
                "total_output_tokens": gs.total_output_tokens,
                "total_cache_creation_tokens": gs.total_cache_creation_tokens,
                "total_cache_read_tokens": gs.total_cache_read_tokens,
                "total_tokens": gs.total_input_tokens + gs.total_output_tokens,
                "avg_response_time_ms": round(gs.total_response_time / gs.successful_requests * 1000, 1) if gs.successful_requests > 0 else 0,
                "requests_per_minute": round(gs.total_requests / (uptime / 60), 2) if uptime > 0 else 0,
            },
            **self.load_balancer.get_stats(),
        }


# ==================== GitHub Copilot Proxy ====================

class _UnsupportedModelError(Exception):
    """Copilot 上游返回 model_not_found / unsupported_model 时抛出，触发 Azure fallback"""


class _LongLivedTokenInvalidError(Exception):
    """long-lived OAuth token 失效（GitHub 端 401），自愈链上层捕获"""


class _OpaqueStateRecovery:
    """一个客户端请求一份的 opaque-state 恢复预算 + 计数聚合。

    为什么要显式计数而不是靠「改写载荷是幂等的，所以天然最多重试一次」：
    ``_proxy`` 的外层 attempt 循环、401 auth repair、``_normal_request`` 的递归
    是三条**能叠加**的重试通道。幂等只保证「同一个 rung 不会连着触发两次」，
    不保证整条请求的上游调用次数有上界。这个对象在 ``_proxy`` 里创建一次、
    穿到流式与非流式两条路径，所以三条通道共用同一份预算。

    阶梯（rung 0 是发送前的主动剥离，不占预算）：
      rung 1  再剥一次 ``input[*].id``            —— 只在 rung 0 关掉 / 出现新 id 通道时有料
      rung 2  删 reasoning item 的 ``encrypted_content``
      走完    结构化 ``orphaned_conversation_state`` 错误，绝不静默当成成功
    """

    MAX_RUNGS = 2

    __slots__ = ("proxy", "api_type", "rungs_fired", "request_counted",
                 "pending_success", "exhausted_kind", "last_kind")

    def __init__(self, proxy: "CopilotProxy", api_type: str):
        self.proxy = proxy
        self.api_type = api_type
        self.rungs_fired = 0
        self.request_counted = False
        self.pending_success = False
        self.exhausted_kind: Optional[str] = None
        self.last_kind: Optional[str] = None

    # ---- 观测 ----

    def observe(self, kind: Optional[str]) -> Optional[str]:
        """记录**本次**上游响应的 opaque-state 分类结果，原样返回它。

        每个失败响应都必须调用一次，``kind=None`` 也要 —— ``last_kind`` 是
        「要不要把这次 401 喂给 auth repair」的判据，残留上一轮的判定会让恢复之后
        紧随的真 token 过期拿不到那次免费修复。
        """
        self.last_kind = kind
        if kind is None:
            return None
        self.proxy.opaque_state_rejections[kind] = (
            self.proxy.opaque_state_rejections.get(kind, 0) + 1)
        if not self.request_counted:
            # 唯一受影响的客户端请求数 —— 运维该读的口径。事件数会被阶梯放大。
            self.request_counted = True
            self.proxy.opaque_state_requests_total += 1
        return kind

    def note_rung_fired(self) -> None:
        self.rungs_fired += 1
        self.pending_success = True
        self.proxy._note_opaque_state_recovery("attempted")

    def note_succeeded(self) -> None:
        """只在**最终有效完成**后调用（流式终端事件 completed / 非流式真正返回）。

        上游接受了恢复后的请求不等于成功：流可能仍被截断，那由既有的
        ``stream_truncated_no_completion_*`` 指标衡量。
        """
        if self.pending_success:
            self.pending_success = False
            self.proxy._note_opaque_state_recovery("succeeded")

    def note_exhausted(self, kind: str) -> None:
        """阶梯彻底走完，本请求无从恢复。每个请求最多记一次。"""
        if self.exhausted_kind is None:
            self.exhausted_kind = kind
            self.pending_success = False
            self.proxy._note_opaque_state_recovery("exhausted")

    # ---- 载荷改写（返回 rung 名表示本轮有改写、可以重试；None = 没料了）----

    def try_next_rung(self, body: dict) -> Optional[str]:
        """依次尝试剩余的 rung，返回触发的 rung 名，没料可用时返回 None。"""
        if self.rungs_fired >= self.MAX_RUNGS:
            return None
        if CopilotProxy._strip_input_item_ids(body, self.api_type):
            self.note_rung_fired()
            return "strip_input_item_ids"
        if (LB_SETTINGS.copilot_opaque_state_recovery
                and CopilotProxy._drop_reasoning_encrypted_content(body, self.api_type)):
            self.note_rung_fired()
            return "drop_reasoning_encrypted_content"
        return None


# 上游响应头里对排查最有价值的一组字段。cf-ray / x-github-request-id / server
# 是找 GitHub Support 反馈时能立刻收窄搜索范围的字段，客户端里若能看到 cf-ray
# 就意味着请求走到了 Cloudflare edge 而非本地 LB 自己异常。
_UPSTREAM_DIAG_HEADERS = (
    "x-request-id",
    "x-github-request-id",
    "cf-ray",
    "server",
    "x-served-by",
    "x-cache",
)


def _extract_upstream_ids(headers) -> dict:
    """从 httpx.Response.headers（或任意 Mapping[str, str]）抽出诊断字段。

    出现 HTML 拦截、502、PoolTimeout 时把这几行塞进日志和 SSE error.message 尾部，
    运维/用户能立刻拿到 cf-ray / x-github-request-id 提交给 GitHub Support。
    """
    if not headers:
        return {}
    result: dict = {}
    try:
        for key in _UPSTREAM_DIAG_HEADERS:
            value = headers.get(key)
            if value:
                # 部分 CDN 会返回逗号分隔的多值，直接采用第一段即可
                result[key] = str(value)[:200]
    except Exception:  # noqa: BLE001 - headers 类型多样，防守式
        return result
    return result


def _format_upstream_ids_suffix(ids: dict) -> str:
    """把 upstream_ids dict 拼成 `cf-ray=abc x-request-id=def` 形式，供日志/error message 追加。"""
    if not ids:
        return ""
    return " ".join(f"{k}={v}" for k, v in ids.items())


def _build_upstream_error_detail(status, body_text, provider, endpoint_name, content_type=None,
                                 upstream_headers=None, lb_request_id=None):
    lb_request_id = telemetry_request_id() or safe_id(lb_request_id)
    detail = _build_legacy_upstream_error_detail(status,body_text,provider,endpoint_name,
                                                content_type,upstream_headers,lb_request_id)
    try:
        payload = json.loads(body_text)
    except (ValueError,TypeError):
        payload = None
    detail = enrich_error(detail,status=status,payload=payload,headers=upstream_headers,
                          request_id=lb_request_id or telemetry_request_id())
    note_failure(detail['error']['reason'], origin='upstream_http', status=status)
    return detail


def _build_legacy_upstream_error_detail(
    status: int,
    body_text: str,
    provider: str,
    endpoint_name: str,
    content_type: Optional[str] = None,
    upstream_headers=None,
    lb_request_id: Optional[str] = None,
) -> dict:
    """把上游错误响应规范化成 JSON detail，避免 HTML / 非 JSON 内容透传给客户端。

    - HTML 错误页（CDN "Connection Closed" / Cloudflare challenge 等）→ 替换为简洁说明
    - 上游已经是 JSON → 直接用
    - 文本/其他 → 截断后放 message

    ``content_type`` 优先于 body 前缀识别：只要 Content-Type 是 ``text/html*``，
    即使 body 有 BOM / whitespace 前缀也强制走 HTML 分支。这解决了 status=200 +
    Cloudflare "Just a moment" 挑战页会被 pump 原样透传给客户端 SSE 消费者的问题。

    ``upstream_headers`` 传入时，从中抽 cf-ray / x-github-request-id / server 等
    诊断字段挂到 ``error.upstream_ids``，同时也把它拼进 ``error.message`` 尾部，
    Codex 类不读 metadata 的客户端也能在错误面板上看到。
    """
    body_text = (body_text or "").strip()
    snippet = body_text[:300]
    body_lower = body_text.lstrip().lower()

    upstream_ids = _extract_upstream_ids(upstream_headers) if upstream_headers is not None else {}
    # Attach LB-side request_id so a diagnostic pipeline can cross-reference
    # LB access logs and upstream GitHub Support tickets by a single field
    # (message-suffix prefix `[req=...]` also carries it, but structured
    # `error.upstream_ids.lb_request_id` survives arbitrary client parsing).
    if lb_request_id:
        upstream_ids = dict(upstream_ids)  # avoid mutating the shared dict
        upstream_ids["lb_request_id"] = lb_request_id
    ids_suffix = _format_upstream_ids_suffix(upstream_ids)

    ct_is_html = False
    if content_type:
        try:
            ct_is_html = content_type.strip().lower().startswith("text/html")
        except Exception:
            ct_is_html = False

    is_html_body = (
        body_lower.startswith("<!doctype")
        or body_lower.startswith("<html")
        or "<body" in body_lower[:200]
    )

    # 1) HTML 错误页（CDN/网关），不要透传给客户端
    if ct_is_html or is_html_body:
        base_message = (
            f"{provider} upstream returned a non-JSON HTML error page (HTTP {status}). "
            f"This usually indicates a transient outage on the upstream service or its CDN/gateway. "
            f"Endpoint: '{endpoint_name}'. Consider retrying."
        )
        if ids_suffix:
            base_message = f"{base_message} [{ids_suffix}]"
        detail: dict = {
            "message": base_message,
            "type": "upstream_error",
            "code": "upstream_html_error",
            "upstream_status": status,
            "upstream_endpoint": endpoint_name,
        }
        if upstream_ids:
            detail["upstream_ids"] = upstream_ids
        return {"error": detail}

    # 2) 上游 JSON：直接采用（如果格式合理）
    if body_text:
        try:
            parsed = json.loads(body_text)
            if isinstance(parsed, dict):
                # 上游有 error 字段就直接用；同时附加上游元信息
                if "error" in parsed and isinstance(parsed["error"], dict):
                    parsed["error"].setdefault("upstream_status", status)
                    parsed["error"].setdefault("upstream_endpoint", endpoint_name)
                    if upstream_ids:
                        parsed["error"].setdefault("upstream_ids", upstream_ids)
                    return parsed
                fallback_msg = json.dumps(parsed)[:500]
                if ids_suffix:
                    fallback_msg = f"{fallback_msg} [{ids_suffix}]"
                inner: dict = {
                    "message": fallback_msg,
                    "upstream_status": status,
                    "upstream_endpoint": endpoint_name,
                }
                if upstream_ids:
                    inner["upstream_ids"] = upstream_ids
                return {"error": inner}
        except Exception:
            pass

    # 3) 纯文本 / 空 body
    text_msg = snippet or f"{provider} upstream returned HTTP {status} with no body"
    if ids_suffix:
        text_msg = f"{text_msg} [{ids_suffix}]"
    detail_text: dict = {
        "message": text_msg,
        "type": "upstream_error",
        "upstream_status": status,
        "upstream_endpoint": endpoint_name,
    }
    if upstream_ids:
        detail_text["upstream_ids"] = upstream_ids
    return {"error": detail_text}


# Payload of the Anthropic Messages request being served, per asyncio task.
# Read by `CopilotMessagesProxy._upstream_target` to decide the vision header.
_MESSAGES_BODY: contextvars.ContextVar = contextvars.ContextVar('lb_messages_body', default=None)


class CopilotMessagesProxy(ClaudeProxy):
    """GitHub Copilot as an Anthropic Messages upstream.

    Verified live on 2026-10-17: `POST {session_base_url}/v1/messages` on a
    business-seat account returns a standard Anthropic body, and `stream: true`
    returns standard Anthropic SSE (`message_start`, `content_block_start`,
    `content_block_delta` with `text_delta`). So every piece of `ClaudeProxy`
    applies — circuit breaker, usage accounting, stream semantics — and only
    the target differs.

    Three Copilot-specific facts live in `_upstream_target`:

    * the path is `/v1/messages`, **not** `/anthropic/v1/messages`
    * the credential is a short-lived session token that must be exchanged
      asynchronously and refreshed before expiry, so it is fetched per attempt
      rather than read off the endpoint
    * the editor headers are mandatory — without them GitHub answers 403
      «Please only use approved clients for Copilot»

    Claude availability depends on the account's SKU: the enterprise seat
    serves zero Claude models while the business seats each serve ten
    (2026-10-17). That is ordinary per-endpoint model gating, handled by
    `CopilotEndpoint.supports()`, not special-cased here.
    """

    def __init__(self, owner: "CopilotProxy"):
        super().__init__(owner.load_balancer, owner.api_key, provider='copilot')
        # Share the owner's client so pool limits, h2 settings and the
        # connection-retirement logic apply to this traffic too.
        self.client = owner.client
        self.owner = owner

    async def _upstream_target(self, endpoint, model=None) -> tuple:
        session = await self.owner.get_session_token(endpoint)
        base = (getattr(endpoint, 'session_base_url', None) or COPILOT_DEFAULT_BASE_URL).rstrip('/')
        headers = {
            "Authorization": f"Bearer {session}",
            "Content-Type": "application/json",
            "Editor-Version": COPILOT_HEADERS["Editor-Version"],
            "Editor-Plugin-Version": COPILOT_HEADERS["Editor-Plugin-Version"],
            "Copilot-Integration-Id": COPILOT_HEADERS["Copilot-Integration-Id"],
            "User-Agent": COPILOT_HEADERS["User-Agent"],
        }
        # Vision is gated by the single shared detector; a miss would send an
        # image-bearing request upstream without the header (see CLAUDE.md).
        if payload_has_image(_MESSAGES_BODY.get() or {}):
            headers["Copilot-Vision-Request"] = "true"
        return f"{base}/v1/messages", headers

    async def proxy_request(self, body: dict, stream: bool = False, request_id: Optional[str] = None):
        # `_upstream_target` needs the payload to decide the vision header, and
        # the base class does not pass it through. A ContextVar rather than an
        # attribute: one pool instance serves concurrent requests, and an
        # attribute would let two of them clobber each other's body — sending
        # the vision header derived from somebody else's payload.
        token = _MESSAGES_BODY.set(body)
        try:
            return await super().proxy_request(body, stream=stream, request_id=request_id)
        finally:
            _MESSAGES_BODY.reset(token)


class CopilotProxy:
    """代理 GitHub Copilot 的 /chat/completions 与 /responses 端点。

    与 AzureOpenAIProxy 的差别：
    - 鉴权：long-lived OAuth → short-lived session token（内存缓存 + 自动刷新）
    - URL：动态从 token 交换响应中读取（默认 https://api.githubcopilot.com）
    - 必须带一组模仿 VS Code Copilot Chat 扩展的请求头（COPILOT_HEADERS）
    """

    # httpx client pool limits 与 timeouts；集中定义以便 /stats 和 /metrics 暴露上限。
    POOL_MAX_CONNECTIONS = int(os.getenv("COPILOT_POOL_MAX_CONNECTIONS", "500"))
    POOL_MAX_KEEPALIVE = int(os.getenv("COPILOT_POOL_MAX_KEEPALIVE", "200"))
    # Idle keepalive lifetime affects reuse, not ownership of active responses.
    # Preserve the deployed default; pool wait alone cannot justify tuning it.
    POOL_KEEPALIVE_EXPIRY = float(os.getenv("COPILOT_POOL_KEEPALIVE_EXPIRY", "90"))
    # HTTP/2 默认启用（P2.6）：Copilot 的 `api.githubcopilot.com` 支持 h2，一条 TCP
    # 连接能承载上百条并发 stream，把"新建连接"这一步的压力几乎归零。requirements.txt
    # 已固定 `h2>=4.0.0` 依赖；旧镜像 / 手工装环境如缺 h2 会 ERROR 日志 + 自动 HTTP/1.1
    # 降级，不会 crash。运维显式关闭走 `COPILOT_HTTP2=false`。
    _http2_env = os.getenv("COPILOT_HTTP2", "true").strip().lower()
    HTTP2_REQUESTED = _http2_env in ("1", "true", "yes", "on")
    try:
        import h2 as _h2_pkg  # noqa: F401 - detection only
        _h2_version = getattr(_h2_pkg, "__version__", "unknown")
        H2_PACKAGE_AVAILABLE = True
    except ImportError:
        _h2_version = None
        H2_PACKAGE_AVAILABLE = False
    HTTP2_ENABLED = HTTP2_REQUESTED and H2_PACKAGE_AVAILABLE
    H2_PACKAGE_VERSION: Optional[str] = _h2_version
    del _http2_env, _h2_version
    try:
        del _h2_pkg
    except NameError:
        pass
    # read=None (the default) keeps parity with Databricks/Azure clients: a long
    # thinking phase from GHCP can legitimately go many minutes with no bytes, and
    # a global read timeout would kill it. Upstream stalls that never resolve are
    # still bounded by the connection_monitor_loop, downstream disconnect_checker,
    # and the client's own read deadline. Set COPILOT_POOL_READ_TIMEOUT=<seconds>
    # to force a finite cap only if you actively need one.
    _read_env = os.getenv("COPILOT_POOL_READ_TIMEOUT", "").strip().lower()
    POOL_READ_TIMEOUT: Optional[float] = (
        None if _read_env in ("", "none", "0", "-1") else float(_read_env)
    )
    del _read_env
    # 默认从 60s 下调到 20s：httpx `connect=10s`，池子等 20s 拿不到连接说明已经压
    # 力异常（要么本地池满、要么上游握手真挂），继续等只让用户端多等一倍。20s + 一
    # 次重试 (20s) ≈ 40s 出错，比之前 60s + 60s ≈ 120s+ 的体感好非常多；线上需要
    # 恢复旧行为设 `COPILOT_POOL_ACQUIRE_TIMEOUT=60` 即可。
    POOL_ACQUIRE_TIMEOUT = float(os.getenv("COPILOT_POOL_ACQUIRE_TIMEOUT", "20"))
    # Retire a pooled h2 connection once its outbound stream id reaches this,
    # so we rotate before GitHub's undocumented ceiling refuses us. 2026-10-17:
    # refusals began somewhere below stream 683 on a connection that had served
    # ~340 streams; 400 leaves a wide margin and still rotates rarely. Set 0 to
    # disable proactive rotation (reactive retirement on REFUSED_STREAM stays).
    H2_RETIRE_STREAM_ID = int(os.getenv("COPILOT_H2_RETIRE_STREAM_ID", "400"))
    # 上游 TCP 探针缓存：PoolTimeout 时 await 一次 DNS+TCP 探针到 Copilot
    # 上游，用来把"本地池满"和"上游握手挂"区分开。缓存 5s 以避免密集失败时探针风暴。
    UPSTREAM_PROBE_CACHE_TTL = float(os.getenv("COPILOT_UPSTREAM_PROBE_CACHE_TTL", "5"))
    UPSTREAM_PROBE_TIMEOUT = float(os.getenv("COPILOT_UPSTREAM_PROBE_TIMEOUT", "3"))

    def __init__(self, load_balancer: LoadBalancer, api_key: str):
        self.load_balancer = load_balancer  # 装载 CopilotEndpoint
        self.api_key = api_key
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=10.0,
                read=self.POOL_READ_TIMEOUT,
                write=60.0,
                pool=self.POOL_ACQUIRE_TIMEOUT,
            ),
            limits=httpx.Limits(
                max_connections=self.POOL_MAX_CONNECTIONS,
                max_keepalive_connections=self.POOL_MAX_KEEPALIVE,
                keepalive_expiry=self.POOL_KEEPALIVE_EXPIRY,
            ),
            http2=self.HTTP2_ENABLED,
            event_hooks={'response': [_guard_upstream_error_response]},
        )
        # 三种状态要区分，别让"我以为开了 h2 实际没开"这种坑再发生
        if self.HTTP2_ENABLED:
            logger.info(
                "[Copilot] HTTP/2 negotiation enabled (h2 pkg %s). "
                "Actual protocol depends on TLS ALPN — see stream_end log field `http_version`.",
                self.H2_PACKAGE_VERSION,
            )
        elif self.HTTP2_REQUESTED and not self.H2_PACKAGE_AVAILABLE:
            # 用户显式请求了 h2 但没装 h2 包——大声报错，别静默降级
            logger.error(
                "[Copilot] COPILOT_HTTP2=true but the `h2` package is NOT installed. "
                "Falling back to HTTP/1.1. Install with `pip install h2` (or add to "
                "requirements.txt) then restart to actually get HTTP/2."
            )
        else:
            logger.info(
                "[Copilot] HTTP/1.1 (h2 pkg %s). COPILOT_HTTP2=false or explicit opt-out — flip to true or omit to use HTTP/2.",
                "available" if self.H2_PACKAGE_AVAILABLE else "not installed",
            )
        # 最近一次成功握手谈成的协议版本。首个成功请求（warmup HEAD /models 或首个
        # 用户请求）把它填成 "HTTP/2" / "HTTP/1.1"。/stats + /metrics 把它 surface
        # 出来，运维用它判断"我以为 h2 开了 CDN 到底给不给"。
        self.last_negotiated_http_version: Optional[str] = None
        self.global_stats = GlobalStats()
        # Per-endpoint token-exchange lock，避免并发请求时重复刷新 session token
        self._token_locks: dict = {}
        # Streaming connection registry. It is diagnostic by default; the watchdog only
        # cancels connections that the downstream Request explicitly reports disconnected.
        self._stream_connections: dict[str, dict] = {}
        self._stream_overload_since: dict[str, float] = {}
        self.stream_disconnects_detected_total = 0
        self.stream_forced_releases_total = 0
        # Why each pooled h2 connection was taken out of service, by reason.
        # Keyed rather than a single counter so «the server refused us» and «we
        # rotated before it could» stay distinguishable in the metric.
        self.h2_connections_retired_total: dict[str, int] = {}
        # Streams that received upstream headers but produced no content within
        # COPILOT_STREAM_PREFIRST_CONTENT_WARN_SECONDS. Observation only: it makes
        # the ~120s upstream cancellation visible while still in progress instead
        # of only afterwards via RST_STREAM(CANCEL). At most one per stream.
        self.stream_prefirst_content_stall_total = 0
        self.pool_timeout_total = 0
        # Keep legacy metric keys for compatibility. Saturation records only an
        # observed full HTTPX pool; the deprecated upstream-stall counter remains
        # zero because a pool-acquisition timeout cannot identify a TCP/TLS cause.
        self.pool_timeout_saturated_total = 0
        self.pool_timeout_upstream_stall_total = 0
        # Streams where upstream `aiter_bytes` returned EOF without emitting the
        # terminal event we expected (`response.completed` for the Responses API,
        # `[DONE]` for chat/completions). This surfaces silent upstream truncation
        # that clients previously observed only as "stream closed before completion".
        self.stream_truncated_no_completion_total = 0
        # 流式重试预算被原地修复吃穿的次数。按 _stream_response 的循环不变量
        # （每个 continue 都要求 attempt < max_retries - 1）它**不可达**，所以这是
        # 一个「必须恒 0」的金丝雀：非 0 即不变量被破坏，客户端本会收到空流。
        # 用指标而不是只靠日志，是为了让告警能写 `> 0` 而不是 grep 日志。
        self.stream_retry_budget_exhausted_total = 0
        # Per-(model, api_type) breakdown of the same signal — lets scrapers tell
        # "Codex Responses is truncating" apart from "gpt-4o chat is truncating"
        # without adding another log-parsing rule.
        self.stream_truncated_no_completion_by_model: dict[tuple[str, str], int] = {}
        # httpx.ReadTimeout landing on the Copilot pump (independent from generic
        # network errors). With read=None this should stay at 0 — a rising value
        # indicates COPILOT_POOL_READ_TIMEOUT was explicitly capped and started
        # tripping on long thinking.
        self.stream_read_timeout_total = 0
        # Times the internal `queue.put` from the pump task had to wait for the
        # consumer to drain (queue.full at moment of put). Useful when tuning
        # `queue = asyncio.Queue(maxsize=64)` under sustained bursts.
        self.stream_pump_queue_full_events_total = 0
        # PoolTimeout 触发时对 Copilot 上游做的 DNS+TCP 探针结果缓存。用来把"本地
        # 池饱和"和"上游握手真慢"区分开，同时避免密集失败时的探针风暴。
        self._probe_lock = asyncio.Lock()
        self._last_probe_at: float = 0.0
        self._last_probe_result: Optional[dict] = None
        # 上游返回 HTML challenge / 错误页的累计次数。默认 4xx HTML 走 is_client_error
        # 路径不进 total_errors；用独立 counter 让 /metrics 看到 CDN 层拦截率的真实
        # 走势，同时供 alert 规则单独判断。
        self.upstream_html_events_total = 0
        # 按上游 HTTP 状态桶 (200/4xx/5xx/other) 拆分 HTML 事件计数，Grafana 里可以
        # 单独看 Cloudflare 挑战页（200-HTML）vs 上游服务错误（4xx/5xx-HTML）。
        # key = "200" | "4xx" | "5xx" | "other"
        self.upstream_html_events_by_status: Dict[str, int] = {}
        # 已经开始承载 opaque state 的请求（携带 previous_response_id 或
        # input[*].encrypted_content）不允许跨账户/跨 endpoint 重放：另一账户上没有
        # 对应 session 会直接 401（handoff §7.2 实证）。首次选定 endpoint 后，
        # 后续所有切换点都传 pinned=first_endpoint 给 _select_endpoint；被拒绝的
        # 切换按 reason 分类累加进这个 dict，供 /metrics 观测 pinning 生效频次。
        # reason 取值即 _STATEFUL_PIN_REASONS（与 _note_stateful_pin 的四个调用点
        # 一一对应；改动那些调用点时同步改常量，否则新 reason 拿不到零样本）。
        self.stateful_pinned_events: Dict[str, int] = {}
        # `input[*].id` 主动剥离的累计个数 / 请求数。默认开启（见
        # _strip_input_item_ids 的实测依据）；两个计数一起看能算出「客户端平均
        # 每请求回放多少个 connection-bound id」。
        self.input_item_ids_stripped_total = 0
        self.input_item_ids_stripped_requests_total = 0
        # 兜底路径：上游以「item id 不属于本 connection」拒绝的次数
        # （key = _ORPHANED_ITEM_ID_STAGES）。语义要点（2026-09-10 生产实证修正）：
        #   detected      每次这类拒绝 +1。**非 0 不代表还有别的 id 通道** —— 生产上
        #                 detected=12 而日志明写 "no input[*].id to strip"，因为拒绝
        #                 的其实是 encrypted_content 的归属，主动剥 id 防不住
        #   recovered     真剥到了 id 并重试 —— **这才是「还有别的 id 通道」的金丝雀**
        #   unrecoverable 恢复阶梯彻底走完仍失败（只在最终结局记一次）
        self.orphaned_item_id_events: Dict[str, int] = {}
        # 上游 401 按熔断归属分类的次数（key = _UPSTREAM_401_SCOPES）。见
        # _classify_upstream_failure：request-scoped 不计入 endpoint 健康度。
        self.upstream_401_events: Dict[str, int] = {}
        # opaque state 被上游拒绝的观测三件套（见 _OpaqueStateRecovery）：
        #   requests_total  受影响的**唯一客户端请求**数 —— 运维该读这个
        #   rejections      每次拒绝事件，按 kind 拆（key = _OPAQUE_STATE_KINDS）
        #   recovery        阶梯结局（key = _OPAQUE_STATE_RECOVERY_OUTCOMES）
        self.opaque_state_requests_total = 0
        self.opaque_state_rejections: Dict[str, int] = {}
        self.opaque_state_recovery: Dict[str, int] = {}
        # 会话亲和的结果分布（key = _SESSION_AFFINITY_OUTCOMES）。单账户下恒为
        # absent/无意义（只有一个合格端点时不走亲和分支），所以这三个数只在配了
        # 第二个账户之后才有解读价值。
        self.session_affinity_events: Dict[str, int] = {}

    def _record_truncation(self, model: str, api_type: str) -> None:
        """Bucket a silent-truncation event by (model, api_type) for Prometheus."""
        key = ((model or "unknown").lower(), api_type)
        self.stream_truncated_no_completion_by_model[key] = (
            self.stream_truncated_no_completion_by_model.get(key, 0) + 1
        )

    def verify_api_key(self, key: str) -> bool:
        # P3.2: empty key never matches, even if self.api_key was configured empty
        # (which can happen when auth.api_key is unset and only auth.api_keys is used).
        return bool(key) and key == self.api_key

    async def close(self):
        await self.client.aclose()

    def _register_stream(self, endpoint: CopilotEndpoint, release, disconnect_checker=None) -> str:
        connection_id = uuid.uuid4().hex
        now = time.monotonic()
        self._stream_connections[connection_id] = {
            "endpoint": endpoint.name,
            "task": asyncio.current_task(),
            "release": release,
            "disconnect_checker": disconnect_checker,
            "started_at": now,
            "last_upstream_activity_at": now,
            "disconnected_since": None,
            # Response headers and first decoded content are tracked separately:
            # "200 then silence" is a different condition from "no headers yet",
            # and only the former can hit the upstream pre-content timer.
            "headers_at": None,
            "content_at": None,
            "prefirst_stall_reported": False,
        }
        return connection_id

    def _touch_stream(self, connection_id: Optional[str]):
        if connection_id and connection_id in self._stream_connections:
            self._stream_connections[connection_id]["last_upstream_activity_at"] = time.monotonic()

    def _note_stream_headers(self, connection_id: Optional[str]):
        item = self._stream_connections.get(connection_id) if connection_id else None
        if item is not None and item["headers_at"] is None:
            item["headers_at"] = time.monotonic()

    def _note_stream_content(self, connection_id: Optional[str]):
        item = self._stream_connections.get(connection_id) if connection_id else None
        if item is not None and item["content_at"] is None:
            item["content_at"] = time.monotonic()

    def _note_prefirst_content_stall(self, connection_id: Optional[str], threshold) -> int:
        """Report a stream stalled after headers but before any content.

        Diagnostic only: never cancels the stream, retries, or moves a circuit.
        Reported at most once per stream so a long stall cannot flood the sink.
        Returns the number of signals emitted so callers can aggregate.
        """
        item = self._stream_connections.get(connection_id) if connection_id else None
        if item is None or not threshold or item.get("prefirst_stall_reported"):
            return 0
        # Tolerate entries without the tracking keys: a stream registered by an
        # older code path must degrade to "no signal", never to a monitor crash.
        if item.get("headers_at") is None or item.get("content_at") is not None:
            return 0
        waited = time.monotonic() - item["headers_at"]
        if waited < threshold:
            return 0
        item["prefirst_stall_reported"] = True
        self.stream_prefirst_content_stall_total = getattr(self, 'stream_prefirst_content_stall_total', 0) + 1
        logger.warning(
            "[Copilot] stream has produced no content %.1fs after upstream headers on %s",
            waited, item.get("endpoint"),
            extra={"kind": "copilot_stream_prefirst_content_stall",
                   "endpoint": item.get("endpoint"), "connection_id": connection_id,
                   "upstream_headers_received": True,
                   "seconds_since_headers": round(waited, 3),
                   "threshold_seconds": threshold},
        )
        return 1

    @property
    def messages_pool(self) -> "CopilotMessagesProxy":
        """This account pool viewed as an Anthropic Messages upstream.

        Built lazily and cached: it shares this proxy's load balancer and httpx
        client, so circuit state, pool limits and h2 connection retirement are
        the same objects — two views of one upstream, not two upstreams.
        """
        pool = getattr(self, '_messages_pool', None)
        if pool is None:
            pool = self._messages_pool = CopilotMessagesProxy(self)
        return pool

    def _retire_h2_connection(self, reason: str, *, min_stream_id=None) -> int:
        """Take pooled h2 connections out of service and record why.

        Returns how many were retired, so callers can tell «we rotated» from
        «there was nothing to rotate» instead of assuming.
        """
        counts = getattr(self, 'h2_connections_retired_total', None)
        if counts is None:
            # Several harnesses build this proxy via object.__new__ and set
            # attributes by hand; a new counter must not become a crash there.
            counts = self.h2_connections_retired_total = {}
        result = _retire_h2_connections(self.client, reason=reason, min_stream_id=min_stream_id)
        if result['error']:
            logger.warning(
                "[Copilot] h2 connection retirement could not inspect the pool (%s); "
                "see tests/test_h2_connection_lifecycle.py::PoolContractTests",
                result['error'],
            )
        if not result['retired']:
            return 0
        counts[reason] = counts.get(reason, 0) + 1
        logger.warning(
            "[Copilot] retired %d pooled HTTP/2 connection(s) (%s); in-flight streams drain, "
            "new streams open a fresh connection",
            result['retired'], reason,
            extra={"kind": "copilot_h2_connection_retired",
                   "retirement_reason": reason,
                   "retired_connections": result['retired'],
                   "h2_stream_id_watermark": result['stream_id_watermark']},
        )
        return result['retired']

    def _rotate_h2_connections(self, *, stalled: int = 0) -> int:
        """Periodic rotation: retire connections the evidence disqualifies.

        Two independent triggers, both cheap and both graceful:

        * a stream silent for the stall threshold after upstream headers. The
          stream is left alone — upstream cancelled it at 120.0s anyway — but a
          connection behaving like that should not receive new streams.
        * an outbound stream id past `H2_RETIRE_STREAM_ID`. GitHub's own ceiling
          is undocumented; production met it somewhere below 683. Rotating on
          our own schedule means never discovering it the hard way.
        """
        retired = 0
        if stalled:
            retired += self._retire_h2_connection('prefirst_content_stall')
        if self.H2_RETIRE_STREAM_ID:
            retired += self._retire_h2_connection('stream_id_cap',
                                                  min_stream_id=self.H2_RETIRE_STREAM_ID)
        return retired

    def _unregister_stream(self, connection_id: Optional[str]):
        if connection_id:
            self._stream_connections.pop(connection_id, None)

    def _httpx_pool_stats(self) -> dict:
        """Introspect the httpx AsyncClient's internal connection pool.

        Our per-endpoint `active_requests` counter tracks Python-side lifecycle
        (incremented before `client.send`, decremented after `end_current_request`),
        but httpx keeps sockets alive independently: a completed response's socket
        may sit in keepalive for up to `keepalive_expiry`, and a stream whose
        `finally: aclose()` was skipped stays "in use" from httpx's POV. So the
        two counters CAN diverge — this helper tries to read what httpx actually
        sees so we can tell "our accounting is out of sync" apart from "upstream
        actually stalled".

        Uses private attributes (`_transport._pool._connections`). Wrapped in
        try/except and every field returned as `None` on failure — introspection
        is diagnostic-only, never load-bearing.
        """
        stats: dict = {
            "total": None, "active": None, "idle": None, "closing": None,
            "requests_waiting": None, "error": None,
        }
        try:
            transport = getattr(self.client, "_transport", None)
            pool = getattr(transport, "_pool", None) if transport is not None else None
            if pool is None:
                stats["error"] = "no _transport._pool (httpx version mismatch?)"
                return stats
            connections = list(getattr(pool, "_connections", None) or [])
            stats["total"] = len(connections)
            active = 0
            idle = 0
            closing = 0
            for conn in connections:
                # httpcore.AsyncHTTPConnection exposes has_expired/is_available/is_idle
                # is_closed() and is_idle() are the more reliable predicates across
                # versions. Any AttributeError just leaves the count where it was.
                try:
                    if conn.is_closed():
                        closing += 1
                        continue
                    if conn.is_idle():
                        idle += 1
                    else:
                        active += 1
                except Exception:  # noqa: BLE001
                    active += 1
            stats["active"] = active
            stats["idle"] = idle
            stats["closing"] = closing
            # _requests includes assigned responses as well as queued waiters.
            # If this private diagnostic API changes, retain unknown (None).
            waiting = getattr(pool, "_requests", None)
            if waiting is not None:
                try:
                    stats["requests_waiting"] = sum(request.is_queued() for request in list(waiting))
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            stats["error"] = f"{type(e).__name__}: {e}"
        return stats

    async def _probe_upstream_connect(
        self, endpoint: Optional[CopilotEndpoint] = None,
    ) -> dict:
        """DNS+TCP probe to the Copilot upstream host. 5s TTL cache to dedupe.

        Awaited by diagnostics; DNS and TCP each have their own timeout.
        Reports ordinary network errors; cancellation still propagates.
        """
        now = time.monotonic()
        cache_ttl = self.UPSTREAM_PROBE_CACHE_TTL
        cached = self._last_probe_result
        if cached is not None and (now - self._last_probe_at) < cache_ttl:
            return {**cached, "cached": True}

        async with self._probe_lock:
            # Recheck under lock — someone else may have just probed.
            now = time.monotonic()
            cached = self._last_probe_result
            if cached is not None and (now - self._last_probe_at) < cache_ttl:
                return {**cached, "cached": True}

            host = "api.githubcopilot.com"
            port = 443
            try:
                base = (endpoint.session_base_url if endpoint else COPILOT_DEFAULT_BASE_URL)
                parsed = urlparse(base)
                if parsed.hostname:
                    host = parsed.hostname
                if parsed.port:
                    port = parsed.port
                elif parsed.scheme == "https":
                    port = 443
                elif parsed.scheme == "http":
                    port = 80
            except Exception:  # noqa: BLE001
                pass

            timeout = self.UPSTREAM_PROBE_TIMEOUT
            result: dict = {
                "host": host, "port": port, "dns_ms": None, "tcp_ms": None,
                "ok": False, "error": None, "resolved_ips": [], "cached": False,
                "timeout": timeout,
            }

            loop = asyncio.get_running_loop()
            t0 = time.monotonic()
            try:
                infos = await asyncio.wait_for(
                    loop.getaddrinfo(host, port, type=socket.SOCK_STREAM),
                    timeout=timeout,
                )
                result["dns_ms"] = int((time.monotonic() - t0) * 1000)
                result["resolved_ips"] = sorted({info[4][0] for info in infos})[:5]
            except asyncio.TimeoutError:
                result["error"] = f"dns_timeout>{timeout}s"
                self._last_probe_at = now
                self._last_probe_result = result
                return result
            except Exception as e:  # noqa: BLE001
                result["error"] = f"dns_error: {type(e).__name__}: {e}"
                self._last_probe_at = now
                self._last_probe_result = result
                return result

            ip = result["resolved_ips"][0] if result["resolved_ips"] else host
            t1 = time.monotonic()
            writer = None
            try:
                _, writer = await asyncio.wait_for(
                    asyncio.open_connection(ip, port), timeout=timeout,
                )
                result["tcp_ms"] = int((time.monotonic() - t1) * 1000)
                result["ok"] = True
            except asyncio.TimeoutError:
                result["error"] = f"tcp_timeout>{timeout}s (target {ip}:{port})"
            except Exception as e:  # noqa: BLE001
                result["error"] = f"tcp_error: {type(e).__name__}: {e} (target {ip}:{port})"
            finally:
                if writer is not None:
                    try:
                        writer.close()
                        await writer.wait_closed()
                    except Exception:  # noqa: BLE001
                        pass

            self._last_probe_at = now
            self._last_probe_result = result
            return result

    def _format_probe(self, probe: Optional[dict]) -> str:
        """Compact string representation for log lines / SSE hints."""
        if not probe:
            return "probe=skipped"
        parts = [f"probe.ok={probe.get('ok')}"]
        if probe.get("dns_ms") is not None:
            parts.append(f"dns_ms={probe['dns_ms']}")
        if probe.get("tcp_ms") is not None:
            parts.append(f"tcp_ms={probe['tcp_ms']}")
        if probe.get("resolved_ips"):
            parts.append("ips=" + ",".join(probe["resolved_ips"][:3]))
        if probe.get("error"):
            parts.append(f"probe.error={probe['error']}")
        if probe.get("cached"):
            parts.append("probe.cached=true")
        return " ".join(parts)

    async def _describe_pool_timeout(
        self,
        endpoint_name: str,
        exc: httpx.PoolTimeout,
        *,
        endpoint: Optional[CopilotEndpoint] = None,
        request_id: Optional[str] = None,
        attempt: Optional[int] = None,
        api_type: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[str, str, dict]:
        """Return (log_message, sse_error_message, structured_fields).

        PoolTimeout means waiting for pool assignment, not TCP/TLS connection
        establishment. Business leases do not measure HTTPX occupancy; even a
        full-pool snapshot after the timeout cannot establish its root cause.
        The existing awaited DNS/TCP probe is supplementary, not causal evidence.
        """
        total_active = sum(ep.active_requests for ep in self.load_balancer.endpoints)
        exc_repr = str(exc) or "no message from httpcore (empty)"
        httpx_pool = self._httpx_pool_stats()
        probe = await self._probe_upstream_connect(endpoint)

        per_endpoint = {
            ep.name: {
                "active_requests": ep.active_requests,
                "circuit_open": ep.circuit_open,
                **self.load_balancer.resilience_stats(ep),
                "total_errors": ep.total_errors,
            }
            for ep in self.load_balancer.endpoints
        }
        fields = {
            "endpoint": endpoint_name,
            "request_id": request_id,
            "attempt": attempt,
            "api_type": api_type,
            "model": model,
            "acquire_timeout_s": self.POOL_ACQUIRE_TIMEOUT,
            "lb_pool_active": total_active,
            "lb_pool_max": self.POOL_MAX_CONNECTIONS,
            "keepalive_max": self.POOL_MAX_KEEPALIVE,
            "stream_registry_size": len(self._stream_connections),
            "httpx_pool": httpx_pool,
            "per_endpoint": per_endpoint,
            "upstream_probe": probe,
            "exc": exc_repr,
        }

        state = (
            f"lb_active={total_active}/{self.POOL_MAX_CONNECTIONS} "
            f"httpx_active={httpx_pool.get('active')}/"
            f"idle={httpx_pool.get('idle')}/total={httpx_pool.get('total')} "
            f"waiting={httpx_pool.get('requests_waiting')} "
            f"streams={len(self._stream_connections)}"
        )
        probe_str = self._format_probe(probe)

        observed_full = (httpx_pool.get("active") or 0) >= self.POOL_MAX_CONNECTIONS
        if observed_full:
            self.pool_timeout_saturated_total += 1
        fields["classification"] = "pool_acquire_timeout"
        fields["httpx_pool_observed_full"] = observed_full
        log_msg = (
            f"[Copilot] pool acquisition timed out for {endpoint_name} after "
            f"{self.POOL_ACQUIRE_TIMEOUT}s ({state} | {probe_str}); "
            f"TCP/TLS cause undetermined: {exc_repr}"
        )
        sse_msg = (
            f"Copilot connection pool acquisition timed out for {endpoint_name} "
            f"(configured wait {self.POOL_ACQUIRE_TIMEOUT}s); "
            f"this does not establish a TCP/TLS failure; {probe_str}"
        )
        return log_msg, sse_msg, fields

    def get_stream_connection_stats(self) -> dict:
        now = time.monotonic()
        entries = list(self._stream_connections.values())
        return {
            "active": len(entries),
            "oldest_seconds": max((now - item["started_at"] for item in entries), default=0.0),
            "max_upstream_idle_seconds": max(
                (now - item["last_upstream_activity_at"] for item in entries), default=0.0
            ),
            "overloaded_endpoints": len(self._stream_overload_since),
            "disconnects_detected_total": self.stream_disconnects_detected_total,
            "forced_releases_total": self.stream_forced_releases_total,
        }

    async def connection_monitor_loop(
        self,
        interval: float = COPILOT_STREAM_MONITOR_INTERVAL,
        high_watermark: int = COPILOT_STREAM_HIGH_WATERMARK,
        overload_grace: float = COPILOT_STREAM_OVERLOAD_GRACE,
        disconnect_grace: float = COPILOT_STREAM_DISCONNECT_GRACE,
    ):
        """Observe Copilot streams and reclaim only confirmed downstream disconnects.

        Long-running or upstream-idle streams remain valid indefinitely. Cleanup is armed
        only while aggregate Copilot active requests stay above the shared-pool high watermark
        for the grace
        period, and only after Request.is_disconnected() remains true for another grace.
        """
        logger.info(
            "[Copilot] connection monitor started: interval=%ss high_watermark=%s "
            "overload_grace=%ss disconnect_grace=%ss",
            interval, high_watermark, overload_grace, disconnect_grace,
        )
        try:
            while True:
                # P2.5 self-heal：把整轮 iteration 包在 try/except 里，未预期异常时
                # log + backoff interval 秒后继续，不让 monitor task 静默退出（否则
                # stream reclaim 兜底就没了）。CancelledError 仍走外层 except 正常终止。
                try:
                    await asyncio.sleep(interval)
                    now = time.monotonic()
                    # All Copilot endpoints share one AsyncClient pool, so gate on the
                    # aggregate active count rather than any individual endpoint.
                    total_active = sum(ep.active_requests for ep in self.load_balancer.endpoints)
                    if total_active >= high_watermark:
                        self._stream_overload_since.setdefault("shared_pool", now)
                    else:
                        self._stream_overload_since.pop("shared_pool", None)

                    stall_threshold = LB_SETTINGS.copilot_stream_prefirst_content_warn_seconds
                    stalled_this_tick = 0
                    for connection_id, item in list(self._stream_connections.items()):
                        # Pure observation, evaluated regardless of pool pressure: a
                        # stream silent after headers is interesting on an idle pod too.
                        stalled_this_tick += self._note_prefirst_content_stall(connection_id, stall_threshold)
                        overload_since = self._stream_overload_since.get("shared_pool")
                        if overload_since is None or now - overload_since < overload_grace:
                            item["disconnected_since"] = None
                            continue

                        task = item.get("task")
                        owner_abandoned = task is None or task.done() or task.cancelled()
                        checker = item.get("disconnect_checker")
                        disconnected = owner_abandoned
                        if not disconnected and checker is not None:
                            try:
                                disconnected = await checker()
                            except Exception as exc:
                                logger.warning("[Copilot] disconnect check failed for %s: %s", connection_id, exc)
                                continue

                        if not disconnected:
                            item["disconnected_since"] = None
                            continue
                        if item["disconnected_since"] is None:
                            item["disconnected_since"] = now
                            self.stream_disconnects_detected_total += 1
                            continue
                        if now - item["disconnected_since"] < disconnect_grace:
                            continue

                        logger.warning(
                            "[Copilot] force-releasing disconnected stream %s endpoint=%s age=%.1fs",
                            connection_id, item["endpoint"], now - item["started_at"],
                        )
                        self.stream_forced_releases_total += 1
                        if task is not None and not task.done():
                            task.cancel()
                        await item["release"]()

                    # Connection hygiene, once per tick rather than per stream:
                    # a stalled stream and an ageing stream id are both reasons
                    # to stop putting NEW streams on that connection. Graceful,
                    # so anything still streaming on it is untouched.
                    self._rotate_h2_connections(stalled=stalled_this_tick)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(
                        "[Copilot] connection_monitor_loop iteration error, backing off %ss: %s: %s",
                        interval, type(e).__name__, e,
                        extra={"kind": "copilot_connection_monitor_error", "error_type": type(e).__name__},
                    )
                    try:
                        await asyncio.sleep(interval)
                    except asyncio.CancelledError:
                        raise
        except asyncio.CancelledError:
            pass
        finally:
            self._stream_overload_since.clear()
            logger.info("[Copilot] connection monitor stopped")

    # ---- Token 管理 ----

    # Control-plane GETs must never wait behind long-lived inference streams.
    # A fresh single-connection client per attempt also discards broken transports
    # without adding a persistent pool to shutdown or /admin/copilot/reset-pool.
    TOKEN_EXCHANGE_TIMEOUT = 10.0
    TOKEN_EXCHANGE_MAX_ATTEMPTS = 3
    TOKEN_EXCHANGE_RETRY_BACKOFF = 0.2
    _TOKEN_EXCHANGE_TRANSIENT_ERRORS = (
        httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout,
        httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError,
    )

    def _get_token_lock(self, endpoint: CopilotEndpoint) -> asyncio.Lock:
        lock = self._token_locks.get(endpoint.name)
        if lock is None:
            lock = asyncio.Lock()
            self._token_locks[endpoint.name] = lock
        return lock

    async def _exchange_token(self, endpoint: CopilotEndpoint) -> str:
        """隔离池交换 token；仅瞬时网络错误短退避重试，401 留给调用方 reload。"""
        headers = {
            "Authorization": f"Bearer {endpoint.github_token}",
            "Accept": "application/json",
            "User-Agent": COPILOT_HEADERS["User-Agent"],
            "Editor-Version": COPILOT_HEADERS["Editor-Version"],
            "Editor-Plugin-Version": COPILOT_HEADERS["Editor-Plugin-Version"],
        }
        for attempt in range(1, self.TOKEN_EXCHANGE_MAX_ATTEMPTS + 1):
            try:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(self.TOKEN_EXCHANGE_TIMEOUT),
                    limits=httpx.Limits(max_connections=1, max_keepalive_connections=0),
                ) as token_client:
                    # Buffered GET: response body is read before the client closes.
                    resp = await token_client.get(COPILOT_TOKEN_URL, headers=headers)
                break
            except Exception as e:
                # Preserve per-call failure accounting, including recovered attempts.
                # CancelledError propagates without retries or failure/circuit metrics.
                endpoint.token_refresh_failed_total += 1
                retry = (
                    isinstance(e, self._TOKEN_EXCHANGE_TRANSIENT_ERRORS)
                    and attempt < self.TOKEN_EXCHANGE_MAX_ATTEMPTS
                )
                # Exception text may be empty or contain sensitive request details;
                # log type + bounded attempt context, never headers/body/token values.
                logger.log(
                    logging.WARNING if retry else logging.ERROR,
                    "[Copilot] token exchange network error for %s: %s "
                    "(attempt %s/%s, retry=%s)",
                    endpoint.name, type(e).__name__, attempt,
                    self.TOKEN_EXCHANGE_MAX_ATTEMPTS, retry,
                    extra={
                        "kind": "copilot_token_exchange_error",
                        "endpoint": endpoint.name,
                        "error_type": type(e).__name__,
                        "attempt": attempt,
                        "max_attempts": self.TOKEN_EXCHANGE_MAX_ATTEMPTS,
                        "retry": retry,
                    },
                )
                if not retry:
                    raise
                await asyncio.sleep(self.TOKEN_EXCHANGE_RETRY_BACKOFF * 2 ** (attempt - 1))

        if resp.status_code == 401:
            endpoint.token_refresh_failed_total += 1
            raise _LongLivedTokenInvalidError(f"401 from token exchange for '{endpoint.name}'")
        if resp.status_code >= 400:
            endpoint.token_refresh_failed_total += 1
            resp.raise_for_status()

        data = resp.json()
        now = int(time.time())
        endpoint.session_token = data["token"]
        endpoint.session_token_expires_at = int(data["expires_at"])
        base = (data.get("endpoints") or {}).get("api") or COPILOT_DEFAULT_BASE_URL
        endpoint.session_base_url = base.rstrip("/")
        endpoint.last_token_refresh_at = now
        endpoint.token_refresh_total += 1
        endpoint.auth_unhealthy = False
        # Successful credential exchange does not prove inference recovery.
        expires_in = endpoint.session_token_expires_at - now
        logger.info(f"[Copilot] session token cached for {endpoint.name}: base={endpoint.session_base_url}, expires in {expires_in}s")
        return endpoint.session_token

    @observed_phase('auth_prepare')
    async def get_session_token(self, endpoint: CopilotEndpoint, force: bool = False) -> str:
        """获取 short-lived Copilot session token。带自愈链：

        - 内存缓存 + 过期前 60 s 自动重新交换
        - 401 → 触发 reload_github_token() 从源重读 long-lived token → 再交换一次
        - 持续失败 → 该 endpoint 进熔断池，readiness probe 反映状态
        """
        async with self._get_token_lock(endpoint):
            now = int(time.time())
            if not force and endpoint.session_token and endpoint.session_token_expires_at - 60 > now:
                return endpoint.session_token

            try:
                return await self._exchange_token(endpoint)
            except _LongLivedTokenInvalidError as first_err:
                # 自愈：尝试从源重读 long-lived token（K8s Secret rotation 场景）
                if reload_github_token(endpoint):
                    logger.warning(f"[Copilot] long-lived token 401 for '{endpoint.name}', reloaded from source and retrying")
                    try:
                        return await self._exchange_token(endpoint)
                    except _LongLivedTokenInvalidError:
                        pass  # 重读后还是 401 → 进熔断
                # 重读失败或源里就是失效 token → 熔断
                self._mark_endpoint_unhealthy(endpoint, "long-lived OAuth token invalid (re-login required)")
                raise HTTPException(
                    status_code=401,
                    detail={"error": {"message":
                        f"GitHub long-lived token for endpoint '{endpoint.name}' is invalid. "
                        f"Update K8s secret with a fresh token (python main.py --copilot-login --endpoint {endpoint.name})."}},
                ) from first_err

    def _mark_endpoint_unhealthy(self, endpoint: CopilotEndpoint, reason: str):
        endpoint.auth_unhealthy = True
        self.load_balancer._open(endpoint, reason='authentication')
        endpoint.last_error_time = time.time()
        endpoint.total_errors += 1
        logger.error(f"[Copilot] endpoint '{endpoint.name}' marked unhealthy: {reason}")

    async def warmup(self):
        """启动时为所有 endpoint 预热 session token + TCP/TLS keepalive slot。

        - session token 预热：暴露无效 token 为日志而不是首请求 500
        - TCP 预热：对每个 endpoint 的 `session_base_url` 做一次极轻量 GET，触发
          httpx 建立一条可复用的 TCP+TLS 连接；不保证首请求一定复用，
          也不修复 active response 泄漏。探针失败不影响服务启动。
        """
        for ep in self.load_balancer.endpoints:
            try:
                await self.get_session_token(ep)
            except Exception as e:
                logger.warning(f"[Copilot] warmup failed for {ep.name}: {type(e).__name__}. Endpoint will retry on first request.")
                continue
            # 用 HEAD /models 预热 TCP+TLS。上游对 HEAD 常常直接 200/404 都行——
            # 我们只关心一条连接进入 keepalive 池，不 care 状态码。顺便：
            # response.http_version 会告诉我们上游 ALPN 到底谈成了 HTTP/2 还是
            # HTTP/1.1，是判断"h2 客户端 opt-in 但 CDN 没给"的唯一权威信号。
            try:
                url = f"{ep.session_base_url}/models"
                headers = await self._build_headers(ep, has_image=False)
                warm_resp = await self.client.head(url, headers=headers, timeout=5.0)
                negotiated = warm_resp.http_version  # e.g. "HTTP/1.1" or "HTTP/2"
                self.last_negotiated_http_version = negotiated
                if self.HTTP2_ENABLED and negotiated != "HTTP/2":
                    logger.warning(
                        "[Copilot] connection warmup for %s: status=%s but ALPN "
                        "negotiated %s despite http2=True. Upstream/CDN did NOT accept "
                        "HTTP/2; you're getting HTTP/1.1 behavior even with h2 pkg loaded.",
                        ep.name, warm_resp.status_code, negotiated,
                    )
                else:
                    logger.info(
                        "[Copilot] connection warmup for %s: status=%s protocol=%s "
                        "(TCP+TLS pre-established)",
                        ep.name, warm_resp.status_code, negotiated,
                    )
            except Exception as e:  # noqa: BLE001
                logger.info(
                    "[Copilot] connection warmup skipped for %s: %s. First real "
                    "request will pay the connect+handshake cost.",
                    ep.name, e,
                )

    async def background_refresh_loop(self, interval: int = 300, threshold: int = 600):
        """后台主动刷新 task：每 interval 秒扫一遍，session token 剩 ≤ threshold 秒就主动刷新。

        默认 5 min 扫描，10 min 阈值（30min token 在 ~20min 时被主动刷一次）。
        即使无外部请求也保持 token 新鲜，避免冷门服务在请求来时才发现 token 已死。

        P2.5: 兜底外层 try/except 包每轮迭代——单轮抛出未预期异常时 log + backoff 5s
        继续下一轮，而不是 task 静默退出。CancelledError 依旧正常向上传播。
        """
        logger.info(f"[Copilot] background refresh started: interval={interval}s, threshold={threshold}s")
        while True:
            try:
                await asyncio.sleep(interval)
                for ep in list(self.load_balancer.endpoints):
                    try:
                        now = int(time.time())
                        remaining = ep.session_token_expires_at - now
                        if remaining <= threshold or not ep.session_token:
                            logger.info(f"[Copilot] background refresh: '{ep.name}' remaining={remaining}s, refreshing")
                            await self.get_session_token(ep, force=True)
                    except HTTPException as e:
                        logger.warning(f"[Copilot] background refresh failed for {ep.name}: {e.detail}")
                    except Exception as e:
                        logger.warning(f"[Copilot] background refresh failed for {ep.name}: {type(e).__name__}: {e}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                # P2.5 self-heal: 无论内部 per-endpoint 兜底还是 asyncio.sleep 自身
                # 抛出的意外异常，都不让整个 task 退出。
                logger.error(
                    "[Copilot] background_refresh_loop unexpected error, backing off 5s: %s: %s",
                    type(e).__name__, e,
                    extra={"kind": "copilot_background_refresh_error", "error_type": type(e).__name__},
                )
                try:
                    await asyncio.sleep(5)
                except asyncio.CancelledError:
                    break
        logger.info("[Copilot] background refresh stopped")

    def is_any_endpoint_healthy(self) -> bool:
        """Valid cached auth plus CLOSED/recovery-eligible state; no synthetic probe."""
        now = int(time.time())
        for ep in self.load_balancer.endpoints:
            if not self.load_balancer.is_available(ep, readiness=True) or ep.auth_unhealthy:
                continue
            if ep.session_token and ep.session_token_expires_at > now:
                return True
        return False

    # ---- Endpoint 选择 ----

    def _select_endpoint(self, model: str, api_type: Optional[str] = None,
                          *, pinned: Optional[CopilotEndpoint] = None,
                          session_key: Optional[str] = None, tried=None, body=None) -> Optional[CopilotEndpoint]:
        """从可用端点中筛选支持指定模型的端点。空 models = 通配。

        ``api_type``（e390237 引入）：按上游 API 类型过滤——账户可能只启用
        Chat 或只启用 Responses，`ep.supports(model, api_type)` 内部处理。

        HTML 软熔断：`ep.html_soft_cooldown_until` 未到期的端点会被优先跳过；
        只有当所有匹配端点都在冷却窗口内时才退回到"最小活跃"的那个（保可用性），
        此时下一次请求即便再次踩 HTML 也会由 `_apply_html_cooldown` 刷新窗口。

        ``pinned``：当调用方（`_proxy` / `_stream_response`）已经在同一次业务
        请求内选中过某个 endpoint，并且请求携带 opaque state 时传入这个参数。
        仅当该 endpoint 仍在可用集合内（未熔断，且 api_type 匹配）时返回它；
        否则返回 None（不允许切换）。HTML 软熔断对 pinned 无效——handoff §7.2
        揭示的 401 风险高于让同一 endpoint 再踩一次 CDN 挑战页的代价，等 30s
        冷却或跨请求才会由外层重路由。
        """
        available = self.load_balancer.get_available_endpoints(model=model, api_type=api_type, payload=body)
        matched = [ep for ep in available if ep.supports(model, api_type)]
        if not matched:
            return None
        if pinned is not None:
            # 只要 pinned 仍在可用集合里就返回它，忽略 HTML cooldown。若 pinned
            # 已被硬熔断（不在 available）就返 None，让调用方 fail-fast。
            return pinned if pinned in matched else None
        now = time.time()
        fresh = [ep for ep in matched if ep.html_soft_cooldown_until <= now]
        pool = fresh if fresh else matched  # 全部冷却时降级到"最小活跃"选一个而不是拒绝
        if len(pool) == 1:
            return self.load_balancer._prefer_untried(pool, tried)[0]

        # 会话亲和：同一会话的每一轮都落到同一个账户，否则跨账户回放 opaque state
        # 必然 401（实测 24/24）。哈希打在**配置态的合格集合**上而不是 pool 上 ——
        # pool 会随熔断/冷却变化，拿它做模会让某个端点一掉线就把**所有**会话重新
        # 洗牌；打在配置集合上只影响原本映射到那个端点的会话。
        # 亲和目标不可用时不硬等，落回下面的常规策略（阶梯能救回跨账户回放）。
        if session_key and LB_SETTINGS.copilot_session_affinity:
            eligible = [ep for ep in self.load_balancer.endpoints
                        if ep.supports(model, api_type)]
            if len(eligible) > 1:
                preferred = eligible[self._affinity_index(session_key, len(eligible))]
                if preferred in pool:
                    self._note_session_affinity("hit")
                    return preferred
                self._note_session_affinity("unavailable")

        pool = self.load_balancer._prefer_untried(pool, tried)
        strategy = self.load_balancer.strategy
        if strategy == "least_requests":
            min_active = min(ep.active_requests / ep.weight for ep in pool)
            candidates = [ep for ep in pool if ep.active_requests / ep.weight == min_active]
            if len(candidates) == 1:
                return candidates[0]
            min_total = min(ep.total_requests / ep.weight for ep in candidates)
            finalists = [ep for ep in candidates if ep.total_requests / ep.weight == min_total]
            return random.choice(finalists)
        elif strategy == "round_robin":
            total_weight = sum(ep.weight for ep in pool)
            idx = self.load_balancer._rr_index % total_weight
            self.load_balancer._rr_index += 1
            cumulative = 0
            for ep in pool:
                cumulative += ep.weight
                if idx < cumulative:
                    return ep
            return pool[-1]
        else:
            weights = [ep.weight for ep in pool]
            return random.choices(pool, weights=weights, k=1)[0]

    def _apply_html_cooldown(self, endpoint: CopilotEndpoint, api_type: str, status: int,
                              upstream_ids: Optional[dict] = None) -> None:
        """Thin wrapper：Copilot 侧沿用旧签名，实际逻辑委托给 module-level 助手。"""
        _note_upstream_html(self, endpoint, "copilot", api_type, status, upstream_ids)

    def can_handle(self, model: str, api_type: Optional[str] = None) -> bool:
        """是否有任何健康端点可服务该模型（路由层用来决定是否优先 Copilot）"""
        return any(ep.supports(model, api_type) and self.load_balancer.is_available(ep, model=model, api_type=api_type)
                   for ep in self.load_balancer.endpoints)

    def supports_model(self, model: str, api_type: Optional[str] = None) -> bool:
        """Configured eligibility, independent of temporary admission state."""
        return any(ep.supports(model, api_type) for ep in self.load_balancer.endpoints)

    # ---- 用量记录（与 AzureOpenAIProxy._record_usage 对称）----

    def _record_usage(self, endpoint: CopilotEndpoint, model: str, input_tokens: int, output_tokens: int, elapsed: float,
                      cache_creation_tokens: int = 0, cache_read_tokens: int = 0,
                      api_type: str = "chat", *, generation_outcome="completed", usage_fields=None,
                      image_tokens=None):
        # Prometheus histogram（提供 p50/p95/p99 分位数观测）
        if generation_outcome == "completed":
            LATENCY_HISTOGRAM.observe("copilot", api_type, elapsed, tenant=_CURRENT_TENANT.get())
        endpoint.total_input_tokens += input_tokens
        endpoint.total_output_tokens += output_tokens
        endpoint.total_cache_creation_tokens += cache_creation_tokens
        endpoint.total_cache_read_tokens += cache_read_tokens
        endpoint.total_response_time += elapsed
        endpoint.successful_requests += int(generation_outcome == "completed")
        if model not in endpoint.model_stats:
            endpoint.model_stats[model] = {"input_tokens": 0, "output_tokens": 0, "cache_creation_tokens": 0, "cache_read_tokens": 0, "requests": 0}
        endpoint.model_stats[model]["input_tokens"] += input_tokens
        endpoint.model_stats[model]["output_tokens"] += output_tokens
        endpoint.model_stats[model]["cache_creation_tokens"] += cache_creation_tokens
        endpoint.model_stats[model]["cache_read_tokens"] += cache_read_tokens
        endpoint.model_stats[model]["requests"] += 1
        self.global_stats.total_input_tokens += input_tokens
        self.global_stats.total_output_tokens += output_tokens
        self.global_stats.total_cache_creation_tokens += cache_creation_tokens
        self.global_stats.total_cache_read_tokens += cache_read_tokens
        self.global_stats.total_response_time += elapsed
        self.global_stats.successful_requests += int(generation_outcome == "completed")
        self.global_stats.total_requests += 1
        record_copilot_estimate(endpoint.model_stats[model],model,input_tokens,output_tokens,
                                cache_creation_tokens,cache_read_tokens,usage_fields,image_tokens)
        if usage_store and (usage_fields is None or usage_fields):
            usage_store.record(model, input_tokens, output_tokens,
                               cache_creation_tokens, cache_read_tokens,
                               provider='copilot', tenant=_CURRENT_TENANT.get(), request_id=telemetry_request_id(),
                               generation_outcome=generation_outcome,usage_fields=usage_fields,
                               is_error=generation_outcome != "completed")

    # ---- 请求构造 ----

    @staticmethod
    def _has_image(body: dict) -> bool:
        """Gates `Copilot-Vision-Request`. Delegated, never reimplemented.

        This used to walk only the top level of messages/input and only accept a
        list-shaped `content`, so an image in tool output, under a mapping
        `content`, typed `image` rather than `input_image`, or given as a bare
        `data:` URL was invisible — and the request then went upstream without
        the vision header. It also disagreed with the `image_count` the budget
        event logged for the same body (observed 2026-10-16: 16 versus False).
        """
        return payload_has_image(body)

    @staticmethod
    def _strip_input_item_ids(body: dict, api_type: str) -> int:
        """剥掉 Responses 请求里 ``input[*].id``，返回剥掉的个数。

        为什么必须剥（2026-09-09 直连 GHCP Enterprise 上游实测）：

        GHCP 给 Responses output item 铸造的 ``id`` **不是** OpenAI 那种
        ``msg_xxx`` 短 id，而是 424~428 字符的签名不透明 blob，并且被
        密码学校验 —— 篡改任意 20 字符即 400（验签失败后落到通用 schema
        的「max length 64」分支）。这个 blob 绑定在 GHCP 服务端的一个
        "connection" 上；该 connection 消亡后，客户端仍在回放的旧 id 会被
        永久拒绝：

            {"code":"bad_request","type":"websocket_error",
             "message":"input item ID does not belong to this connection"}

        上游多个仓库交叉印证同一结论：github/copilot-cli#2147 的官方根因是
        "stale WebSocket state being reused after a reconnection"；#4505 记录
        中断后恢复旧会话会让该会话**永久失败**（连 /fork 都救不回，新会话正常）；
        caozhiyuan/copilot-api#235 是和本 LB 同形态的代理，多实例分流下
        /responses 多轮几乎必挂。

        对 LB 的意义：我们自己每一次中途断流（silent truncation / PoolTimeout /
        换端点 / HTML 软熔断）都会让 Codex 留下半成品 item 并持续回放其 id，
        于是「一次断流」升级成「该会话此后每轮都失败」。客户端报的
        ``stream disconnected before completion`` 与 ``input item does not
        belong to this connection`` 同时出现，正是因→果关系。

        实测「剥掉 id」的代价为零（4 个维度逐个验证）：
          - message item：200
          - reasoning item 剥 id、保留 ``encrypted_content``：200 且上下文不丢
          - function_call 回路：200，配对靠 ``call_id``（与 ``id`` 无关）
          - prompt cache：``cached_tokens`` 与保留 id 完全相同（4063/4066）

        因此只剥 item 顶层 ``id``；``call_id`` 与 ``encrypted_content`` 一律保留
        （实测二者互相绑定，错配会 400，所以绝不能只动其中一个）。
        Chat Completions 协议没有这个字段，直接返回 0。
        """
        if api_type != "responses" or not isinstance(body, dict):
            return 0
        items = body.get("input")
        if not isinstance(items, list):
            return 0
        stripped = 0
        for item in items:
            if isinstance(item, dict) and item.pop("id", None) is not None:
                stripped += 1
        return stripped

    # 上游拒绝 orphaned item id 时的原文特征。GHCP 大小写不稳定（issue 里同时
    # 出现 "input item ID does not belong" 与 "input item does not belong"），
    # 故统一 lower() 后只匹配这个不含 ID/id 的稳定子串。
    _ORPHANED_ITEM_ID_MARKER = "does not belong to this connection"

    @classmethod
    def _is_orphaned_item_id_error(cls, status: int, body_text: str) -> bool:
        """上游是否因「item id 不属于本 connection」而拒绝本请求。

        只在 400/401 上判定：issue 里两种状态码都出现过
        （copilot-cli 报 400，NousResearch/hermes-agent#32716 报 401）。
        """
        if status not in (400, 401):
            return False
        return cls._ORPHANED_ITEM_ID_MARKER in (body_text or "").lower()

    # 篡改 / 截断的 encrypted_content 的原文特征（2026-09-10 直连 GHCP 实测：把 blob
    # 中间 20 个字符换成 'A' 即得），status 是 400、code 是 invalid_request_body：
    #   The encrypted content <blob> could not be verified.
    #   Reason: Encrypted content could not be decrypted or parsed.
    #
    # 判据要求**同时**命中「主题是 encrypted content」与「校验失败」两半。只匹配
    # "could not be verified" 会误吞掉别的 400 —— 例如 "The provided API key could not
    # be verified"。那种误判代价很实：会无理由删掉用户的推理 blob，还把真实原因改写成
    # orphaned_conversation_state 藏起来，运维看不到是凭证问题。
    _UNVERIFIABLE_CONTENT_SUBJECTS = ("encrypted content", "encrypted_content")
    _UNVERIFIABLE_CONTENT_FAILURES = ("could not be verified",
                                      "could not be decrypted or parsed")

    @classmethod
    def _classify_opaque_state_rejection(cls, status: int, body_text: str) -> Optional[str]:
        """上游是不是在拒绝本请求携带的 opaque state？返回 kind 或 None。

        实测（2026-09-10，直连 GHCP Enterprise）上游对 ``encrypted_content`` 有
        **两级独立校验**，报错完全不同：

        1. 先解密 / 解析 —— blob 被篡改就是
           ``invalid_request_body`` + "could not be verified" → ``unverifiable_content``
        2. 再校验归属 —— blob 解得开但不属于这条 connection 就是
           "input item does not belong to this connection" → ``orphaned_id``

        所以 orphan 报错**不是**「blob 坏了」，而是「blob 是好的但不是你的」。这解释了
        为什么生产上 detected=12 却日志明写「no input[*].id to strip」：拒绝的是
        reasoning blob 的归属，主动剥 id 根本防不住。第 1 类此前完全没有兜底。

        两类都走同一条恢复阶梯（``_OpaqueStateRecovery``），且**两类都已实测确认能被
        「删掉那个 blob」救回**：

        - 第 1 类（blob 解不开）：篡改 20 字符即复现，删 blob 后 200
        - 第 2 类（归属对不上）：2026-09-10 用两个真实 GHCP 账户
          （enterprise + business 两套部署）跨账户回放实测，**双向 × 3 次重复 = 24/24
          确定性**：带 id 回放 → 401 "input item ID does not belong to this
          connection"；只剥 id（本 LB 生产现行行为）→ 401 "input item does not belong
          to this connection"（**与生产日志逐字一致**）；剥 id + 删 blob → 200 且答出
          上一轮种下的暗号。

        kill switch ``COPILOT_OPAQUE_STATE_RECOVERY`` 保留作运行期回退手段，但它守的
        不再是「效力未知」——效力已经是实测事实。
        """
        if status not in (400, 401):
            return None
        lowered = (body_text or "").lower()
        if cls._ORPHANED_ITEM_ID_MARKER in lowered:
            return "orphaned_id"
        if (any(s in lowered for s in cls._UNVERIFIABLE_CONTENT_SUBJECTS)
                and any(f in lowered for f in cls._UNVERIFIABLE_CONTENT_FAILURES)):
            return "unverifiable_content"
        return None

    @staticmethod
    def _drop_reasoning_encrypted_content(body: dict, api_type: str) -> int:
        """删掉 ``input[*]`` 里 reasoning item 的 ``encrypted_content``，返回删除个数。

        恢复阶梯的 rung 2。为什么这么删是安全的（2026-09-10 直连 GHCP 实测，
        ``gpt-5.4-mini`` + ``store:false`` + function tool 回路）：

        - 删 blob 但保留 item 本体 → 200，且答出上一轮种下的暗号（上下文保真）
        - ``call_id`` 回路仍正确配对，``function_call_output`` 不受影响
        - **token 与 prompt cache 代价为零**：``input_tokens=1637 /
          cached_tokens=1280`` 在「保留 blob / 删 blob / 整条删 reasoning」三组完全
          一致 —— 那个 5000+ 字符的 blob 根本不计入 input tokens
        - 「整条删 reasoning item」实测同样 200，但删 blob 之后已经没有 opaque 载体
          了，再多一级救不回任何东西，纯噪音，故不做

        为什么不会静默丢历史：GHCP **不支持** ``previous_response_id``（带上直接 400
        ``previous_response_id is not supported``，见 docs/TROUBLESHOOTING.md §11），
        所以客户端必然把完整历史放在 ``input[]`` 里。删掉的只是加密的推理链，
        message / 工具调用 / 工具结果 / 用户约束一律保留 —— 跨账户实测里删 blob 之后
        对面仍能答出上一轮种下的暗号，24/24。

        只碰 ``type == "reasoning"`` 的 item：别处的 ``encrypted_content``（若上游将来
        引入）语义未知，不在射程内。Chat Completions 协议没有这个字段，返回 0。
        """
        if api_type != "responses" or not isinstance(body, dict):
            return 0
        items = body.get("input")
        if not isinstance(items, list):
            return 0
        dropped = 0
        for item in items:
            if (isinstance(item, dict) and item.get("type") == "reasoning"
                    and item.pop("encrypted_content", None) is not None):
                dropped += 1
        return dropped

    @staticmethod
    def _classify_upstream_failure(status: int, *, request_is_stateful: bool) -> bool:
        """返回 `is_client_error` —— True = 中性，不计入 endpoint 健康度。

        除 401 外的所有状态码行为与本方法引入前逐位相同（429 是服务端过载、
        403 多为 Cloudflare bot management，两者确是 endpoint 级信号）。

        **401 在 Copilot 上语义歧义**，2026-09-09 实测把两种来源分开了：

        - *endpoint-scoped*：凭证/席位层面坏了。一部分已由更快的独立路径覆盖 ——
          `get_session_token(force=True)` 若发现 long-lived token 失效，
          `_mark_endpoint_unhealthy()` 会**直接** `_open()`（实测 `circuit_open=True`
          而 `consecutive_errors=0`），不依赖计数。但「token 交换成功、inference
          持续 401」（seat/policy 被撤）时 `auth_unhealthy` 恒 False，那条路永不
          触发，**只有计数能熔断它**，所以这类 401 必须继续计数。
        - *request-scoped*：请求自己携带的状态不被接受 —— 跨账户重放 opaque
          state（handoff §7.2 实证 401）、connection-bound item id 失效
          （`_is_orphaned_item_id_error`，在调用点更早处已被剥离+重试拦掉）。
          endpoint 本身是健康的。

        判据用 `_request_has_opaque_state`。为什么它对而不只是「够用」：
        `_select_endpoint` 对 stateful 请求返 `pinned if pinned in matched else None`，
        而 `matched` 已排除熔断端点 —— 所以**对 stateful 请求熔断只有害无益**：
        它杀掉该会话唯一可能服务的 endpoint，并顺带带走该账户其他全部流量，
        而 failover 本来就被 pinning 禁止，熔断换不来任何可用性。

        覆盖不会因此变窄：seat 被撤会让**所有**请求 401，包括每个新会话的第一轮
        以及全部 Chat Completions 流量（`_request_has_opaque_state` 对 chat 恒
        返 False）。这些是无状态的 → 照旧计数 → 照旧在阈值处熔断。
        """
        if (status == 401 and request_is_stateful
                and LB_SETTINGS.copilot_stateful_401_neutral):
            return True
        return 400 <= status < 500 and status not in (401, 403, 429)

    def _note_upstream_401(self, scope: str) -> None:
        """记录一次上游 401 及其归属（scope ∈ {"request", "endpoint"}）。

        `request` 高但 `endpoint` 为 0 = 客户端在回放坏状态，账户是好的；
        `endpoint` 持续增长 = 真的凭证/席位问题，会走到熔断。
        """
        self.upstream_401_events[scope] = self.upstream_401_events.get(scope, 0) + 1

    def _note_session_affinity(self, outcome: str) -> None:
        """记录一次会话亲和的结果（outcome = _SESSION_AFFINITY_OUTCOMES）。

        绝不记录会话键本身 —— 它是客户端的 session id，属于可关联标识。
        """
        self.session_affinity_events[outcome] = (
            self.session_affinity_events.get(outcome, 0) + 1)

    def _note_opaque_state_recovery(self, outcome: str) -> None:
        """记录恢复阶梯的一个结局（outcome ∈ _OPAQUE_STATE_RECOVERY_OUTCOMES）。"""
        self.opaque_state_recovery[outcome] = (
            self.opaque_state_recovery.get(outcome, 0) + 1)

    @staticmethod
    def _mark_opaque_state_exhausted(detail: dict, kind: str, rungs_fired: int) -> dict:
        """把上游错误改写成明确的「会话状态已失效，请重建」信号（阶梯 rung 3）。

        为什么不静默成功、也不换账户：这条会话携带的 opaque state 被上游拒绝，
        LB 无从伪造一个有效状态；``_select_endpoint`` 对 stateful 请求本来就禁止
        failover（跨账户重放必 401）。唯一诚实的动作是告诉客户端「丢掉历史重建」。

        **HTTP 状态码统一改写为 400**（2026-09-10 实测 codex-cli 0.145.0 之后的决定）：

        | LB 返回 | 客户端打上游次数 | 客户端表现 |
        |---|---|---|
        | 400 | **1** | 立即放弃，**把错误体逐字显示给用户**（含 code 与指引） |
        | 401 / 403 / 409 / 422 | **6** | 5 次 `Reconnecting... N/5`，且 409/422 只显示 `unexpected status`，我们的 code 被吞掉 |
        | 500 / 503 | **30+** | 重试风暴 |

        所以 409/422 换过去毫无改善（与 401 同为 6 次），交接文档 §8.2 把它们列为候选是
        基于未验证的假设。而这条拒绝是**确定不可重试**的（会话状态永久坏掉，重发同一
        请求必然同样失败），400 既能让客户端立刻停手、又是唯一会把我们的
        ``orphaned_conversation_state`` 指引透给用户的状态码。

        代价：丢掉「上游原本是 401 还是 400」这个信号。但 ``opaque_state_kind`` 与
        ``copilot_upstream_401_total`` 已经把它记全了，客户端也拿不到更少的信息。

        **流式路径改不了**：ASGI 的 ``http.response.start`` 在生成器被迭代前就发了 200，
        所以只能发 SSE error 帧（实测仍 6 次重试）。流式的真正解法是会话亲和 —— 从根上
        不产生跨账户回放。
        """
        error = detail.setdefault("error", {})
        error["code"] = "orphaned_conversation_state"
        error["opaque_state_kind"] = kind
        error["recovery_rungs_attempted"] = rungs_fired
        upstream_message = error.get("message") or ""
        # 措辞不断言具体字段：kind 已经把「归属对不上」和「blob 解不开」区分开，而
        # 同一个出口也可能被 Chat 协议的请求走到（那里根本没有 reasoning item）。
        error["message"] = (
            f"The Copilot upstream rejected conversation state carried by this request "
            f"({kind}); {rungs_fired} bounded recovery step(s) were tried and it still "
            "refused. The load balancer cannot rebuild that state and will not replay it "
            "on another account. Start a new session, or drop the prior turns from the "
            f"request, and retry. Upstream said: {upstream_message}"
        )
        return detail

    @staticmethod
    def _session_affinity_key(body: dict, api_type: str) -> Optional[str]:
        """取一个**跨请求稳定**的会话标识，用于把同一会话钉在同一个账户上。

        为什么必须有这个（2026-09-10 用两个真实 GHCP 账户实测，双向 × 3 次 = 24/24）：
        A 账户铸造的 reasoning ``encrypted_content`` 拿到 B 账户回放**必然** 401
        ``input item does not belong to this connection``。而 ``least_requests`` 会把
        同一会话的连续轮次分到不同账户，所以只要配了第二个账户，这个 401 就是**必然
        事件**而非偶发。恢复阶梯能救回来（也是实测的），但每次都要丢掉推理链。

        键取 ``prompt_cache_key``：Codex CLI 就是拿它做 prompt cache 的，实测
        （codex-cli 0.145.0）**跨 6 次客户端重试完全一致，跨会话内的多个轮次也一致**
        （turn1 7 个 input item / turn2 9 个，同一个键）。它等于 Codex 的
        ``session_id`` / ``thread_id``。

        故意**不**用 api_key 做键：同一个 key 会承载多个会话，而且那会把不同会话
        绑成同一个亲和单元，既没用又引入跨会话关联。也不用请求内容做键 —— 内容每轮
        都在变，且不该进哈希。

        Chat Completions 没有这个字段也没有 opaque state，返回 None（不做亲和）。
        """
        if api_type != "responses" or not isinstance(body, dict):
            return None
        key = body.get("prompt_cache_key")
        if isinstance(key, str) and key.strip():
            return key.strip()
        return None

    @staticmethod
    def _affinity_index(session_key: str, n: int) -> int:
        """把会话键映射到 [0, n)。

        **必须用稳定哈希**：Python 内置 ``hash()`` 对 str 加了 per-process 随机盐
        （PYTHONHASHSEED），多副本之间结果不同 —— 那正好破坏这个机制的唯一目的。
        blake2b 是确定性的，跨进程、跨副本、跨重启一致。
        """
        digest = hashlib.blake2b(session_key.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % max(1, n)

    @staticmethod
    def _request_has_opaque_state(body: dict, api_type: str) -> bool:
        """请求是否携带对特定上游账户/会话敏感的 opaque state。

        handoff §7.2 已实证：同一 opaque reasoning state 在原账户 200，换另一
        个已授权账户返 401；同账户下无状态请求切换到 B 仍 200。因此下面两类
        请求一旦选定 endpoint 就必须钉住，任何切换点都要拒绝换 endpoint：

        1. ``previous_response_id`` 存在且非空 —— Responses API 引用上一次
           服务端保存的响应，仅原 endpoint 有该 session 状态。
        2. ``input[*].content[*].encrypted_content`` 存在（Responses API 的
           reasoning 加密状态）—— 只能被生成它的账户解密。

        无状态请求（纯输入、无 previous/encrypted）保持原 failover。Chat
        Completions 目前不走 opaque state 协议，一律返 False。
        """
        if not isinstance(body, dict):
            return False
        if api_type != "responses":
            return False
        # 1) previous_response_id
        prid = body.get("previous_response_id")
        if isinstance(prid, str) and prid.strip():
            return True
        # 2) 顶层 input 里任意 item.content 含 encrypted_content
        input_items = body.get("input")
        if isinstance(input_items, list):
            for item in input_items:
                if not isinstance(item, dict):
                    continue
                if "encrypted_content" in item and item.get("encrypted_content"):
                    return True
                content = item.get("content")
                if isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict) and c.get("encrypted_content"):
                            return True
        return False

    def _note_stateful_pin(self, reason: str) -> None:
        """累加 pinning 计数（换 endpoint 因 stateful 保护被拒绝时调）。"""
        self.stateful_pinned_events[reason] = self.stateful_pinned_events.get(reason, 0) + 1

    @observed_phase('auth_prepare')
    async def _build_headers(self, endpoint: CopilotEndpoint, has_image: bool,
                              stream: bool = False) -> dict:
        token = await self.get_session_token(endpoint)
        # 显式带上 Accept / Accept-Encoding / Accept-Language 三件套。真实 VS Code
        # Copilot Chat 扩展会带这些字段，缺失即被 Cloudflare bot management 判为
        # 客户端指纹异常概率显著上升；stream 请求另外用 Accept: text/event-stream
        # 让上游按 SSE 协议协商（不至于返 chunked JSON 之类）。
        headers = {
            **COPILOT_HEADERS,
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "Accept-Encoding": "gzip, deflate",
            "Accept-Language": "en-US,en;q=0.9",
            "Openai-Intent": "conversation-edits",
            "X-Initiator": "user",
        }
        if has_image:
            headers["Copilot-Vision-Request"] = "true"
        return headers

    @staticmethod
    def _is_unsupported_model_error(status: int, body_text: str) -> bool:
        """判断上游错误是否表明该模型不被 Copilot 支持，触发 Azure fallback"""
        if status not in (400, 404):
            return False
        text = (body_text or "").lower()
        if "unsupported parameter" in text:
            return False

        try:
            payload = json.loads(body_text)
        except Exception:
            payload = None

        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                code = str(error.get("code") or "").lower()
                if code in {"model_not_found", "model_not_supported", "unsupported_model"}:
                    return True
                if code in {"invalid_request_body", "invalid_request_error"} and "unsupported parameter" in text:
                    return False

        keywords = (
            "model_not_found",
            "model not found",
            "unknown model",
            "model_not_supported",
            "unsupported_model",
            "unsupported model",
            "invalid model",
        )
        return any(k in text for k in keywords)

    # ---- 代理入口 ----

    async def proxy_chat_completions(self, body: dict, stream: bool = False, disconnect_checker=None,
                                     request_id: Optional[str] = None):
        """代理 GitHub Copilot Chat Completions API"""
        return await self._proxy(body, stream, api_type="chat",
                                 disconnect_checker=disconnect_checker,
                                 request_id=request_id)

    async def proxy_responses(self, body: dict, stream: bool = False, disconnect_checker=None,
                              request_id: Optional[str] = None):
        """代理 GitHub Copilot Responses API（用于 GPT-5 系列）"""
        return await self._proxy(body, stream, api_type="responses",
                                 disconnect_checker=disconnect_checker,
                                 request_id=request_id)

    async def proxy_images(self, request: "ImageRequest", operation: str,
                           request_id: Optional[str] = None):
        """代理 GHCP `/v1/images/{generations,edits}`，只有非流式。

        不复用 `_proxy`：那里绝大部分是 Responses 的 opaque-state / 会话亲和 /
        流式机制，图像请求一样都没有。保留的是同一套规则 —— 候选只经
        `supports(model, 'images')`、admission lease exactly-once 结算、只有显式
        429 与「未执行」的传输失败可以重试、执行状态不明不重放（每次生成都计费）、
        200 但无 `data` 判失败、`model_not_supported` 交给路由层 fallback。
        """
        api_type = "images"
        model = request.model
        start_time = time.time()
        tried = set()
        last_error: Optional[Exception] = None
        max_retries = 3
        content, content_headers = request.encode(model)
        for attempt in range(max_retries):
            endpoint = self._select_endpoint(model, api_type, tried=tried, body=request.fields)
            if not endpoint:
                if self.supports_model(model, api_type):
                    raise self.load_balancer.unavailable(
                        [ep for ep in self.load_balancer.endpoints if ep.supports(model, api_type)],
                        model=model, api_type=api_type, payload=request.fields)
                raise HTTPException(status_code=404, detail={"error": {
                    "code": "unsupported_model", "message": "No configured Copilot route for this model"}})
            tried.add(endpoint.name)
            lease = await self.load_balancer.on_request_start(
                endpoint, model=model, api_type=api_type, payload=request.fields)
            settled = False

            async def settle(success: bool, is_client_error: bool = False, *, cancelled=False):
                nonlocal settled
                if not settled:
                    settled = True
                    await _finish_cleanup(self.load_balancer.on_request_end(
                        endpoint, success=success, is_client_error=is_client_error,
                        lease=lease, cancelled=cancelled))
            try:
                headers = {**(await self._build_headers(endpoint, request.has_image)), **content_headers}
                url = f"{endpoint.session_base_url}/v1/images/{operation}"
                logger.info(f"[Copilot images][{model}] -> {endpoint.name} {operation} (attempt {attempt + 1})")
                response = await inference_call(self.client.post(url, content=content, headers=headers),
                                                'copilot', api_type, model=model, endpoint=endpoint.name)
                if response.status_code >= 400:
                    body_text = response.text
                    if self._is_unsupported_model_error(response.status_code, body_text):
                        await settle(False, True)
                        raise _UnsupportedModelError(f"{response.status_code}: {body_text[:200]}")
                    response.raise_for_status()
                result = _buffered_result(self, endpoint, response, model, api_type, start_time,
                                          _request_id_response_headers(request_id))
                success, neutral = _buffered_settlement(result)
                await settle(success, neutral)
                return result
            except (_UnsupportedModelError, _SemanticResponseError) as exc:
                await settle(False, getattr(exc, "neutral", True))
                raise
            except HTTPException:
                await settle(False, endpoint.auth_unhealthy)
                raise
            except httpx.HTTPStatusError as e:
                self.global_stats.total_errors += 1
                status = e.response.status_code
                await settle(False, self._classify_upstream_failure(status, request_is_stateful=False))
                if _retry_rejected_response(e.response, attempt, max_retries):
                    await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                    continue
                detail = _build_upstream_error_detail(
                    status, e.response.text, "Copilot", endpoint.name,
                    content_type=e.response.headers.get("content-type", ""),
                    upstream_headers=e.response.headers, lb_request_id=request_id)
                _account_terminal_http_error(self, endpoint, model, start_time, api_type, e.response)
                raise HTTPException(status_code=status, detail=detail,
                                    headers=_http_error_headers(e.response))
            except asyncio.CancelledError:
                await settle(False, True, cancelled=True)
                raise
            except Exception as e:
                last_error = e
                self.global_stats.total_errors += 1
                logger.error(f"[Copilot images] {endpoint.name} failed: {type(e).__name__}")
                await settle(False, isinstance(e, httpx.PoolTimeout) or _graceful_shutdown_failure(e))
                if _may_replay_transport(e, attempt, max_retries):
                    await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                    continue
                break
        raise HTTPException(status_code=503 if _replay_safe_transport_failure(last_error) else 502,
                            detail={"error": {"code": "upstream_request_failed",
                                              "message": "Copilot image request failed. Ambiguous execution failures are not replayed.",
                                              "failure_type": type(last_error).__name__}})

    async def _proxy(self, body: dict, stream: bool, api_type: str, disconnect_checker=None,
                     request_id: Optional[str] = None):
        model = body.get("model", "unknown")
        max_retries = 3
        last_error: Optional[Exception] = None
        start_time = time.time()
        has_image = self._has_image(body)
        # 携带 opaque state 的请求首次选定后钉住，禁止跨 endpoint 重放（handoff §7.2）
        is_stateful = self._request_has_opaque_state(body, api_type)
        pinned_endpoint: Optional[CopilotEndpoint] = None
        tried = set()

        # 流式请求注入 stream_options 以获取 usage（Copilot 兼容 OpenAI Chat 流约定）
        if stream and api_type == "chat" and "stream_options" not in body:
            body["stream_options"] = {"include_usage": True}

        # `input[*].id` 是绑在 GHCP 服务端 connection 上的签名 blob；一旦那个
        # connection 消亡，客户端回放旧 id 会让该会话此后每轮都被 400 拒绝
        # （详见 _strip_input_item_ids 的 docstring 与实测数据）。在这里一次性
        # 剥掉，让 LB 对「上一次断流是谁造成的」完全免疫。放在 is_stateful 之后
        # 是有意的：statefulness 只看 previous_response_id / encrypted_content，
        # 不看 id，所以剥离不会改变 pinning 判定。
        if LB_SETTINGS.copilot_strip_input_item_ids:
            n_stripped = self._strip_input_item_ids(body, api_type)
            if n_stripped:
                self.input_item_ids_stripped_total += n_stripped
                self.input_item_ids_stripped_requests_total += 1
                logger.debug(
                    "[Copilot] stripped %d connection-bound input item id(s) "
                    "(model=%s request_id=%s)", n_stripped, model, request_id,
                )

        # 会话亲和键：同一会话每轮都要落到同一账户，否则跨账户回放 opaque state
        # 必然 401（实测 24/24）。单账户下这个值不产生任何影响。
        session_key = self._session_affinity_key(body, api_type)
        if session_key is None and api_type == "responses":
            self._note_session_affinity("absent")

        # 一个客户端请求一份恢复预算。外层 attempt 循环、401 auth repair、
        # _normal_request 的递归共用它，所以三条重试通道不会叠加出无界重发。
        recovery = _OpaqueStateRecovery(self, api_type)
        # auth repair 的预算也是每请求一次，且**与 attempt 计数解耦**：恢复分支用
        # `continue` 推进 attempt，旧守卫 `attempt == 0` 会让紧随其后的真 token 过期
        # 拿不到那次免费修复（上一轮记录为「已知次要交互，未修」）。
        auth_repaired = False

        for attempt in range(max_retries):
            if attempt >= max_retries:
                break  # 6636670: in-lease auth retry decrements max_retries; break if exhausted
            endpoint = self._select_endpoint(
                model, api_type,
                pinned=pinned_endpoint if is_stateful else None,
                session_key=session_key, tried=tried, body=body)
            if not endpoint:
                if is_stateful and pinned_endpoint is not None:
                    # pinned endpoint 掉线 → 直接抛 503，让客户端知道要重新构造会话
                    # 而不是我们静默换账户导致 401（Handoff §7.2）。
                    self._note_stateful_pin("pinned_unavailable")
                    raise HTTPException(
                        status_code=503,
                        detail={"error": {
                            "message": (
                                f"Copilot endpoint '{pinned_endpoint.name}' is temporarily "
                                f"unavailable and this request carries opaque state "
                                f"(previous_response_id or encrypted_content) that cannot be "
                                f"replayed on another account. Retry after the endpoint recovers."
                            ),
                            "type": "upstream_error",
                            "code": "stateful_pinned_endpoint_unavailable",
                        }},
                    )
                if self.supports_model(model, api_type):
                    # 模型已配置但所有 endpoint 处于 circuit OPEN/HALF_OPEN busy → 503 + Retry-After
                    raise self.load_balancer.unavailable([ep for ep in self.load_balancer.endpoints if ep.supports(model, api_type)], model=model, api_type=api_type, payload=body)
                raise HTTPException(status_code=404, detail={"error": {"code": "unsupported_model", "message": "No configured Copilot route for this model"}})
            if is_stateful and pinned_endpoint is None:
                pinned_endpoint = endpoint
            tried.add(endpoint.name)

            observe_route_budget('copilot', api_type, model, body, endpoint.name)
            attempt_lease = await self.load_balancer.on_request_start(endpoint, model=model, api_type=api_type, payload=body)
            attempt_ended = False
            attempt_transferred = False
            attempt_cancelled = False

            async def end_attempt(success: bool, is_client_error: bool = False, *, cancelled=False, failure_scope="endpoint"):
                nonlocal attempt_ended
                if attempt_ended:
                    return
                # 6636670: shielded cleanup via _finish_cleanup; lease.ended is the source of truth
                try:
                    await _finish_cleanup(self.load_balancer.on_request_end(
                        endpoint, success=success, is_client_error=is_client_error,
                        lease=attempt_lease, cancelled=cancelled, failure_scope=failure_scope
                    ))
                finally:
                    attempt_ended = attempt_lease.ended

            # 6636670 outer try/except/finally boundary + attempt_transferred / attempt_cancelled 语义
            try:
                try:
                    headers = await self._build_headers(endpoint, has_image, stream=stream)
                except HTTPException:
                    await end_attempt(success=False, is_client_error=endpoint.auth_unhealthy)
                    raise
                except Exception as e:
                    logger.error(f"[Copilot {api_type}][{model}] header build failed on {endpoint.name}: {type(e).__name__}")
                    await end_attempt(success=False)
                    last_error = e
                    if attempt < max_retries - 1:
                        await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                        continue
                    raise HTTPException(status_code=503, detail={"error": {"message": f"Copilot token exchange failed: {type(e).__name__}"}})

                url = f"{endpoint.session_base_url}/{'responses' if api_type == 'responses' else 'chat/completions'}"
                logger.info(f"[Copilot {api_type}][{model}] -> {endpoint.name} (attempt {attempt + 1})")

                try:
                    if stream:
                        result = await self._stream_response(
                            endpoint, url, body, headers, model, api_type, start_time,
                            disconnect_checker=disconnect_checker,
                            request_id=request_id, attempt_lease=attempt_lease,
                            recovery=recovery,
                        )
                        attempt_transferred = True  # 6636670: streaming lifecycle now owns this lease
                        return result
                    else:
                        # 6636670: buffered path 内嵌 401 auth repair 保持同一 admission lease
                        for auth_attempt in range(2):
                            try:
                                result = await self._normal_request(
                                    endpoint, url, body, headers, model, api_type, start_time,
                                    request_id=request_id, recovery=recovery,
                                )
                                break
                            except httpx.HTTPStatusError as auth_error:
                                # opaque-state 拒绝不喂 auth repair：刷 session token 对它
                                # 注定无用（实测 token 轮换不使 opaque state 失效），只会
                                # 白打一次上游并把 orphan 计数器翻倍。恢复阶梯已在
                                # _normal_request 里处理过它了。
                                if (auth_error.response.status_code != 401 or auth_repaired
                                        or auth_attempt != 0
                                        or recovery.last_kind is not None):
                                    raise
                                auth_repaired = True
                                # Only an explicit 401 rejection permits this one body replay.
                                # Hold the original admission: refreshed auth is not inference recovery.
                                logger.warning("[Copilot] 401 on %s; refreshing within the admitted request", endpoint.name)
                                try:
                                    await self.get_session_token(endpoint, force=True)
                                    headers = await self._build_headers(endpoint, has_image, stream=stream)
                                    url = f"{endpoint.session_base_url}/{'responses' if api_type == 'responses' else 'chat/completions'}"
                                except Exception as refresh_err:
                                    logger.error("[Copilot] forced refresh failed: %s", type(refresh_err).__name__)
                                    raise auth_error
                                self.global_stats.total_errors += 1
                                max_retries -= 1  # Count the explicit 401 replay, not a new admission.
                        success,neutral = _buffered_settlement(result)
                        await end_attempt(success=success,is_client_error=neutral)
                        return result
                except _UnsupportedModelError:
                    # 模型不被 Copilot 支持，向上层抛，由路由 fallback 到 Azure
                    self.global_stats.total_errors += 1
                    await end_attempt(success=False, is_client_error=True)
                    raise
                except _SemanticResponseError as exc:
                    await end_attempt(success=False,is_client_error=exc.neutral,
                        failure_scope=_copilot_failure_scope(reason="invalid_protocol")
                        if exc.detail.get("error",{}).get("code") == "invalid_upstream_response" else "endpoint")
                    raise
                except httpx.HTTPStatusError as e:
                    last_error = e
                    self.global_stats.total_errors += 1
                    status = e.response.status_code
                    body_text = ""
                    try:
                        body_text = e.response.text
                    except Exception:
                        pass
                    upstream_ct = e.response.headers.get("content-type", "") if e.response is not None else ""
                    upstream_hdrs = e.response.headers if e.response is not None else None
                    if self._is_unsupported_model_error(status, body_text):
                        await end_attempt(success=False, is_client_error=True)
                        raise _UnsupportedModelError(f"{status}: {body_text[:200]}")
                    # 早期 HTML 识别（4xx/5xx 都可能是 CDN 返 HTML）—— 触发软熔断
                    error_body = _build_upstream_error_detail(
                        status, body_text, "Copilot", endpoint.name,
                        content_type=upstream_ct, upstream_headers=upstream_hdrs,
                        lb_request_id=request_id,
                    )
                    if error_body.get("error", {}).get("code") == "upstream_html_error":
                        ids = error_body["error"].get("upstream_ids") or {}
                        self._apply_html_cooldown(endpoint, api_type, status, upstream_ids=ids)
                    elif recovery.exhausted_kind is not None:
                        # 恢复阶梯走完了：给客户端一个可区分的「重建会话」信号，而不是
                        # 一个看起来像凭证问题的裸 401。状态码改写成 400 —— 实测 Codex
                        # 对 401 会重试 6 次（每次都跑一整条阶梯 = 2 次 GHCP 调用），
                        # 对 400 只打 1 次就放弃并逐字显示错误体。这条拒绝确定不可重试，
                        # 所以 6× 放大纯属浪费（详见 _mark_opaque_state_exhausted）。
                        error_body = self._mark_opaque_state_exhausted(
                            error_body, recovery.exhausted_kind, recovery.rungs_fired)
                        status = 400
                    # 403/429 归入非 client-error（会计入 circuit）；401 按来源分类
                    # （见 _classify_upstream_failure：stateful 请求的 401 是
                    # request-scoped，不该污染 endpoint 健康度）；仅 4xx 中的其他
                    # 状态是纯 client 错。
                    is_client_error = self._classify_upstream_failure(
                        status, request_is_stateful=is_stateful)
                    if status == 401:
                        self._note_upstream_401("request" if is_client_error else "endpoint")
                    await end_attempt(success=False, is_client_error=is_client_error)
                    if _retry_rejected_response(e.response, attempt, max_retries):
                        logger.warning(f"[Copilot] {endpoint.name} returned {status}, retrying...")
                        await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                        continue
                    # 保留 upstream Retry-After（若上游给了），并沿用已带 HTML/upstream_ids 的 error_body
                    _account_terminal_http_error(self,endpoint,model,start_time,api_type,e.response)
                    raise HTTPException(status_code=status, detail=error_body,
                                        headers=_http_error_headers(e.response))
                except httpx.PoolTimeout as e:
                    note_exception(e)
                    # Local client saturation is not an upstream endpoint failure.
                    last_error = e
                    self.global_stats.total_errors += 1
                    self.pool_timeout_total += 1
                    log_msg, sse_msg, fields = await self._describe_pool_timeout(
                        endpoint.name, e,
                        endpoint=endpoint, request_id=request_id,
                        attempt=attempt, api_type=api_type, model=model,
                    )
                    logger.warning(log_msg, extra={"kind": "copilot_pool_timeout", **fields})
                    await end_attempt(success=False, is_client_error=True)
                    # Retrying the only endpoint waits on the same shared pool.
                    if len(self.load_balancer.endpoints) <= 1:
                        logger.info(
                            "[Copilot] skipping retry for %s: only one endpoint and pool acquisition timeout",
                            endpoint.name,
                        )
                        break
                    if attempt < max_retries - 1:
                        await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                        continue
                except Exception as e:
                    last_error = e
                    self.global_stats.total_errors += 1
                    logger.error(f"[Copilot] {endpoint.name} failed: {e}")
                    await end_attempt(success=False,
                                      is_client_error=isinstance(e, httpx.PoolTimeout) or _graceful_shutdown_failure(e),
                                      failure_scope=_copilot_failure_scope(exception=e))
                    if _may_replay_transport(e, attempt, max_retries):
                        await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                        continue
                    break
            except asyncio.CancelledError:
                attempt_cancelled = True
                raise
            finally:
                if not attempt_transferred and not attempt_ended:
                    await _finish_cleanup(end_attempt(
                        success=False, is_client_error=True, cancelled=attempt_cancelled
                    ))

        # 重试都失败：尽量用 helper 包装上游错误，避免 HTML / 异常字符串泄露
        if isinstance(last_error, httpx.HTTPStatusError):
            try:
                body_text = last_error.response.text
            except Exception:
                body_text = ""
            detail = _build_upstream_error_detail(
                last_error.response.status_code, body_text, "Copilot",
                endpoint.name if 'endpoint' in dir() and endpoint else "?",
                lb_request_id=request_id,
            )
            detail["error"]["message"] = "All Copilot retries exhausted. " + detail["error"].get("message", "")
            raise HTTPException(status_code=503, detail=detail)
        raise HTTPException(status_code=503 if _replay_safe_transport_failure(last_error) else 502,
                            detail={"error": {"code": "upstream_request_failed",
                                              "message": "Copilot request failed. Ambiguous execution failures are not replayed.",
                                              "failure_type": type(last_error).__name__}})

    async def _normal_request(self, endpoint: CopilotEndpoint, url: str, body: dict, headers: dict,
                               model: str, api_type: str, start_time: float,
                               request_id: Optional[str] = None,
                               recovery: Optional["_OpaqueStateRecovery"] = None) -> JSONResponse:
        if recovery is None:  # 直接调用（测试 / 低层调用者）也要有预算
            recovery = _OpaqueStateRecovery(self, api_type)
        response = await inference_call(self.client.post(url, json=body, headers=headers), 'copilot', api_type, model=model, endpoint=endpoint.name)
        try:
            self.last_negotiated_http_version = response.http_version
        except Exception:  # noqa: BLE001
            pass
        # 早期 content-type 校验：即使 status 是 200，Cloudflare "Just a moment"
        # 挑战页也会返 text/html。此时 response.json() 会抛 JSONDecodeError 被上层
        # 通用 except 兜底，客户端拿到的错误信息完全没有 CDN 上下文。这里显式识别
        # 为 upstream_html_error，触发软熔断 + 结构化日志 + upstream_ids 追加。
        content_type = response.headers.get("content-type", "")
        is_html_ct = content_type.strip().lower().startswith("text/html")
        if is_html_ct or response.status_code >= 400:
            body_text = response.text
            if response.status_code >= 400 and self._is_unsupported_model_error(response.status_code, body_text):
                raise _UnsupportedModelError(f"{response.status_code}: {body_text[:200]}")
            # 上游拒绝本请求携带的 opaque state（两类：item id 归属 / blob 解不开）。
            # 非流式还没写出任何字节，且这是 4xx 明确拒绝而非执行不明，就地改写载荷
            # 重发是符合 RESILIENCE.md POST replay 约束的（同 endpoint、同 headers）。
            # 预算由 recovery 显式持有，递归深度 ≤ _OpaqueStateRecovery.MAX_RUNGS。
            kind = recovery.observe(
                self._classify_opaque_state_rejection(response.status_code, body_text))
            if kind is not None:
                if kind == "orphaned_id":
                    self.orphaned_item_id_events["detected"] = (
                        self.orphaned_item_id_events.get("detected", 0) + 1)
                rung = recovery.try_next_rung(body)
                if rung == "strip_input_item_ids":
                    # 事后还能剥到 id ⇒ 主动剥离漏了一个通道，这才是真金丝雀
                    self.orphaned_item_id_events["recovered"] = (
                        self.orphaned_item_id_events.get("recovered", 0) + 1)
                if rung:
                    logger.warning(
                        "[Copilot] upstream rejected opaque state (%s) on non-stream request; "
                        "applied %s and retrying (rung %d/%d, endpoint=%s request_id=%s)",
                        kind, rung, recovery.rungs_fired,
                        _OpaqueStateRecovery.MAX_RUNGS, endpoint.name, request_id,
                    )
                    result = await self._normal_request(
                        endpoint, url, body, headers, model, api_type, start_time,
                        request_id=request_id, recovery=recovery,
                    )
                    if result.lb_assessment.outcome == 'completed':
                        recovery.note_succeeded()
                    return result
                recovery.note_exhausted(kind)
                if kind == "orphaned_id":
                    self.orphaned_item_id_events["unrecoverable"] = (
                        self.orphaned_item_id_events.get("unrecoverable", 0) + 1)
                logger.error(
                    "[Copilot] opaque-state rejection (%s) with no recovery step left after "
                    "%d rung(s); client must rebuild the conversation (request_id=%s)",
                    kind, recovery.rungs_fired, request_id,
                )
            body_lower = (body_text or "").lstrip().lower()
            is_html_body = (
                body_lower.startswith("<!doctype")
                or body_lower.startswith("<html")
                or "<body" in body_lower[:200]
            )
            if is_html_ct or is_html_body:
                upstream_detail = _build_upstream_error_detail(
                    response.status_code, body_text, "Copilot", endpoint.name,
                    content_type=content_type,
                    upstream_headers=response.headers,
                    lb_request_id=request_id,
                )
                ids = upstream_detail.get("error", {}).get("upstream_ids") or {}
                self._apply_html_cooldown(endpoint, api_type, response.status_code, upstream_ids=ids)
                logger.error(
                    "Copilot buffered response is an HTML error (%s)", response.status_code
                )
                # HTML challenge / 上游软故障统一按 502 抛，让客户端不误信 200 body。
                # 保留 upstream_detail 的 error 结构 + upstream_ids 便于 debug。
                raise _SemanticResponseError(upstream_detail)
            if response.status_code >= 400:
                response.raise_for_status()
        result = _buffered_result(self,endpoint,response,model,api_type,start_time,_request_id_response_headers(request_id))
        assessment = result.lb_assessment
        _log_copilot_request_end(outcome=assessment.outcome,level=logging.INFO,
            request_id=request_id,endpoint_name=endpoint.name,model=model,api_type=api_type,
            elapsed=time.time()-start_time,input_tokens=assessment.usage.get('input_tokens',0),
            output_tokens=assessment.usage.get('output_tokens',0),cache_read_tokens=assessment.usage.get('cache_read_tokens',0))
        return result

    async def _stream_response(self, endpoint: CopilotEndpoint, url: str, body: dict, headers: dict,
                                model: str, api_type: str, start_time: float,
                                disconnect_checker=None,
                                request_id: Optional[str] = None, attempt_lease=None,
                                recovery: Optional["_OpaqueStateRecovery"] = None) -> StreamingResponse:
        """流式请求，复用 AzureOpenAIProxy._stream_response 同款 pump + heartbeat + sent_any_chunk 守卫架构"""
        proxy_self = self
        # Freeze rollout selection before iteration; later settings changes cannot
        # switch an in-flight stream back to incompatible upstream IDs.
        identity_mode = (LB_SETTINGS.copilot_responses_item_id_mode
                         if api_type == 'responses' and model in LB_SETTINGS.copilot_responses_item_id_models
                         else 'off')
        identity_summary = {}
        identity_reported = False
        tried = {endpoint.name}
        if recovery is None:  # 直接调用（测试 / 低层调用者）也要有预算
            recovery = _OpaqueStateRecovery(self, api_type)
        # 换端点时也要遵守会话亲和（pinned 优先级更高：它管的是同一请求内不许换）
        session_key = self._session_affinity_key(body, api_type)
        max_retries = 3
        request_lease = {"endpoint": endpoint, "active": True,
                         "lease": attempt_lease if attempt_lease is not None else self.load_balancer.current_attempt(endpoint)}
        connection_id: Optional[str] = None
        # State shared with `release_abandoned_request` so client-disconnect logs
        # can quote the same fields as inline terminal branches. Mutated by
        # `stream_generator` in-place (dict is safe under closure semantics).
        stream_state: dict = {
            "chunks_yielded": 0,
            "first_event": None,
            "last_event": None,
            "saw_completion": False,
            "sent_any_chunk": False,
            "attempt": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "terminal_emitted": False,   # set by _emit_stream_end so release_abandoned won't double-log
        }
        # Actual HTTPX serialization is measured after build_request, each attempt.
        body_bytes_size = -1
        protocol_metrics = {}
        has_image_cached = self._has_image(body)
        # 携带 opaque state 的请求钉住 initial endpoint，禁止跨账户重放。
        # handoff §7.2 已实证跨账户 previous_response_id / encrypted_content 会 401。
        is_stateful = self._request_has_opaque_state(body, api_type)
        stateful_pin: Optional[CopilotEndpoint] = endpoint if is_stateful else None

        def _sse_error_metadata() -> dict:
            """Build the `error.metadata` block embedded in SSE terminal errors.

            Client observes `request_id` + `endpoint` in its own error surface;
            an engineer can then grep server logs for the same `req=<id>` and
            find the matching `[Copilot stream_end] ... outcome=... first_event=...`
            row without any /metrics scrape.
            """
            md = {"endpoint": request_lease["endpoint"].name}
            if request_id:
                md["request_id"] = request_id
            return md

        async def end_current_request(success: bool, is_client_error: bool = False, *, cancelled=False, failure_scope="endpoint",
                                      payload_scoped=False):
            if not request_lease["active"]:
                return
            current = request_lease["endpoint"]
            await proxy_self.load_balancer.on_request_end(
                current, success=success, is_client_error=is_client_error,
                lease=request_lease["lease"], cancelled=cancelled, failure_scope=failure_scope,
                payload_scoped=payload_scoped
            )
            request_lease["active"] = False

        async def start_current_request(current):
            if request_lease["active"]:
                raise RuntimeError("Copilot stream request lease already active")
            rejection = _stream_capability_error('copilot', api_type, model, body, current.name,
                metadata={'endpoint': current.name, **({'request_id': request_id} if request_id else {})})
            if rejection is not None:
                return rejection
            request_lease["endpoint"] = current
            tried.add(current.name)
            request_lease["lease"] = await proxy_self.load_balancer.on_request_start(current, model=model, api_type=api_type, payload=body)
            request_lease["active"] = True
            if connection_id and connection_id in proxy_self._stream_connections:
                proxy_self._stream_connections[connection_id]["endpoint"] = current.name

        async def release_abandoned_request():
            nonlocal identity_reported
            if identity_mode != 'off' and not identity_reported:
                identity_reported = True
                try:
                    _record_identity_summary(proxy_self, identity_mode, identity_summary, model, request_id)
                except Exception:
                    # A diagnostic bug must not strand the active lease/response.
                    log_event({'kind': 'copilot_response_identity', 'identity_mode': identity_mode,
                               'reason': 'identity_transform_error'})
            # Client disconnect / generator close is local, not endpoint health evidence.
            await end_current_request(success=False, is_client_error=True, cancelled=True)
            proxy_self._unregister_stream(connection_id)
            # Log the disconnect with the same shape as `_emit_stream_end` (so
            # `grep 'kind=copilot_stream_end'` covers every Codex request), unless
            # an inline terminal branch already emitted this row.
            if not stream_state["terminal_emitted"]:
                stream_state["terminal_emitted"] = True
                fields = {
                    "req": request_id or "-",
                    "endpoint": request_lease["endpoint"].name,
                    "model": model,
                    "api_type": api_type,
                    "outcome": "client_disconnect",
                    "elapsed": f"{time.time() - start_time:.3f}s",
                    "chunks": stream_state["chunks_yielded"],
                    "first_event": stream_state["first_event"] or "-",
                    "last_event": stream_state["last_event"] or "-",
                    "terminal_seen": stream_state["saw_completion"],
                    "saw_completion": stream_state["saw_completion"],
                    "sent_any_chunk": stream_state["sent_any_chunk"],
                    "attempt": stream_state["attempt"],
                    "input_bytes": body_bytes_size,
                    "has_image": has_image_cached,
                    "input_tokens": stream_state["input_tokens"],
                    "output_tokens": stream_state["output_tokens"],
                    "connection_id": connection_id,
                    **protocol_metrics,
                }
                parts = " ".join(f"{k}={v}" for k, v in fields.items())
                logger.info(f"[Copilot stream_end] {parts}",
                            extra={"kind": "copilot_stream_end", **fields})

        async def stream_generator():
            nonlocal connection_id, body_bytes_size
            connection_id = proxy_self._register_stream(
                endpoint, release_abandoned_request, disconnect_checker=disconnect_checker
            )
            current_endpoint = endpoint
            current_url = url
            current_headers = headers
            input_tokens = 0
            output_tokens = 0
            sent_any_chunk = False
            saw_completion = False
            # 每请求一次的 401 auth repair 预算，**与 attempt 计数解耦**（见下方
            # 用它的分支：opaque-state 恢复的 continue 会推进 attempt）。
            auth_repaired = False
            # Diagnostic context for the truncation / error branches.
            chunks_yielded_count = 0
            first_event_name: Optional[str] = None
            last_event_name: Optional[str] = None
            HEARTBEAT = b": keep-alive\n\n"
            wire_output = _SSEWireOutput()

            def _emit_stream_end(outcome: str, level: int, **extra):
                """Emit exactly one structured summary log line per stream terminal.

                One grep across the log by `req=<id>` (or `outcome=truncated`, or
                `endpoint=gh-account-1`) reveals what happened to any Codex stream
                — no /metrics scrape needed. Keys are stable and space-separated
                so Kusto / awk / grep all cope. `stream_state` is refreshed so
                the client-disconnect path (release_abandoned_request) can quote
                the same fields.
                """
                stream_state["terminal_emitted"] = True
                stream_state["chunks_yielded"] = chunks_yielded_count
                stream_state["first_event"] = first_event_name
                stream_state["last_event"] = last_event_name
                stream_state["saw_completion"] = saw_completion
                stream_state["sent_any_chunk"] = sent_any_chunk
                stream_state["attempt"] = attempt
                stream_state["input_tokens"] = input_tokens
                stream_state["output_tokens"] = output_tokens
                fields = {
                    "req": request_id or "-",
                    "endpoint": current_endpoint.name,
                    "model": model,
                    "api_type": api_type,
                    "outcome": outcome,
                    "elapsed": f"{time.time() - start_time:.3f}s",
                    "chunks": chunks_yielded_count,
                    "first_event": first_event_name or "-",
                    "last_event": last_event_name or "-",
                    "terminal_seen": saw_completion,
                    "saw_completion": saw_completion,
                    "sent_any_chunk": sent_any_chunk,
                    "attempt": attempt,
                    "input_bytes": body_bytes_size,
                    "has_image": has_image_cached,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "connection_id": connection_id,
                    **protocol_metrics,
                }
                fields.update(extra)
                parts = " ".join(f"{k}={v}" for k, v in fields.items())
                logger.log(level, f"[Copilot stream_end] {parts}",
                           extra={"kind": "copilot_stream_end", **fields})

            for attempt in range(max_retries):
                stream_state["attempt"] = attempt
                response = None
                observation = None
                identity = None
                identity_current_bytes = 0
                pump_task = None
                protocol_metrics.clear()
                last_upstream_activity = None

                def record_activity():
                    nonlocal last_upstream_activity
                    last_upstream_activity = time.monotonic()
                    proxy_self._touch_stream(connection_id)

                def track_identity_bytes():
                    nonlocal identity_current_bytes, identity
                    try:
                        size = identity.summary()['mapping_bytes'] if identity is not None else 0
                    except Exception:
                        identity_summary['failure_reason'] = 'identity_transform_error'
                        if identity_mode == 'stabilize':
                            raise IdentityNormalizationError('identity_transform_error') from None
                        # Observation must fail open, including its diagnostics.
                        try:
                            identity.close()
                        except Exception:
                            pass
                        identity = None
                        size = 0
                    proxy_self.responses_item_identity_mapping_bytes = (
                        getattr(proxy_self, 'responses_item_identity_mapping_bytes', 0) + size - identity_current_bytes)
                    identity_current_bytes = size

                try:
                    if identity_mode != 'off':
                        try:
                            identity = ResponsesItemIdentity(mode=identity_mode, max_frame_bytes=PER_PENDING_EVENT)
                        except Exception:
                            identity_summary['failure_reason'] = 'identity_transform_error'
                            if identity_mode == 'stabilize':
                                raise IdentityNormalizationError('identity_transform_error') from None
                    req = proxy_self.client.build_request("POST", current_url, json=body, headers=current_headers)
                    body_bytes_size = len(req.content)
                    async with aclosing(_await_with_heartbeat(
                        inference_call(proxy_self.client.send(req, stream=True), 'copilot', api_type, model=model, endpoint=current_endpoint.name, stream=True), HEARTBEAT
                    )) as pending_headers:
                        async for kind, payload in pending_headers:
                            if kind == "heartbeat":
                                yield wire_output.heartbeat(payload)
                            else:
                                response = payload
                                record_activity()
                                proxy_self._note_stream_headers(connection_id)
                                protocol_metrics['http_version'] = transport_details(None, http_version=getattr(response, 'http_version', 'unknown'))['http_version']
                                # Record whatever the TLS ALPN actually negotiated for this
                                # socket. This is the authoritative signal: "the CDN is
                                # serving HTTP/2" vs "CDN downgraded us to HTTP/1.1 despite
                                # h2=True". Kept as a lightweight scalar so /stats can
                                # surface it without another round trip.
                                try:
                                    proxy_self.last_negotiated_http_version = response.http_version
                                except Exception:  # noqa: BLE001
                                    pass

                    # 早期 content-type 校验：即使 status 是 200，Cloudflare "Just a
                    # moment" 挑战页也会返 text/html。之前 pump 会把 HTML 原字节透传
                    # 给客户端 SSE 消费者，客户端 SDK 解析失败自己报 "HTML error page"。
                    # 现在同 status>=400 分支合并成一条 HTML 路径，都触发软熔断。
                    upstream_ct = response.headers.get("content-type", "") if response is not None else ""
                    if response.status_code >= 400 or invalid_stream_type(upstream_ct):
                        error_body = await _bounded_error_body(response)
                        try:
                            error_text = error_body.decode("utf-8") if isinstance(error_body, bytes) else str(error_body)
                        except Exception:
                            error_text = ""
                        # Streaming HTTP 200 is already committed; convert this to an
                        # explicit SSE error in the local exception handler below.
                        if not sent_any_chunk and proxy_self._is_unsupported_model_error(response.status_code, error_text):
                            await end_current_request(success=False, is_client_error=True)
                            raise _UnsupportedModelError(f"{response.status_code}: {error_text[:200]}")

                        # 401 按来源分类：stateful 请求的 401 是 request-scoped，
                        # 不该把整个账户熔断（见 _classify_upstream_failure）。
                        # 只在下面真正 end_current_request 时才记账 —— 中间的剥离
                        # 分支与 auth repair 分支都会 continue 跳过它。
                        is_client_error = proxy_self._classify_upstream_failure(
                            response.status_code, request_is_stateful=is_stateful)
                        # 规范化（HTML 不透传给客户端；JSON 直接用；带 upstream_ids）
                        upstream_detail = _build_upstream_error_detail(
                            response.status_code, error_text, "Copilot", current_endpoint.name,
                            content_type=upstream_ct,
                            upstream_headers=response.headers,
                            lb_request_id=request_id,
                        )
                        is_client_error = is_client_error or _request_local_rejection(upstream_detail)
                        # 日志只记状态码与是否 HTML，不带上游正文
                        is_html = upstream_detail.get("error", {}).get("code") == "upstream_html_error"
                        if is_html:
                            ids = upstream_detail["error"].get("upstream_ids") or {}
                            proxy_self._apply_html_cooldown(current_endpoint, api_type, response.status_code, upstream_ids=ids)
                        logger.error(
                            "Copilot stream request rejected (%s)", response.status_code
                        )
                        # 上游拒绝本请求携带的 opaque state。两类：item id 归属对不上，
                        # 或 encrypted_content blob 解不开（实测是两级独立校验，见
                        # _classify_opaque_state_rejection）。安全性：这是 4xx 明确拒绝
                        # 且 not sent_any_chunk，尚未提交任何 SSE 帧，符合
                        # RESILIENCE.md 的 POST replay 约束。预算由 recovery 显式持有。
                        opaque_kind = None
                        if not sent_any_chunk:
                            opaque_kind = recovery.observe(
                                proxy_self._classify_opaque_state_rejection(
                                    response.status_code, error_text))
                        # 循环不变量：**每一个 continue 都必须留下一轮来消费修好的请求**。
                        # 端点切换类的三处（5xx / PoolTimeout / 网络错误）本来就带
                        # `attempt < max_retries - 1`；原地修复类（恢复 rung、auth
                        # repair）过去靠「剥离幂等 + auth 限死 attempt == 0」凑出上限 2，
                        # 恰好留一轮。rung 提到 2 级并把 auth 与 attempt 解耦后那个巧合
                        # 没了：原地修复能吃满 3 轮，而循环体就是生成器体的最后一段，
                        # 耗尽即**静默结束**（下游 HTTP 200 + 0 字节，正是第 14 节里会
                        # 毒化会话的无终端断流）。所以显式带上同一条守卫。
                        repair_budget_left = attempt < max_retries - 1
                        if opaque_kind is not None:
                            if opaque_kind == "orphaned_id":
                                proxy_self.orphaned_item_id_events["detected"] = (
                                    proxy_self.orphaned_item_id_events.get("detected", 0) + 1)
                            rung = recovery.try_next_rung(body) if repair_budget_left else None
                            if rung == "strip_input_item_ids":
                                # 事后还能剥到 id ⇒ 主动剥离漏了一个通道，真金丝雀
                                proxy_self.orphaned_item_id_events["recovered"] = (
                                    proxy_self.orphaned_item_id_events.get("recovered", 0) + 1)
                            if rung:
                                logger.warning(
                                    "[Copilot] upstream rejected opaque state (%s); applied %s "
                                    "and retrying (rung %d/%d, endpoint=%s request_id=%s)",
                                    opaque_kind, rung, recovery.rungs_fired,
                                    _OpaqueStateRecovery.MAX_RUNGS, current_endpoint.name,
                                    request_id,
                                )
                                # 与 401 auth repair 同形：同 endpoint、同 lease、只改
                                # body 后原地重试，因此不 end_current_request（loop 头
                                # 不会重新 start，提前 end 会让下一轮跑在无 lease 状态）。
                                continue
                            recovery.note_exhausted(opaque_kind)
                            if opaque_kind == "orphaned_id":
                                proxy_self.orphaned_item_id_events["unrecoverable"] = (
                                    proxy_self.orphaned_item_id_events.get("unrecoverable", 0) + 1)
                            logger.error(
                                "[Copilot] opaque-state rejection (%s) with no recovery step "
                                "left after %d rung(s)%s; client must rebuild the conversation "
                                "(request_id=%s)", opaque_kind, recovery.rungs_fired,
                                "" if repair_budget_left else " (retry budget spent first)",
                                request_id,
                            )
                            if not is_html:
                                # 与非流式那处的 elif 对称：HTML 挑战页自带
                                # upstream_html_error 诊断语义，不能被覆盖掉。
                                proxy_self._mark_opaque_state_exhausted(
                                    upstream_detail, opaque_kind, recovery.rungs_fired)
                        # opaque-state 拒绝不喂 auth repair：刷 session token 对它注定
                        # 无用（实测轮换不使 opaque state 失效），只会白打一次上游并把
                        # orphan 计数器翻倍。auth_repaired 是**每请求一次**且与 attempt
                        # 解耦 —— 恢复分支的 continue 会推进 attempt，旧守卫
                        # `attempt == 0` 会让紧随其后的真 token 过期拿不到那次修复。
                        if (response.status_code == 401 and not auth_repaired
                                and not sent_any_chunk and recovery.last_kind is None
                                and repair_budget_left):
                            try:
                                await proxy_self.get_session_token(current_endpoint, force=True)
                                auth_repaired = True
                                # 401 auth repair 保留同一 lease（RESILIENCE.md：single auth retry
                                # 不 open circuit）；仅重建 headers。stream=True 保留 Accept:
                                # text/event-stream；has_image_cached 避免每次重扫。
                                current_headers = await proxy_self._build_headers(current_endpoint, has_image_cached, stream=True)
                                continue
                            except Exception as he:
                                logger.warning("Copilot stream auth repair failed: %s", type(he).__name__)
                        if response.status_code == 401:
                            proxy_self._note_upstream_401(
                                "request" if is_client_error else "endpoint")
                        await end_current_request(success=False, is_client_error=is_client_error)

                        if _retry_rejected_response(response, attempt, max_retries) and not sent_any_chunk:
                            logger.warning(f"[Copilot] {current_endpoint.name} returned {response.status_code}, retrying stream...")
                            await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                            new_endpoint = proxy_self._select_endpoint(model, api_type, pinned=stateful_pin,
                                                                 session_key=session_key, tried=tried, body=body)
                            # stateful 请求且 pinned 已 unavailable → new_endpoint 为 None → 跳过 retry
                            if is_stateful and new_endpoint is None:
                                proxy_self._note_stateful_pin("http_5xx")
                                logger.warning(
                                    f"[Copilot] stateful request pinned to {current_endpoint.name} "
                                    f"but endpoint unavailable after {response.status_code}; failing fast"
                                )
                            if new_endpoint:
                                current_endpoint = new_endpoint
                                try:
                                    current_headers = await proxy_self._build_headers(current_endpoint, proxy_self._has_image(body), stream=True)
                                except Exception as he:
                                    logger.error(f"[Copilot] header build during retry failed: {he}")
                                    yield _sse_terminal_error(api_type, "upstream_header_build_failed", str(he))
                                    return
                                current_url = f"{current_endpoint.session_base_url}/{'responses' if api_type == 'responses' else 'chat/completions'}"
                                rejection = await start_current_request(current_endpoint)
                                if rejection is not None:
                                    _emit_stream_end('capability_rejected', logging.WARNING,
                                                     account_neutral=True, terminal_valid=False)
                                    yield rejection
                                    return
                                continue

                        _account_terminal_http_error(proxy_self,current_endpoint,model,start_time,api_type,response)
                        yield _sse_terminal_from_upstream_detail(
                            api_type, upstream_detail, metadata=_sse_error_metadata()
                        )
                        _emit_stream_end(
                            "upstream_http_error",
                            logging.WARNING,
                            upstream_status=response.status_code,
                        )
                        return

                    def own_pump(task, owned_queue):
                        nonlocal pump_task, queue
                        pump_task, queue = task, owned_queue
                    queue = None
                    observation = _SSEObservation(api_type)
                    def queue_full():
                        proxy_self.stream_pump_queue_full_events_total += 1
                    async with aclosing(_framed_sse(
                        response, on_pump=own_pump, metrics=protocol_metrics, on_activity=record_activity,
                        on_queue_full=queue_full,
                    )) as frames:
                        async for frame in frames:
                            if frame is None:
                                yield wire_output.heartbeat(HEARTBEAT)
                                continue
                            sent_any_chunk = True
                            chunks_yielded_count += 1
                            proxy_self._note_stream_content(connection_id)
                            output_frame = frame
                            rewritten_size = 0
                            if identity is not None:
                                try:
                                    output_frame = identity.transform(frame)
                                    track_identity_bytes()
                                except Exception as exc:
                                    _preserve_identity_failure_usage(observation, frame)
                                    if identity_mode == 'stabilize':
                                        if isinstance(exc, IdentityNormalizationError):
                                            raise
                                        raise IdentityNormalizationError('identity_transform_error') from None
                                    # An observer implementation failure must not change serving.
                                    identity_summary['failure_reason'] = 'identity_transform_error'
                                    try:
                                        identity.close()
                                    except Exception:
                                        pass
                                    identity = None
                                    track_identity_bytes()
                            if output_frame is not frame:
                                rewritten_size = len(output_frame)
                                try:
                                    _STREAM_BUFFER_BUDGET.acquire(rewritten_size)
                                except _LocalStreamLimit:
                                    _preserve_identity_failure_usage(observation, frame)
                                    raise IdentityNormalizationError('identity_mapping_limit') from None
                            try:
                                observation.observe(output_frame)
                                first_event_name = observation.first_event
                                last_event_name = observation.last_event
                                saw_completion = observation.terminal is not None
                                input_tokens = observation.input_tokens
                                output_tokens = observation.output_tokens
                                stream_state.update(
                                    chunks_yielded=chunks_yielded_count,
                                    first_event=first_event_name, last_event=last_event_name,
                                    saw_completion=saw_completion, sent_any_chunk=sent_any_chunk,
                                    input_tokens=input_tokens, output_tokens=output_tokens,
                                )
                                if observation.terminal:
                                    success = observation.outcome == "completed"
                                    # Settle before offering the terminal: clients may stop
                                    # immediately at it. Later transport close is cleanup,
                                    # not a second generation outcome or replay trigger.
                                    # Upstream accepted the stream and then declared this
                                    # generation failed: the body may be the cause, so a
                                    # resend of the same body is not a new health signal.
                                    await end_current_request(success=success, is_client_error=observation.neutral or observation.outcome == "incomplete",
                                                              payload_scoped=observation.terminal == "failed")
                                    if success:
                                        # 恢复只有走到合法终端事件才算成功：上游接受了改写
                                        # 后的请求但流仍被截断，不能记 succeeded（否则
                                        # succeeded 会变成「上游收下了」而不是「用户拿到了」）。
                                        recovery.note_succeeded()
                                    _record_observation_usage(proxy_self,current_endpoint,model,start_time,observation)
                                    _emit_stream_end(observation.terminal, logging.INFO if success else logging.WARNING,
                                                     terminal_valid=True, account_neutral=observation.neutral,
                                                     upstream_error_code=observation.upstream_error_code,
                                                     upstream_error_type=observation.upstream_error_type,
                                                     payload_fingerprint=request_lease["lease"].payload_fingerprint
                                                     if request_lease.get("lease") is not None else None)
                                    note_content_offered(observation.frame_has_content)
                                    yield wire_output.frame(output_frame)
                                    return
                                note_content_offered(observation.frame_has_content)
                                yield wire_output.frame(output_frame)
                            finally:
                                if rewritten_size:
                                    _STREAM_BUFFER_BUDGET.release(rewritten_size)
                    proxy_self.stream_truncated_no_completion_total += 1
                    proxy_self._record_truncation(model, api_type)
                    await end_current_request(success=False)
                    yield _sse_terminal_error(
                        api_type, "upstream_truncated", "Upstream ended without a valid terminal; cause undetermined",
                        metadata=_sse_error_metadata())
                    _emit_stream_end("truncated", logging.ERROR, terminal_valid=False)
                    return

                except IdentityNormalizationError as e:
                    identity_summary['failure_reason'] = e.reason
                    await end_current_request(success=False, is_client_error=True)
                    yield _sse_terminal_error(api_type, e.reason,
                        "Response message identity could not be safely normalized; generation was not replayed.",
                        metadata=_sse_error_metadata())
                    _emit_stream_end(e.reason, logging.WARNING, account_neutral=True, terminal_valid=False)
                    return

                except (_LocalStreamLimit, _LocalObserverError) as e:
                    note_local_terminal(e.code)
                    await end_current_request(success=False, is_client_error=True)
                    yield _sse_terminal_error(api_type, e.code, str(e), metadata=_sse_error_metadata())
                    _emit_stream_end("local_resource_limit" if isinstance(e, _LocalStreamLimit) else "local_observer_error",
                                     logging.WARNING, account_neutral=True, terminal_valid=False)
                    return

                except _UnsupportedModelError as e:
                    # HTTP 200 has already started, so transparent provider fallback is
                    # impossible here. Return an explicit SSE error instead of crashing.
                    await end_current_request(success=False, is_client_error=True)
                    yield _sse_terminal_error(api_type, "unsupported_model", str(e),
                                              metadata=_sse_error_metadata())
                    _emit_stream_end("unsupported_model", logging.WARNING,
                                      reason=str(e)[:200])
                    return
                except httpx.PoolTimeout as e:
                    note_exception(e)
                    proxy_self.pool_timeout_total += 1
                    log_msg, sse_msg, pt_fields = await proxy_self._describe_pool_timeout(
                        current_endpoint.name, e,
                        endpoint=current_endpoint, request_id=request_id,
                        attempt=attempt, api_type=api_type, model=model,
                    )
                    logger.warning(log_msg, extra={"kind": "copilot_pool_timeout",
                                                    "connection_id": connection_id,
                    **protocol_metrics,
                                                    **pt_fields})
                    error_detail = sse_msg
                    await end_current_request(success=False, is_client_error=True)

                    single_endpoint = len(proxy_self.load_balancer.endpoints) <= 1

                    if (
                        response is None and not sent_any_chunk
                        and attempt < max_retries - 1
                        and not single_endpoint
                    ):
                        await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                        new_endpoint = proxy_self._select_endpoint(model, api_type, pinned=stateful_pin,
                                                                 session_key=session_key, tried=tried, body=body)
                        if is_stateful and new_endpoint is None:
                            proxy_self._note_stateful_pin("pool_acquire_timeout")
                            logger.warning(
                                f"[Copilot] stateful request pinned to {current_endpoint.name} "
                                f"but endpoint unavailable after PoolTimeout; failing fast"
                            )
                        if new_endpoint:
                            current_endpoint = new_endpoint
                            try:
                                current_headers = await proxy_self._build_headers(current_endpoint, has_image_cached, stream=True)
                            except Exception as he:
                                logger.error(f"[Copilot] header build during retry failed: {he}")
                                yield _sse_terminal_error(api_type, "upstream_header_build_failed", str(he),
                                                          metadata=_sse_error_metadata())
                                _emit_stream_end("header_build_failed", logging.ERROR,
                                                  reason=str(he)[:200])
                                return
                            current_url = f"{current_endpoint.session_base_url}/{'responses' if api_type == 'responses' else 'chat/completions'}"
                            rejection = await start_current_request(current_endpoint)
                            if rejection is not None:
                                _emit_stream_end('capability_rejected', logging.WARNING,
                                                 account_neutral=True, terminal_valid=False)
                                yield rejection
                                return
                            continue

                    yield _sse_terminal_error(api_type, "pool_acquire_timeout", error_detail,
                                              metadata=_sse_error_metadata())
                    _emit_stream_end("pool_acquire_timeout", logging.WARNING,
                                      pool_saturated=proxy_self.pool_timeout_saturated_total,
                                      upstream_stall=proxy_self.pool_timeout_upstream_stall_total,
                                      classification=pt_fields.get("classification"),
                                      probe_ok=(pt_fields.get("upstream_probe") or {}).get("ok"),
                                      httpx_active=(pt_fields.get("httpx_pool") or {}).get("active"),
                                      httpx_total=(pt_fields.get("httpx_pool") or {}).get("total"))
                    return
                except (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout,
                        httpx.ConnectError, httpx.RemoteProtocolError,
                        httpx.ReadError, httpx.WriteError) as e:
                    note_exception(e)
                    protocol_metrics.update(transport_details(e, http_version=protocol_metrics.get('http_version', 'unknown')))
                    protocol_metrics['upstream_headers_received'] = response is not None
                    protocol_metrics['upstream_idle_seconds'] = (round(time.monotonic() - last_upstream_activity, 6)
                                                                if last_upstream_activity is not None else None)
                    is_read_timeout = isinstance(e, httpx.ReadTimeout)
                    if is_read_timeout:
                        # Independent counter so `read=None` regressions become
                        # visible before users notice. With the default POOL_READ_TIMEOUT
                        # of None this should stay at 0.
                        proxy_self.stream_read_timeout_total += 1
                    # Even non-PoolTimeout network errors deserve rich context so an
                    # AKS log query can distinguish "one bad DNS lookup" from "the
                    # whole pod is losing egress." We reuse the httpx pool + upstream
                    # probe surface produced for PoolTimeout diagnostics.
                    httpx_pool_snapshot = proxy_self._httpx_pool_stats()
                    probe_snapshot = await proxy_self._probe_upstream_connect(current_endpoint)
                    probe_str = proxy_self._format_probe(probe_snapshot)
                    error_detail = (
                        f"{type(e).__name__}: Upstream request could not complete; execution may have occurred. "
                        f"(connection_id={connection_id} chunks_yielded={chunks_yielded_count} "
                        f"first_event={first_event_name} last_event={last_event_name} "
                        f"{probe_str})"
                    )
                    logger.error(
                        f"[Copilot] stream network error on {current_endpoint.name}: {error_detail}",
                        extra={
                            "kind": "copilot_stream_network_error",
                            "endpoint": current_endpoint.name,
                            "request_id": request_id,
                            "attempt": attempt,
                            "api_type": api_type,
                            "model": model,
                            "connection_id": connection_id,
                    **protocol_metrics,
                            "exc_type": type(e).__name__,
                            "error_origin": "transport",
                            "chunks_yielded": chunks_yielded_count,
                            "first_event": first_event_name,
                            "last_event": last_event_name,
                            "sent_any_chunk": sent_any_chunk,
                            "httpx_pool": httpx_pool_snapshot,
                            "upstream_probe": probe_snapshot,
                        },
                    )
                    # 先退休连接，再决定是否重试：REFUSED_STREAM 是**连接**层面的
                    # 声明，在同一条连接上重试必然再被拒。2026-10-17 实测
                    # 685→689 / 695→699 / 697→701 三对，就是这么来的。
                    if _protocol_evidence_retires_connection(e):
                        proxy_self._retire_h2_connection('refused_stream')

                    await end_current_request(success=False,
                                              is_client_error=_graceful_shutdown_failure(e),
                                              failure_scope=_copilot_failure_scope(exception=e))

                    # POST replay 只在 connect/pool 类瞬时失败允许（不 replay read/write timeout、协议错）
                    # 且 response 必须是 None（未拿到任何响应字节）
                    if response is None and not sent_any_chunk and _may_replay_transport(e, attempt, max_retries):
                        await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 0.25))
                        new_endpoint = proxy_self._select_endpoint(model, api_type, pinned=stateful_pin,
                                                                 session_key=session_key, tried=tried, body=body)
                        if is_stateful and new_endpoint is None:
                            proxy_self._note_stateful_pin("network_error")
                            logger.warning(
                                f"[Copilot] stateful request pinned to {current_endpoint.name} "
                                f"but endpoint unavailable after network error; failing fast"
                            )
                        if new_endpoint:
                            current_endpoint = new_endpoint
                            try:
                                current_headers = await proxy_self._build_headers(current_endpoint, has_image_cached, stream=True)
                            except Exception as he:
                                logger.error(f"[Copilot] header build during retry failed: {he}")
                                yield _sse_terminal_error(api_type, "upstream_header_build_failed", str(he),
                                                          metadata=_sse_error_metadata())
                                _emit_stream_end("header_build_failed", logging.ERROR,
                                                  reason=str(he)[:200])
                                return
                            current_url = f"{current_endpoint.session_base_url}/{'responses' if api_type == 'responses' else 'chat/completions'}"
                            rejection = await start_current_request(current_endpoint)
                            if rejection is not None:
                                _emit_stream_end('capability_rejected', logging.WARNING,
                                                 account_neutral=True, terminal_valid=False)
                                yield rejection
                                return
                            continue

                    yield _sse_terminal_error(api_type, "upstream_network_error", error_detail,
                                              metadata=_sse_error_metadata())
                    _emit_stream_end("network_error", logging.ERROR,
                                      exc_type=type(e).__name__,
                                      read_timeout=is_read_timeout)
                    return

                except Exception as e:
                    note_exception(e)
                    error_detail = f"{type(e).__name__}: Upstream request could not complete; execution may have occurred."
                    logger.error(f"[Copilot] stream error: {error_detail}")
                    await end_current_request(success=False)
                    yield _sse_terminal_error(api_type, "upstream_error", error_detail,
                                              metadata=_sse_error_metadata())
                    _emit_stream_end("internal_error", logging.ERROR,
                                      exc_type=type(e).__name__)
                    return

                finally:
                    try:
                        if identity is not None:
                            summary = identity.summary()
                            for key in ('drift_items', 'rewritten_frames', 'mapped_items', 'aliases', 'unsupported_events'):
                                identity_summary[key] = identity_summary.get(key, 0) + summary.get(key, 0)
                            identity_summary['peak_mapping_bytes'] = max(
                                identity_summary.get('peak_mapping_bytes', 0), summary.get('peak_mapping_bytes', 0))
                            for key in ('failure_reason', 'unsupported_reason'):
                                if summary.get(key):
                                    identity_summary[key] = summary[key]
                    except Exception:
                        identity_summary['failure_reason'] = 'identity_transform_error'
                    finally:
                        try:
                            if identity is not None:
                                identity.close()
                        except Exception:
                            identity_summary['failure_reason'] = 'identity_transform_error'
                        proxy_self.responses_item_identity_mapping_bytes = (
                            getattr(proxy_self, 'responses_item_identity_mapping_bytes', 0) - identity_current_bytes)
                        identity_current_bytes = 0
                    timing_end_stream()
                    note_stream_end(observation)
                    _record_observation_usage(proxy_self,current_endpoint,model,start_time,observation)
                    await _finish_cleanup(_close_stream_resources(pump_task, response))

            # 结构性兜底：按上面的不变量（每个 continue 都要求 attempt < max_retries - 1）
            # 最后一轮不可能 continue，所以这里**不可达**。留着是因为一旦后人加一个忘了
            # 带守卫的 continue，代价是「下游 HTTP 200 + 0 字节、无终端事件」—— 那是静默
            # 故障，还会按第 14 节的机制把客户端会话毒化。宁可多一条明确错误。回归测试
            # 通过把 MAX_RUNGS 调高来验证这条不变量对最可能的未来改动仍然成立。
            if not stream_state["terminal_emitted"]:
                proxy_self.stream_retry_budget_exhausted_total += 1
                await end_current_request(success=False, is_client_error=True)
                yield _sse_terminal_error(
                    api_type, "retry_budget_exhausted",
                    "Copilot retry budget was consumed by in-place repairs without producing a "
                    "final upstream response. Nothing was replayed after any content was sent.",
                    metadata=_sse_error_metadata())
                _emit_stream_end("retry_budget_exhausted", logging.ERROR, terminal_valid=False)

        # X-Request-Id / OpenAI-Request-Id: Codex-rs reads these headers even
        # when the SSE body never reaches the client (e.g. upstream 5xx during
        # header phase). Set them on the HTTP response envelope so a Codex
        # user's error surfaces the ID one way or another.
        response_headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
        response_headers.update(_request_id_response_headers(request_id))
        return _LifecycleStreamingResponse(
            _LifecycleAsyncIterator(stream_generator(), release_abandoned_request),
            media_type="text/event-stream",
            headers=response_headers,
        )

    def get_stats(self) -> dict:
        gs = self.global_stats
        uptime = time.time() - gs.start_time
        endpoints_stats = []
        now_ts = time.time()
        for ep in self.load_balancer.endpoints:
            endpoints_stats.append({
                "name": ep.name,
                "active_requests": ep.active_requests,
                "total_requests": ep.total_requests,
                "total_errors": ep.total_errors,
                "successful_requests": ep.successful_requests,
                "error_rate": round(ep.total_errors / ep.total_requests * 100, 2) if ep.total_requests > 0 else 0,
                "circuit_open": ep.circuit_open,
                **self.load_balancer.resilience_stats(ep),
                "total_input_tokens": ep.total_input_tokens,
                "total_output_tokens": ep.total_output_tokens,
                "total_cache_creation_tokens": ep.total_cache_creation_tokens,
                "total_cache_read_tokens": ep.total_cache_read_tokens,
                "total_tokens": ep.total_input_tokens + ep.total_output_tokens,
                "avg_response_time_ms": round(ep.total_response_time / ep.successful_requests * 1000, 1) if ep.successful_requests > 0 else 0,
                "model_stats": {model:copilot_cost_view(values) for model,values in ep.model_stats.items()},
                "models": ep.models,  # 用 'models' 区别于 Azure 的 'deployments'
                "session_token_expires_at": ep.session_token_expires_at,
                # HTML 软熔断诊断字段
                "upstream_html_events_total": ep.upstream_html_events_total,
                "html_soft_cooldown_active": ep.html_soft_cooldown_until > now_ts,
                "html_soft_cooldown_remaining_seconds": max(0.0, ep.html_soft_cooldown_until - now_ts),
            })
        total_active = sum(ep.active_requests for ep in self.load_balancer.endpoints)
        costs=copilot_cost_summary(model for ep in endpoints_stats for model in ep["model_stats"].values())
        return {
            "pricing": copilot_pricing_metadata(),
            "global": {
                **costs,
                "uptime_seconds": round(uptime, 1),
                "total_requests": gs.total_requests,
                "total_errors": gs.total_errors,
                "total_input_tokens": gs.total_input_tokens,
                "total_output_tokens": gs.total_output_tokens,
                "total_cache_creation_tokens": gs.total_cache_creation_tokens,
                "total_cache_read_tokens": gs.total_cache_read_tokens,
                "total_tokens": gs.total_input_tokens + gs.total_output_tokens,
                "avg_response_time_ms": round(gs.total_response_time / gs.successful_requests * 1000, 1) if gs.successful_requests > 0 else 0,
                "requests_per_minute": round(gs.total_requests / (uptime / 60), 2) if uptime > 0 else 0,
            },
            "pool": {
                "active_requests": total_active,
                "max_connections": self.POOL_MAX_CONNECTIONS,
                "max_keepalive_connections": self.POOL_MAX_KEEPALIVE,
                "read_timeout_seconds": self.POOL_READ_TIMEOUT,
                "acquire_timeout_seconds": self.POOL_ACQUIRE_TIMEOUT,
                "pool_timeout_total": self.pool_timeout_total,
                "pool_timeout_saturated_total": self.pool_timeout_saturated_total,
                "pool_timeout_upstream_stall_total": self.pool_timeout_upstream_stall_total,
                "stream_truncated_no_completion_total": self.stream_truncated_no_completion_total,
                "stream_truncated_no_completion_by_model": {
                    f"{model}|{api_type}": count
                    for (model, api_type), count in self.stream_truncated_no_completion_by_model.items()
                },
                "stream_read_timeout_total": self.stream_read_timeout_total,
                "stream_prefirst_content_stall_total": self.stream_prefirst_content_stall_total,
                "stream_pump_queue_full_events_total": self.stream_pump_queue_full_events_total,
                "stream_high_watermark": COPILOT_STREAM_HIGH_WATERMARK,
                "stream_connections_active": len(self._stream_connections),
                "utilization_pct": round(total_active / self.POOL_MAX_CONNECTIONS * 100, 1) if self.POOL_MAX_CONNECTIONS > 0 else 0,
                # HTTP/2 三态说明：
                #   http2_requested=True + http2_enabled=True + last=HTTP/2 → 完全达成
                #   http2_requested=True + http2_enabled=False → 装的 h2 包缺失
                #   http2_requested=True + http2_enabled=True + last=HTTP/1.1 → CDN 拒了
                #   http2_requested=False → 未 opt-in
                "http2_requested": self.HTTP2_REQUESTED,
                "http2_enabled": self.HTTP2_ENABLED,
                "h2_package_available": self.H2_PACKAGE_AVAILABLE,
                "h2_package_version": self.H2_PACKAGE_VERSION,
                "last_negotiated_http_version": self.last_negotiated_http_version,
                # 请求头版本（写死值 + env 是否覆盖了默认；OPS 排查"是不是我改了 env"最快）
                "editor_version": COPILOT_EDITOR_VERSION,
                "editor_plugin_version": COPILOT_EDITOR_PLUGIN_VERSION,
                "user_agent": COPILOT_USER_AGENT,
                # HTML 软熔断相关
                "upstream_html_events_total": self.upstream_html_events_total,
                "html_soft_cooldown_seconds": COPILOT_HTML_SOFT_COOLDOWN,
            },
            "endpoints": endpoints_stats,
        }


# ==================== Copilot Token File Helpers ====================

def _copilot_local_auth_path(name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return COPILOT_AUTH_DIR / f"copilot-auth-{safe}.json"


_COPILOT_ENV_REF = re.compile(r"^\s*\$\{([^}]+)\}\s*$")


def _read_token_from_file(path: Path) -> Optional[str]:
    try:
        data = json.loads(path.read_text())
        return data.get("github_token") or data.get("githubToken")
    except Exception as e:
        logger.warning(f"[Copilot] failed to read {path}: {e}")
        return None


def resolve_github_token(endpoint_cfg: dict) -> tuple:
    """按优先级解析 GitHub long-lived OAuth token，并返回 (token, source_dict)。

    source_dict 记录可重读的来源，供运行时 reload_github_token 配合 K8s Secret rotation 使用：
      - {"type":"env","key":"GITHUB_COPILOT_TOKEN_1"}     # config 里写 ${ENV}
      - {"type":"file","path":"..."}                       # 本项目或 copilot-lb 缓存文件
      - {"type":"literal"}                                  # config 里写死的明文（无法运行时重读）

    优先级：
      1) config.yaml 的 github_token（${ENV} 或明文）
      2) 本项目 device-flow 缓存 ~/.config/databricks-claude-lb/copilot-auth-<name>.json
      3) 兼容 copilot-lb 已有缓存 ~/.config/copilot-lb/auth.json
    """
    name = endpoint_cfg.get("name", "default")
    raw = endpoint_cfg.get("github_token")

    # 1) config 显式
    if raw and isinstance(raw, str) and raw.strip():
        m = _COPILOT_ENV_REF.match(raw)
        if m:
            env_key = m.group(1)
            token = os.environ.get(env_key, "").strip()
            if token:
                logger.info(f"[Copilot] resolved token for '{name}' from env ${{{env_key}}}")
                return token, {"type": "env", "key": env_key}
            # 显式声明了 ${ENV} 却没解析出来 —— 下面会静默回退到本地缓存文件。
            # 在 K8s 里那个目录正是 copilot-cache secret 的挂载点，所以运维很可能
            # 以为在用刚 rotate 的 Secret，实际跑的是缓存里的旧 token。回退本身是
            # 有意的（提供韧性），但必须留下痕迹，否则这是一次无声的凭证替换。
            logger.warning(
                "[Copilot] endpoint '%s' declares github_token=${%s} but that env var is "
                "unset/empty; falling back to cached credentials. If you rotated a Secret, "
                "this means the new value is NOT in use.", name, env_key,
            )
        else:
            unresolved = [k for k in re.findall(r'\$\{([^}]+)\}', raw)
                          if not os.environ.get(k, "").strip()]
            token = expand_env_vars(raw).strip()  # 支持嵌入式 ${X} 兼容
            if unresolved and token:
                # 嵌入式引用未解析 → 这里会返回一个**残缺**的 token，上游必 401 而
                # 且毫无线索。不改行为（可能是有意的模板），但要说出来。
                logger.warning(
                    "[Copilot] endpoint '%s' github_token contains unresolved env "
                    "reference(s) %s; the resulting credential is incomplete and will "
                    "likely be rejected upstream.", name, unresolved,
                )
            if token:
                return token, {"type": "literal"}

    # 2) 本项目缓存
    local = _copilot_local_auth_path(name)
    if local.exists():
        tok = _read_token_from_file(local)
        if tok:
            logger.info(f"[Copilot] resolved token for '{name}' from {local}")
            return tok, {"type": "file", "path": str(local)}

    # 3) copilot-lb 兼容
    if COPILOT_LEGACY_AUTH_FILE.exists():
        tok = _read_token_from_file(COPILOT_LEGACY_AUTH_FILE)
        if tok:
            logger.info(f"[Copilot] resolved token for '{name}' from {COPILOT_LEGACY_AUTH_FILE}")
            return tok, {"type": "file", "path": str(COPILOT_LEGACY_AUTH_FILE)}

    raise RuntimeError(
        f"No GitHub token resolved for Copilot endpoint '{name}'. "
        f"Provide config.github_copilot.endpoints[].github_token, "
        f"or run: python main.py --copilot-login --endpoint {name}"
    )


def reload_github_token(endpoint: "CopilotEndpoint") -> bool:
    """从 endpoint.token_source 重新读取 long-lived token。

    返回 True 表示读到了 *新* token（与当前不同）；False 表示无变化或源不可重读。
    用途：
      - K8s Secret rotation：mounted secret 文件被 kubelet 异步同步后，调用这个能拿到新值
      - 运维更新 env 后调 /admin/copilot/reload 触发重读（虽然 env 在 Pod 启动后通常不变，但兼容 sidecar 注入器场景）
    """
    src = endpoint.token_source or {}
    new_token: Optional[str] = None
    if src.get("type") == "env":
        new_token = os.environ.get(src.get("key", ""), "").strip() or None
    elif src.get("type") == "file":
        path = src.get("path")
        if path:
            new_token = _read_token_from_file(Path(path))
    # type=literal 无源可重读
    if not new_token:
        return False
    if new_token == endpoint.github_token:
        return False
    endpoint.github_token = new_token
    endpoint.token_reload_total += 1
    logger.info(f"[Copilot] long-lived token reloaded for '{endpoint.name}' from {src.get('type')}")
    return True


def save_copilot_auth(name: str, github_token: str) -> Path:
    COPILOT_AUTH_DIR.mkdir(parents=True, exist_ok=True)
    path = _copilot_local_auth_path(name)
    payload = {"github_token": github_token, "saved_at": int(time.time())}
    path.write_text(json.dumps(payload, indent=2))
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)  # 0600
    except Exception:
        pass
    return path


# ==================== Config ====================

def expand_env_vars(value: str) -> str:
    pattern = r'\$\{([^}]+)\}'
    def replace(match):
        return os.getenv(match.group(1), "")
    return re.sub(pattern, replace, value)


def resolve_credential(value, *, field: str) -> str:
    """Expand `${ENV}` in a credential, refusing to produce a blank one.

    `expand_env_vars` substitutes a missing variable with the empty string, and
    nothing downstream rejects an empty token: the endpoint is built, logged as
    «Loaded» and counted in `/config/effective`, and the only symptom is 401s
    from the upstream with nothing pointing at the typo. That was harmless while
    every credential sat inline — there was no reference to get wrong — but once
    they live in a Secret, one misspelled variable name is the expected failure
    mode, so it has to be loud and early instead of silent and remote.

    A **literal** empty value is still fine: `auth.api_key` is absent in
    multi-tenant configs. Only a reference that resolves to nothing is an error,
    which is what keeps an all-inline config loading byte-for-byte unchanged.

    `field` names the config path (and, for endpoints, which one) because that
    plus the variable name is the whole repair instruction. Neither is secret;
    the resolved value is never included, not even the parts that did resolve.

    The Copilot token path deliberately does **not** use this: it falls back to
    the mounted credential cache and already warns that the rotated Secret is
    not in use. That is resilience with somewhere to fall back to, which no
    other provider has.
    """
    if not isinstance(value, str):
        raise ValueError(f'{field} must be a string')
    missing = [name for name in re.findall(r'\$\{([^}]+)\}', value)
               if not os.environ.get(name, '').strip()]
    if missing:
        raise ValueError(
            f'{field} references environment variable(s) '
            f'{", ".join(sorted(set(missing)))} that are unset or empty. A blank '
            f'credential would be accepted here and then rejected by the upstream, '
            f'so the gateway refuses to start instead.')
    return expand_env_vars(value)


# config 声明的 per-model 路由基线，由 load_config 解析、lifespan 构建
# KeyPolicyStore 时注入。走全局而不是加到 load_config 的返回元组里：那个元组有
# 仓外调用方（release_probe 按四元组解包），而这里与 `API_KEY_TO_TENANT` 是同一个
# 模式 —— 配置的唯一解析点写入，运行时只读。
MODEL_ROUTING_BASELINE: Dict[str, dict] = {}
# config `codex_models:` 段：Codex 选择器可见性的基线（策略库是 overlay）。
CODEX_VISIBILITY_BASELINE: Dict[str, dict] = {}


def load_config(config_path: str = "config.yaml") -> tuple:
    """返回 (ClaudeProxy, Optional[AzureOpenAIProxy], Optional[CopilotProxy], storage_config)"""
    global MODEL_ROUTING_BASELINE, CODEX_VISIBILITY_BASELINE
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 校验放在最前面：这一段写错（provider id 拼错、段名拼错、同一个模型两种
    # 拼法各写一条）不会有任何症状，规则只是静默无效。与 `${ENV}` 引用同一个
    # 判断 —— 拒绝启动是唯一运维能据以行动的版本。
    MODEL_ROUTING_BASELINE = parse_routing_baseline(config.get("model_routing"))
    # 同理：模板写错、给 Claude 写规则都只会静默无效，所以拒绝启动。
    CODEX_VISIBILITY_BASELINE = codex_catalog.parse_visibility(config.get("codex_models"))
    if MODEL_ROUTING_BASELINE:
        logger.info("[Routing] config baseline declares %d per-model rule(s): %s",
                    len(MODEL_ROUTING_BASELINE), ", ".join(sorted(MODEL_ROUTING_BASELINE)))

    for ep_cfg in (config.get("github_copilot") or {}).get("endpoints", []):
        if "api_types" in ep_cfg:
            _validate_copilot_api_types(ep_cfg["api_types"])

    lb_config = config.get("load_balancer", {})
    auth_config = config.get("auth", {}) or {}
    api_key = resolve_credential(auth_config.get("api_key", "") or "", field='auth.api_key')
    # P3.2: multi-tenant api_keys —— 与旧的 single api_key 并存，都注册到全局 map
    api_keys_dict = auth_config.get("api_keys")
    _register_api_keys(api_key, api_keys_dict)
    if api_keys_dict:
        logger.info(f"[Auth] multi-tenant keys enabled: {sorted(set(API_KEY_TO_TENANT.values()))}")

    # Databricks 端点
    endpoints = []
    for ep in config.get("endpoints", []):
        auth = ep.get("auth", "token")
        if auth not in DATABRICKS_AUTH_MODES:
            raise ValueError(f'endpoints[{ep["name"]!r}].auth must be one of {DATABRICKS_AUTH_MODES}')
        endpoints.append(WorkspaceEndpoint(
            name=ep["name"],
            api_base=ep["api_base"],
            # aad 端点没有 token；token 端点仍要求引用解析得到值（见 resolve_credential）。
            token="" if auth == "aad" else resolve_credential(
                ep["token"], field=f'endpoints[{ep["name"]!r}].token'),
            weight=ep.get("weight", 1),
            models=ep.get("models", []),
            auth=auth,
            unity_gateway_models=ep.get("unity_gateway_models", []),
        ))
        logger.info(f"Loaded Databricks endpoint: {ep['name']}")

    load_balancer = LoadBalancer(
        endpoints=endpoints,
        strategy=lb_config.get("strategy", "least_requests"),
        circuit_breaker_threshold=lb_config.get("circuit_breaker_threshold", 5),
        circuit_breaker_timeout=lb_config.get("circuit_breaker_timeout", 60),
    )
    claude_proxy = ClaudeProxy(load_balancer, api_key, provider="databricks")

    # Microsoft Foundry 的 Anthropic 面（可选）。与 azure_openai 是同一资源的两个
    # 面：这里说 Anthropic Messages，路径同样是 {api_base}/anthropic/v1/messages，
    # 所以复用 ClaudeProxy 全套机制（熔断、用量、流语义），只换鉴权头与模型 id。
    # `deployments` 映射到 WorkspaceEndpoint.models，直接复用既有的按模型选端点 ——
    # Foundry 没有 Models API，可用模型只能这样由运维声明。
    foundry_config = config.get("azure_anthropic")
    foundry_endpoints = []
    for ep in (foundry_config or {}).get("endpoints", []):
        foundry_endpoints.append(WorkspaceEndpoint(
            name=ep["name"],
            api_base=str(ep["api_base"]).rstrip("/"),
            token=resolve_credential(
                ep["api_key"], field=f'azure_anthropic.endpoints[{ep["name"]!r}].api_key'),
            weight=ep.get("weight", 1),
            models=ep.get("deployments", []),
            provider="azure_anthropic",
            auth_style=ep.get("auth_style", "x-api-key"),
            anthropic_version=ep.get("anthropic_version", "2023-06-01"),
        ))
        logger.info("Loaded Foundry Anthropic endpoint: %s (deployments: %s)",
                    ep["name"], ep.get("deployments", []))
    if foundry_endpoints:
        foundry_lb_config = (foundry_config or {}).get("load_balancer", lb_config)
        claude_proxy.foundry = ClaudeProxy(LoadBalancer(
            endpoints=foundry_endpoints,
            strategy=foundry_lb_config.get("strategy", "least_requests"),
            circuit_breaker_threshold=foundry_lb_config.get("circuit_breaker_threshold", 5),
            circuit_breaker_timeout=foundry_lb_config.get("circuit_breaker_timeout", 60),
        ), api_key, provider="azure_anthropic")

    # Azure OpenAI 端点（可选）
    azure_proxy = None
    azure_config = config.get("azure_openai")
    if azure_config:
        azure_lb_config = azure_config.get("load_balancer", lb_config)
        azure_endpoints = []
        for ep in azure_config.get("endpoints", []):
            auth = ep.get("auth", "key")
            if auth not in AZURE_AUTH_MODES:
                raise ValueError(f'azure_openai.endpoints[{ep["name"]!r}].auth must be one of {AZURE_AUTH_MODES}')
            azure_endpoints.append(AzureOpenAIEndpoint(
                name=ep["name"],
                endpoint=ep["endpoint"],
                # aad 端点没有 key；key 端点仍要求引用解析得到值（见 resolve_credential）。
                api_key="" if auth == "aad" else resolve_credential(
                    ep["api_key"], field=f'azure_openai.endpoints[{ep["name"]!r}].api_key'),
                deployments=ep.get("deployments", []),
                weight=ep.get("weight", 1),
                auth=auth,
                decision_deployments=_parse_decision_deployments(ep),
                image_deployments=_parse_image_deployments(ep),
            ))
            logger.info(f"Loaded Azure OpenAI endpoint: {ep['name']} (deployments: {ep.get('deployments', [])})")

        azure_lb = LoadBalancer(
            endpoints=azure_endpoints,
            strategy=azure_lb_config.get("strategy", "least_requests"),
            circuit_breaker_threshold=azure_lb_config.get("circuit_breaker_threshold", 5),
            circuit_breaker_timeout=azure_lb_config.get("circuit_breaker_timeout", 60),
        )
        azure_proxy = AzureOpenAIProxy(azure_lb, api_key)

    # GitHub Copilot 端点（可选）
    copilot_proxy = None
    copilot_config = config.get("github_copilot")
    if copilot_config:
        copilot_lb_config = copilot_config.get("load_balancer", lb_config)
        copilot_endpoints = []
        resolved_tokens = set()
        for ep_cfg in copilot_config.get("endpoints", []):
            try:
                gh_token, token_source = resolve_github_token(ep_cfg)
            except RuntimeError as e:
                logger.warning(f"[Copilot] skip endpoint '{ep_cfg.get('name')}': {e}")
                continue
            if gh_token in resolved_tokens:
                raise ValueError("Duplicate Copilot credential resolution; refusing repeated account/legacy fallback")
            resolved_tokens.add(gh_token)
            enabled_in_config = ep_cfg.get("enabled", True)
            if not isinstance(enabled_in_config, bool):
                raise ValueError(
                    f"Copilot endpoint '{ep_cfg.get('name')}': enabled must be true or false")
            copilot_endpoints.append(CopilotEndpoint(
                name=ep_cfg["name"],
                github_token=gh_token,
                token_source=token_source,
                weight=ep_cfg.get("weight", 1),
                models=ep_cfg.get("models", []) or [],
                api_types=ep_cfg.get("api_types", ("responses", "chat")),
                enabled_in_config=enabled_in_config,
            ))
            # inert 的账户不接流量，但仍然加载 —— 否则 Dashboard 没有可启用的对象。
            # 日志必须说清楚，不然运维会以为写进配置就已经在服务了。
            state = "in service" if enabled_in_config else "INERT (enabled: false in config)"
            logger.info(f"Loaded Copilot endpoint: {ep_cfg['name']} [{state}] "
                        f"(models: {ep_cfg.get('models') or 'all'}, source: {token_source.get('type')})")

        if copilot_endpoints:
            copilot_lb = LoadBalancer(
                endpoints=copilot_endpoints,
                strategy=copilot_lb_config.get("strategy", "least_requests"),
                circuit_breaker_threshold=copilot_lb_config.get("circuit_breaker_threshold", 5),
                circuit_breaker_timeout=copilot_lb_config.get("circuit_breaker_timeout", 60),
            )
            copilot_proxy = CopilotProxy(copilot_lb, api_key)
        else:
            logger.warning("[Copilot] github_copilot configured but no usable endpoints; Copilot disabled")

    # 存储配置：usage_storage 优先，否则回退到 usage_data_dir
    storage_config = config.get("usage_storage")
    if storage_config:
        if isinstance(storage_config, dict):
            for k in ["password", "path"]:
                if k in storage_config and isinstance(storage_config[k], str):
                    # The ledger password is a credential like any other; `path`
                    # goes through the same gate because a blank path would make
                    # the store write somewhere nobody chose.
                    storage_config[k] = resolve_credential(
                        storage_config[k], field=f'usage_storage.{k}')
        else:
            storage_config = {"type": "json", "path": "./usage_data"}
    else:
        storage_config = {"type": "json", "path": resolve_credential(
            config.get("usage_data_dir", "./usage_data"), field='usage_data_dir')}
    return claude_proxy, azure_proxy, copilot_proxy, storage_config


# ==================== FastAPI App ====================

proxy: Optional[ClaudeProxy] = None
azure_proxy: Optional[AzureOpenAIProxy] = None
copilot_proxy: Optional[CopilotProxy] = None
usage_store: Optional[UsageDataStore] = None
key_policy_store: Optional[KeyPolicyStore] = None
credential_store: Optional[CredentialStore] = None

# 进程内的 device flow 流水；device_code 只在这里，不落库不进日志。
DEVICE_FLOWS = DeviceFlowRegistry()

# 启动时由存储凭据构建出来的端点名，按 provider 分组。用于区分「配置声明」与
# 「凭据录入」两个来源 —— 录入时拒绝与配置同名，避免静默遮蔽。
CREDENTIAL_SOURCED_ACCOUNTS: Dict[str, tuple] = {}

# 每租户的进程内请求计数。重启归零，不代表密钥未被使用；Dashboard 与 admin
# 响应都按此措辞标注。租户名不是凭据，这里不保存任何密钥材料。
TENANT_USAGE: Dict[str, dict] = {}


def _note_tenant_request(tenant: str) -> None:
    item = TENANT_USAGE.setdefault(tenant, {'requests': 0, 'last_used_at': None})
    item['requests'] += 1
    item['last_used_at'] = time.time()


def _allowed_providers(tenant: str) -> frozenset:
    """未配置策略存储时不施加限制，保持既有 key 行为不变。"""
    if key_policy_store is None:
        return ALL_PROVIDERS
    return key_policy_store.allowed(tenant)


def _provider_allowed(provider: str, tenant: Optional[str] = None) -> bool:
    return provider in _allowed_providers(tenant if tenant is not None else _CURRENT_TENANT.get())


def _reject_provider(allowed: frozenset, model: str = ""):
    """策略拒绝用 403，与「无可用端点」的 404 区分，便于客户端分清原因。"""
    raise HTTPException(
        status_code=403,
        detail={"error": {
            "code": "provider_not_allowed",
            "message": (f"This API key is not allowed to use the provider required for model "
                        f"'{model}'." if model else
                        "This API key is not allowed to use the required provider."),
            "allowed_providers": sorted(allowed),
        }},
    )


async def _stop_runtime(tasks, store, clients):
    cancelled = None
    for task in tasks:
        if task is not None:
            task.cancel()
    for task in tasks:
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning('Background task ended during shutdown: %s',type(exc).__name__)
    if store:
        try:
            await store.stop()
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception as exc:
            logger.error('Usage shutdown flush failed (%s); inference clients still close',type(exc).__name__)
    for instance in clients:
        if instance is not None:
            try:
                await instance.close()
            except asyncio.CancelledError as exc:
                cancelled = exc
            except Exception as exc:
                logger.error('Inference client close failed: %s',type(exc).__name__)
    if cancelled is not None:
        raise cancelled


@asynccontextmanager
async def lifespan(app: FastAPI):
    global proxy, azure_proxy, copilot_proxy, usage_store, key_policy_store, credential_store
    app.state.lb_initialized = False
    # P3.1: OpenTelemetry tracing — opt-in via OTEL_ENABLED=true. Must run before
    # FastAPIInstrumentor sees any traffic, i.e. inside lifespan startup.
    try:
        from otel_setup import setup_tracing
        setup_tracing(app)
    except Exception as e:
        logger.warning("[OTel] setup_tracing failed: %s: %s (LB continues without tracing)", type(e).__name__, e)

    config_path = os.getenv("CONFIG_PATH", "config.yaml")
    proxy, azure_proxy, copilot_proxy, storage_config = load_config(config_path)

    usage_store = create_usage_store(storage_config)
    await usage_store.start()

    # 独立于账本的小连接池：授权策略不该因为用量账本不健康而不可用。
    # 加载失败不阻止启动 —— 此时不施加任何渠道限制，状态在 /stats 与
    # Dashboard 上显式暴露，而不是静默。
    key_policy_store = KeyPolicyStore(storage_config,
                                      routing_baseline=MODEL_ROUTING_BASELINE,
                                      codex_baseline=CODEX_VISIBILITY_BASELINE)
    await key_policy_store.start()
    policy_state = key_policy_store.status()
    logger.info("[Policy] provider allow-list store: backend=%s state=%s tenants=%d "
                "baseline_rules=%d",
                policy_state["backend"], policy_state["state"], policy_state["tenants"],
                policy_state["baseline_models"])
    if policy_state["state"] != "loaded":
        logger.warning("[Policy] provider allow-lists are NOT being enforced (state=%s); "
                       "per-model routing serves the config baseline (%d rule(s)) "
                       "until the overlay loads",
                       policy_state["state"], policy_state["baseline_models"])
    # 加载失败后继续重试，而不是等下一次滚动。过去这个 store 只在启动时读一次：
    # 2026-10-26 数据库停机时每次发布都把运维配过的规则「清掉」（实际是回落基线），
    # 而库恢复后仍要再滚一次 Pod 才认。任务挂在 lifespan 上与其他后台循环同生命周期。
    policy_recovery_task: Optional[asyncio.Task] = None
    if not key_policy_store.fully_loaded:
        policy_recovery_task = asyncio.create_task(
            key_policy_store.recover_until_loaded(), name='key-policy-recovery')

    # 凭据录入的端点在这里并入：此刻还没有在途请求、没有既有熔断与会话亲和
    # 状态，所以端点集合依然"固定在启动时"，只是来源从一处变两处。运行时增删
    # 端点会重洗会话亲和哈希并打乱账户 pinning，那是有意避开的。
    credential_store = CredentialStore(storage_config)
    await credential_store.start()
    cred_status = credential_store.status()
    logger.info("[Credentials] backend=%s state=%s key=%s records=%d",
                cred_status["backend"], cred_status["state"], cred_status["key"],
                cred_status["records"])
    if cred_status["records"] and cred_status["unopenable"]:
        logger.warning("[Credentials] %d stored credential(s) cannot be unsealed; "
                       "their endpoints are NOT created", cred_status["unopenable"])
    CREDENTIAL_SOURCED_ACCOUNTS.clear()
    for provider_id, owner, factory in (
            ("databricks", proxy, WorkspaceEndpoint),
            ("azure_openai", azure_proxy, AzureOpenAIEndpoint),
            ("copilot", copilot_proxy, CopilotEndpoint)):
        specs = credential_store.endpoint_specs(provider_id)
        if not specs or owner is None:
            if specs:
                logger.warning("[Credentials] %d %s credential(s) stored but that provider is not "
                               "configured; skipping", len(specs), provider_id)
            continue
        added = []
        existing = {getattr(ep, "name", "") for ep in owner.load_balancer.endpoints}
        for spec in specs:
            if spec["name"] in existing:
                logger.warning("[Credentials] %s/%s collides with a configured endpoint; skipping",
                               provider_id, spec["name"])
                continue
            kwargs = dict(spec)
            if provider_id == "azure_openai":
                kwargs["endpoint"] = kwargs.pop("api_base", "") or ""
            owner.load_balancer.endpoints.append(factory(**kwargs))
            added.append(spec["name"])
        if added:
            CREDENTIAL_SOURCED_ACCOUNTS[provider_id] = tuple(added)
            logger.info("[Credentials] %s endpoints from stored credentials: %s",
                        provider_id, ", ".join(added))

    restore = usage_store.get_today_data()
    if restore and restore.get("models"):
        restored_requests = 0
        for model_name, mstats in restore["models"].items():
            if not model_name.lower().startswith(('claude-', 'databricks-claude-')):
                continue  # Shared legacy GPT history has no reliable CP/Azure ownership.
            proxy.global_stats.total_input_tokens += mstats.get("input_tokens", 0)
            proxy.global_stats.total_output_tokens += mstats.get("output_tokens", 0)
            proxy.global_stats.total_cache_creation_tokens += mstats.get("cache_creation_tokens", 0)
            proxy.global_stats.total_cache_read_tokens += mstats.get("cache_read_tokens", 0)
            proxy.global_stats.total_requests += mstats.get("requests", 0)
            proxy.global_stats.successful_requests += max(0,mstats.get("requests",0)-mstats.get("errors",0))
            restored_requests += mstats.get('requests',0)
            # 按模型恢复当天快照（供 /stats 计算 KPI Est. Cost 及 Anthropic Models 表使用）
            proxy.today_model_stats[model_name] = {
                "input_tokens": mstats.get("input_tokens", 0),
                "output_tokens": mstats.get("output_tokens", 0),
                "cache_creation_tokens": mstats.get("cache_creation_tokens", 0),
                "cache_read_tokens": mstats.get("cache_read_tokens", 0),
                "requests": mstats.get("requests", 0),
            }
        # Persisted usage-event errors are not this process's upstream failures.
        logger.info('Restored %d attributed Databricks requests; shared usage remains in history', restored_requests)

    logger.info(f"Proxy started with {len(proxy.load_balancer.endpoints)} Databricks endpoints")
    logger.info(f"Usage storage: {storage_config.get('type', 'json')}")
    if azure_proxy:
        logger.info(f"Azure OpenAI proxy enabled with {len(azure_proxy.load_balancer.endpoints)} endpoints")
    copilot_bg_task: Optional[asyncio.Task] = None
    copilot_connection_monitor_task: Optional[asyncio.Task] = None
    copilot_warmup_task: Optional[asyncio.Task] = None
    copilot_pricing_task: Optional[asyncio.Task] = None
    if copilot_proxy:
        price_cache_root = storage_config.get('path', './usage_data') if storage_config.get('type', 'json') == 'json' else './usage_data'
        price_cache = os.getenv('COPILOT_PRICING_CACHE_PATH', str(Path(price_cache_root) / 'copilot-pricing.json'))
        price_refresh = PricingRefresh(price_cache, enabled=os.getenv('COPILOT_PRICING_AUTO_REFRESH', 'true').lower() not in ('false', '0', 'no'))
        copilot_pricing_task = asyncio.create_task(price_refresh.run(), name='copilot-pricing-refresh')
        logger.info(f"GitHub Copilot proxy enabled with {len(copilot_proxy.load_balancer.endpoints)} endpoints")
        # 后台预热 token，避免阻塞启动；token 无效会在日志中暴露
        copilot_warmup_task = asyncio.create_task(copilot_proxy.warmup())
        # 刷新时机以上游 expires_at 为准，不假设固定 token TTL。
        refresh_interval = int(os.getenv("COPILOT_REFRESH_INTERVAL", "300"))
        refresh_threshold = int(os.getenv("COPILOT_REFRESH_THRESHOLD", "600"))
        copilot_bg_task = asyncio.create_task(
            copilot_proxy.background_refresh_loop(interval=refresh_interval, threshold=refresh_threshold)
        )
        copilot_connection_monitor_task = asyncio.create_task(
            copilot_proxy.connection_monitor_loop()
        )
    tasks = (copilot_warmup_task,copilot_bg_task,copilot_connection_monitor_task,copilot_pricing_task,
             policy_recovery_task)
    clients = (proxy,azure_proxy,copilot_proxy)
    store = usage_store
    app.state.lb_initialized = True
    try:
        yield
    finally:
        app.state.lb_initialized = False
        await _finish_cleanup(_stop_runtime(tasks,store,clients))


app = FastAPI(title="Databricks Claude Proxy (Native Anthropic)", lifespan=lifespan)


@app.exception_handler(_SemanticResponseError)
async def semantic_response_error(request,exc):
    return JSONResponse(status_code=exc.status_code,content=exc.detail,headers=exc.headers)


@app.middleware("http")
async def _inject_request_id_middleware(request: Request, call_next):
    """Ensure every response carries ``X-Request-Id`` / ``OpenAI-Request-Id``.

    Handlers that already generate a ``request_id`` (currently the OpenAI-style
    /v1/responses and /v1/chat/completions entry points) stash it on
    ``request.state.request_id`` right after generation; the middleware picks
    it up after the handler returns and adds the header to whatever response
    the handler produced — including FastAPI's default HTTPException JSON.
    If no handler set one, we honour an inbound ``X-Request-Id`` (common when
    an upstream proxy/ingress already assigned one) or synthesise a fresh id
    so every response gets a traceable value.
    """
    inbound = safe_id(request.headers.get("x-request-id")) or safe_id(request.headers.get("openai-request-id"))
    if inbound:
        request.state.request_id = inbound
    response = await call_next(request)
    rid = getattr(request.state, "request_id", None) or inbound
    if rid:
        # Do NOT overwrite if the handler-generated response already set one;
        # a handler-set id is authoritative (it's the one the log line quotes).
        response.headers.setdefault("X-Request-Id", rid)
        response.headers.setdefault("OpenAI-Request-Id", rid)
    return response


def _parse_decision_deployments(ep: dict) -> dict:
    """`decision_deployments`：列表（对外名 = 部署名）或 {对外名: 部署名}。

    写错没有症状（模型只是静默地不出现），所以与 `${ENV}` 引用同一个判断：拒绝启动。
    同一个名字既是生成式部署又是判定部署也拒绝 —— 那会让它同时出现在两张候选表里。
    """
    return _parse_named_deployments(ep, "decision_deployments", ("deployments",))


def _parse_image_deployments(ep: dict) -> dict:
    """`image_deployments`：形状与校验同 `decision_deployments`，三张表两两不相交。"""
    return _parse_named_deployments(ep, "image_deployments", ("deployments", "decision_deployments"))


def _parse_named_deployments(ep: dict, key: str, disjoint_from: tuple) -> dict:
    raw = ep.get(key)
    if raw is None:
        return {}
    where = f'azure_openai.endpoints[{ep.get("name")!r}].{key}'
    if isinstance(raw, list):
        raw = {item: item for item in raw}
    if not isinstance(raw, dict):
        raise ValueError(f'{where} must be a list or a mapping')
    for public, deployment in raw.items():
        if not (isinstance(public, str) and public.strip() and isinstance(deployment, str) and deployment.strip()):
            raise ValueError(f'{where} entries must be nonempty strings')
    for other in disjoint_from:
        overlap = set(raw) & set(ep.get(other) or [])
        if overlap:
            raise ValueError(f'{where} overlaps {other}: {sorted(overlap)}')
    return dict(raw)


def _admission_tenant(scope):
    sync_drain(INFERENCE_ADMISSION)
    key = _extract_api_key(Request(scope))
    return (_lookup_tenant(key) or 'default') if _verify_lb_api_key(key) else None


# Queue waiting is inside the total budget; telemetry wraps the full lifetime.
app.add_middleware(AdmissionMiddleware, tenant_for_scope=_admission_tenant)
app.add_middleware(RequestBudgetMiddleware, error_frame_factory=_sse_terminal_error)
app.add_middleware(RequestTelemetryMiddleware)

MAX_REQUEST_SIZE = 4 * 1024 * 1024  # Databricks 4MB 上游硬限制（压缩后仍超才 413）
MAX_RAW_REQUEST_SIZE = 64 * 1024 * 1024  # LB 入口宽容上限：压缩前最大 64MB，避免 OOM


@observed_phase('body_read')
async def _read_bounded_request_body(request: Request):
    """Keep Request.body caching semantics while checking size before retention."""
    def too_large():
        note_failure('invalid_input', origin='local')
        return HTTPException(status_code=413, detail={'error':{
            'type':'request_too_large','message':'Request exceeds LB raw body limit.'}})
    try:
        declared = int(request.headers.get('content-length','0'))
    except ValueError:
        declared = 0
    if declared > MAX_RAW_REQUEST_SIZE:
        raise too_large()
    encoding = request.headers.get('content-encoding', '').strip().lower()
    if encoding not in ('', 'identity', 'zstd'):
        note_failure('invalid_input', origin='client')
        raise HTTPException(status_code=415, detail={'error':{
            'code':'unsupported_content_encoding','message':'Only zstd request bodies are accepted.'}})
    parts = []
    size = 0
    lease = CURRENT_LEASE.get()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + REQUEST_BODY_TIMEOUT_SECONDS
    stream = request.stream().__aiter__()
    try:
        # 两道闸：连续 REQUEST_BODY_IDLE_SECONDS 没有字节（真的停滞）或超过总上限。
        # 2026-12-12 起由纯总时长改来：~50 KB/s 上行传 8–15 MB 时数据一直在到，
        # 却在 300s 被切断（14 次 408）。
        while True:
            wait = min(REQUEST_BODY_IDLE_SECONDS, deadline - loop.time())
            if wait <= 0:
                raise TimeoutError
            try:
                chunk = await asyncio.wait_for(stream.__anext__(), wait)
            except StopAsyncIteration:
                break
            size += len(chunk)
            if size > MAX_RAW_REQUEST_SIZE:
                raise too_large()
            if lease:
                lease.reserve_body(len(chunk))
            parts.append(chunk)
        body = b''.join(parts)
        if encoding == 'zstd':
            body = _decode_zstd_body(body, too_large)
            if lease and len(body) > size:
                lease.reserve_body(len(body) - size)
    except AdmissionError as exc:
        request.state.lb_overloaded = True
        raise HTTPException(status_code=503, headers={'Retry-After':'1'}, detail={'error':{
            'code':'lb_overloaded','reason':exc.reason,'message':'Local request body memory budget exhausted.'}}) from None
    except TimeoutError:
        note_failure('request_body_timeout', origin='client')
        raise HTTPException(status_code=408, detail={'error':{
            'code':'request_body_timeout','message':'Request upload did not finish within the body read budget.'}}) from None
    request._body = body
    return request._body


def _decode_zstd_body(data: bytes, too_large):
    """Codex `enable_request_compression` 发 zstd 请求体；解压后仍受 MAX_RAW_REQUEST_SIZE 约束。"""
    import zstandard
    try:
        reader = zstandard.ZstdDecompressor().stream_reader(data)
        out = bytearray()
        while True:
            block = reader.read(1 << 20)
            if not block:
                break
            out += block
            if len(out) > MAX_RAW_REQUEST_SIZE:
                raise too_large()
    except zstandard.ZstdError:
        note_failure('invalid_input', origin='client')
        raise HTTPException(status_code=400, detail={'error':{
            'code':'invalid_content_encoding','message':'Request body is not valid zstd.'}}) from None
    return bytes(out)


@app.post("/v1/messages")
async def messages(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    # P1.4: generate/honour request_id so error SSE frames + upstream logs correlate.
    request_id = (
        safe_id(request.headers.get("x-request-id"))
        or safe_id(request.headers.get("openai-request-id"))
        or f"req_{uuid.uuid4().hex[:8]}"
    )
    request.state.request_id = request_id

    auth_header = request.headers.get("authorization", "")
    actual_key = x_api_key or (auth_header[7:] if auth_header.startswith("Bearer ") else "")

    if not proxy.verify_api_key(actual_key) and _lookup_tenant(actual_key) is None:
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    # P3.2: 记录租户名到 request.state，供 metrics / structured log 打 label
    request.state.tenant = _lookup_tenant(actual_key) or "default"
    _CURRENT_TENANT.set(request.state.tenant)
    _note_tenant_request(request.state.tenant)
    # 这个入口由说 Anthropic Messages 的那几个 provider 服务（ADB / GHCP / Foundry）。
    # 只有当这个 key 一个都不允许时才拒 —— 以前这里硬判 'databricks'，那会在只放行
    # Foundry 的 key 上错误地拒掉一个本可服务的请求。
    allowed_providers = _allowed_providers(request.state.tenant)
    messages_pools = _messages_pools(allowed_providers)
    if not messages_pools:
        _reject_provider(allowed_providers)
    set_parameter_policy(request.headers.get('x-lb-strict-parameters'), image_trim=request.headers.get('x-lb-image-trim'))

    # 读取原始请求体，先做粗暴上限保护避免 OOM，然后尝试压图
    body_bytes = await _read_bounded_request_body(request)
    body_size = len(body_bytes)

    if body_size > MAX_RAW_REQUEST_SIZE:
        size_mb = body_size / (1024 * 1024)
        logger.warning(f"Request too large (raw): {size_mb:.2f}MB > {MAX_RAW_REQUEST_SIZE/1024/1024:.0f}MB")
        raise HTTPException(
            status_code=413,
            detail={"error": {"type": "request_too_large",
                "message": f"Request size ({size_mb:.2f}MB) exceeds LB raw limit ({MAX_RAW_REQUEST_SIZE/1024/1024:.0f}MB)."}},
        )

    try:
        body = json.loads(body_bytes)
        if not isinstance(body, dict):
            raise ValueError('JSON body must be an object')
        if 'model' in body and (not isinstance(body['model'],str) or not body['model'].strip()):
            raise ValueError('model must be a nonempty string')
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": {"message": f"Invalid JSON body: {e}"}})

    note_request_context(body.get("model"), stream=body.get("stream", False), body_size=body_size)
    stats = await prepare_images_async(body, route="/v1/messages")
    if stats["count"] or stats["trimmed"]:
        body_bytes = json.dumps(body).encode("utf-8")
        body_size = len(body_bytes)

    if body_size > MAX_REQUEST_SIZE:
        size_mb = body_size / (1024 * 1024)
        logger.warning(f"Request too large after compression: {size_mb:.2f}MB (Databricks limit: 4MB)")
        raise HTTPException(
            status_code=413,
            detail={
                "error": {
                    "type": "request_too_large",
                    "message": f"Request size ({size_mb:.2f}MB) exceeds Databricks 4MB limit even after image compression. Please use /clear or remove large content."
                }
            }
        )

    stream = body.get("stream", False)
    log_event({'kind': 'lb_request_received', 'request_id': request_id, 'body_size_bytes': body_size, 'stream': stream})

    return await _serve_messages_across_providers(
        body, messages_pools, stream=stream, request_id=request_id)


@app.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    key = _extract_api_key(request)
    if not _verify_lb_api_key(key):
        raise HTTPException(status_code=401, detail={'error': {'message': 'Invalid API key'}})
    sync_drain(INFERENCE_ADMISSION)
    try:
        lease = await INFERENCE_ADMISSION.acquire(_lookup_tenant(key) or 'default')
    except AdmissionError as exc:
        raise HTTPException(status_code=503, headers={'Retry-After': '1'}, detail={'error': {
            'code': 'lb_overloaded', 'reason': exc.reason, 'message': 'Local estimation admission unavailable.'}}) from None
    token = CURRENT_LEASE.set(lease)
    try:
        raw = await _read_bounded_request_body(request)
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError('Expected an object')
        except (ValueError, UnicodeError):
            raise HTTPException(status_code=400, detail={'error': {'message': 'Invalid token count request'}}) from None
        estimate = estimate_payload(body)
        return JSONResponse({'input_tokens': estimate['estimated_input_tokens']}, headers={
            'X-LB-Token-Count-Method': estimate['estimate_method'],
            'X-LB-Token-Count-Confidence': estimate['estimate_confidence'],
            'X-LB-Token-Count-Complete': str(estimate['estimate_complete']).lower(),
            'X-LB-Unknown-Components': ','.join(estimate['unknown_components']),
            **context_hint_headers({**estimate, 'context_advice': model_capabilities.context_advice(estimate)})})
    finally:
        CURRENT_LEASE.reset(token)
        lease.release()


@app.get('/admin/model-capabilities')
async def model_capability_catalog(request: Request):
    if not _verify_lb_api_key(_extract_api_key(request)):
        raise HTTPException(status_code=401, detail={'error': {'message': 'Invalid API key'}})
    return {**model_capabilities.CATALOG.public_view(), 'mode': model_capabilities.MODE}


def _extract_api_key(request: Request, x_api_key: Optional[str] = None) -> str:
    for candidate in (
        x_api_key,
        request.headers.get("x-api-key"),
        request.headers.get("api-key"),
    ):
        if candidate and str(candidate).strip():
            return str(candidate).strip()

    auth_header = (request.headers.get("authorization") or "").strip()
    if not auth_header:
        return ""
    parts = auth_header.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return auth_header


# P3.2: multi-tenant API keys —— 从 `auth.api_key` (str) 或 `auth.api_keys` (dict)
# 加载。map: key_string -> tenant_name。单 key 配置会被规范化为 {"default": key}。
# tenant_name 用作 metrics label 与 structured log 字段，让运维可以按租户拆分观测。
API_KEY_TO_TENANT: Dict[str, str] = {}


def _build_api_key_map(single_key: str, keys_dict: Optional[dict]) -> Dict[str, str]:
    """把配置里的 api_key/api_keys 规范化成一份新的 map，不改全局状态。

    单独拆出来是因为重读必须「先全部校验通过再替换」：旧实现一上来就
    clear()，配置写坏时会把所有调用方锁在门外。
    """
    built: Dict[str, str] = {}
    if single_key:
        built[single_key] = "default"
    if keys_dict:
        for tenant_name, raw_key in keys_dict.items():
            key = (resolve_credential(raw_key, field=f'auth.api_keys[{tenant_name!r}]')
                   if isinstance(raw_key, str) else raw_key)
            if not isinstance(tenant_name, str) or not tenant_name.strip():
                raise ValueError(f"auth.api_keys tenant name must be non-empty string, got {tenant_name!r}")
            if not isinstance(key, str) or not key:
                raise ValueError(f"auth.api_keys[{tenant_name!r}] value must be non-empty string")
            if key in built and built[key] != tenant_name:
                logger.warning(
                    "auth.api_keys: tenant %r reuses same key as %r; last-writer-wins",
                    tenant_name, built[key],
                )
            built[key] = tenant_name.strip()
    return built


def _register_api_keys(single_key: str, keys_dict: Optional[dict]) -> None:
    """P3.2: 把配置里的 api_key/api_keys 规范化到 API_KEY_TO_TENANT。
    - `auth.api_key: str`（旧配置）→ tenant "default"
    - `auth.api_keys: {name: key}`（新配置）→ tenant name from dict key
    两种可以共存；重复 key 后者覆盖前者并 log 一次警告。

    校验全部通过后才就地替换，所以解析失败不会留下空 map。保持同一个 dict
    对象（调用方与测试持有它的引用）。"""
    built = _build_api_key_map(single_key, keys_dict)
    API_KEY_TO_TENANT.clear()
    API_KEY_TO_TENANT.update(built)


def _lookup_tenant(actual_key: str) -> Optional[str]:
    """P3.2: 返回 api_key 对应的 tenant 名字；无匹配返 None。"""
    if not actual_key:
        return None
    return API_KEY_TO_TENANT.get(actual_key)


def _verify_lb_api_key(actual_key: str) -> bool:
    """OpenAI 风格端点的统一鉴权。P3.2 后走 API_KEY_TO_TENANT 中心化查找；
    保留 proxy.verify_api_key 兼容性（proxies 仍然可以独立持有 api_key）。"""
    if _lookup_tenant(actual_key) is not None:
        return True
    # 保持向后兼容：proxy 实例上残留的 api_key 也接受（覆盖 unit test 场景）
    if azure_proxy and azure_proxy.verify_api_key(actual_key):
        return True
    if copilot_proxy and copilot_proxy.verify_api_key(actual_key):
        return True
    if proxy and proxy.verify_api_key(actual_key):
        return True
    return False


OPENAI_STYLE_PROVIDERS = ("copilot", "azure_openai")


def _openai_order_from(preferred) -> tuple:
    """把一份偏好折算成 OpenAI 风格入口的顺序。

    与 store 的查找分开，因为同一个折算要回答两个问题：「现在的顺序是什么」和
    「清掉这条规则后会变成什么」。在工作台那边重算一遍必然漂移，而漂移的那份
    恰好出现在运维下决心前核对的确认框里。
    """
    order = [p for p in preferred if p in OPENAI_STYLE_PROVIDERS]
    order += [p for p in OPENAI_STYLE_PROVIDERS if p not in order]
    return tuple(order)


def _openai_provider_order(model: str) -> tuple:
    """OpenAI 风格入口的 provider 尝试顺序。

    偏好是**重排而非筛除**：运维列出的 provider 提到前面，未列出的按默认顺序
    （Copilot 优先 → Azure）接在后面，fallback 能力不丢。`databricks` 出现在
    偏好里会被忽略 —— 它服务 /v1/messages，不服务这两个入口。
    """
    store = key_policy_store
    return _openai_order_from(store.model_preference(model) if store is not None else ())


def _messages_pools(allowed_providers=None) -> dict:
    """Configured Anthropic Messages pools, filtered by the per-key allowlist.

    Keyed by provider id so `_messages_provider_order` can rank them. A
    provider that is configured but not allowed for this tenant is absent
    rather than demoted — the allowlist is a filter, the order is a preference,
    and conflating them would let a preference resurrect a blocked provider.
    """
    pools = {}
    if proxy is not None:
        pools['databricks'] = proxy
        foundry = getattr(proxy, 'foundry', None)
        if foundry is not None:
            pools['azure_anthropic'] = foundry
    if copilot_proxy is not None and getattr(copilot_proxy, 'messages_pool', None) is not None:
        pools['copilot'] = copilot_proxy.messages_pool
    if allowed_providers is None:
        return pools
    return {name: pool for name, pool in pools.items() if name in allowed_providers}


# Providers whose upstream rejects the extra fields `_normalize_for_databricks`
# strips. All three are verified, each by a live call on 2026-10-17: Databricks
# by its documented schema, and both Foundry and Copilot by an actual
# `400 invalid_request_error: context_management: Extra inputs are not
# permitted`. Being Anthropic-native does not make an upstream a superset of
# Databricks — that assumption cost me one wrong design decision already.
_NORMALISING_MESSAGES_PROVIDERS = frozenset({'databricks', 'azure_anthropic', 'copilot'})


def _messages_auth_headers(endpoint) -> dict:
    """Auth + content headers for one Anthropic Messages endpoint.

    Databricks takes a bearer token. Foundry takes `x-api-key`: it answers the
    `api-key` header with 401 despite its own documentation listing it, which
    is why the style is an explicit endpoint attribute and not inferred.
    `anthropic-version` is sent only where configured — Databricks does not
    require it and has never been sent one.
    """
    headers = {"Content-Type": "application/json"}
    if getattr(endpoint, "auth_style", "bearer") == "x-api-key":
        headers["x-api-key"] = endpoint.token
    else:
        headers["Authorization"] = f"Bearer {endpoint.token}"
    version = getattr(endpoint, "anthropic_version", None)
    if version:
        headers["anthropic-version"] = version
    return headers


# Codes that mean «this provider has nothing that could serve the request»,
# as opposed to «the upstream answered». Only the former justifies handing the
# request to another provider. `endpoint_unavailable` is what
# `LoadBalancer.unavailable()` actually raises when every circuit is open; it was
# missing until 2026-12-28, so an open GHCP circuit never reached ADB.
_PROVIDER_WIDE_UNAVAILABLE = frozenset({'lb_unavailable', 'endpoint_unavailable',
                                        'unsupported_model', 'no_candidate'})


def _messages_failover_allowed(exc: HTTPException) -> bool:
    """May this failure be handed to the next Anthropic Messages provider?

    Yes only when the provider could not serve the request **at all**: every
    endpoint circuit-open, none configured, or none permitting the model. A
    4xx the upstream derived from the request is an answer — the next provider
    would reject it identically, so retrying turns one honest error into
    three. A 5xx from a reached upstream leaves execution state unknown, which
    is precisely what the no-replay invariant protects.

    Failures after a streaming response is handed downstream are not visible
    here at all: the generator owns the request by then. That is deliberate —
    there is no safe way to switch provider once bytes may have been emitted.
    """
    if exc.status_code not in (404, 503):
        return False
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    error = detail.get('error') if isinstance(detail.get('error'), dict) else {}
    return str(error.get('code') or '') in _PROVIDER_WIDE_UNAVAILABLE


async def _serve_messages_across_providers(body: dict, pools: dict, *, stream: bool,
                                           request_id: Optional[str]):
    """Try each Anthropic Messages provider in order until one serves it.

    The model is respelled for every hop (`claude_model_identity.rewrite`),
    because the same model is named three ways and asking Foundry for GHCP's
    spelling returns 404 `DeploymentNotFound`.

    Each provider gets its **own copy** of the payload. The Databricks pool
    strips fields its upstream cannot accept; handing that reduced body to a
    provider that does accept them would silently drop what the caller sent.
    """
    requested = body.get('model')
    order = [p for p in _messages_provider_order(requested) if p in pools]
    if not order:
        order = [p for p in pools]
    last = None
    for index, provider in enumerate(order):
        attempt = dict(body)
        attempt['model'] = claude_identity.rewrite(requested, provider) if requested else requested
        try:
            return await pools[provider].proxy_request(attempt, stream=stream, request_id=request_id)
        except HTTPException as exc:
            last = exc
            if index + 1 >= len(order) or not _messages_failover_allowed(exc):
                raise
            log_event({'kind': 'lb_messages_provider_failover', 'from_provider': provider,
                       'to_provider': order[index + 1], 'upstream_status': exc.status_code,
                       'forwarded_model': attempt['model']})
    raise last if last is not None else HTTPException(
        status_code=503, detail={'error': {'code': 'lb_unavailable',
                                           'message': 'No Anthropic Messages provider is configured.'}})


def _messages_provider_order(model: str) -> tuple:
    """Provider order for the Anthropic Messages surface (`/v1/messages`).

    Three providers serve Claude over this protocol — verified 2026-10-17, see
    docs/reviews/2026-10-17-claude-three-paths/EVIDENCE.md. Operator default is
    ADB → GHCP → Foundry; a per-model rule reorders it.

    Same contract as the OpenAI-style order: a preference **reorders, it never
    removes**, so unlisted providers keep the default order behind the listed
    ones and fallback survives. `azure_openai` named in a preference is ignored
    here because it speaks the Azure OpenAI shape and cannot serve this
    surface — the mirror image of `databricks` being ignored over there.
    """
    store = key_policy_store
    return _messages_order_from(store.model_preference(model) if store is not None else ())


def _messages_order_from(preferred) -> tuple:
    """同 `_openai_order_from`，Messages 面那一份折算。"""
    order = [p for p in preferred if p in claude_identity.MESSAGES_PROVIDERS]
    order += [p for p in claude_identity.DEFAULT_CLAUDE_ORDER if p not in order]
    return tuple(order)


def _pricing_for_model(model: str, provider: Optional[str] = None) -> Optional[dict]:
    """Per-token list price for this model, or None when that口径 does not apply.

    `MODEL_PRICING` holds Anthropic's and OpenAI's public per-token rates and
    is matched by substring, so Foundry's `claude-opus-5-5` would otherwise hit
    the `opus-5-5` key and be costed at Anthropic's list price. Foundry bills in
    Claude Consumption Units through the Azure Marketplace, which is a different
    unit entirely — that number would be confidently wrong, and CLAUDE.md
    forbids mixing the two. Unknown stays unknown; the Dashboard already
    renders that honestly, whereas a zero would roll up as «free».

    Providers absent from this table keep their own path: Copilot is costed by
    `copilot_pricing` against the official tier table, unchanged here.
    """
    if provider in _PROVIDERS_WITHOUT_LIST_PRICING:
        return None
    return get_model_pricing(model)


# Billing relationships the public per-token table cannot express.
_PROVIDERS_WITHOUT_LIST_PRICING = frozenset({'azure_anthropic'})


def _model_routing_note() -> str:
    """Operator-facing explanation returned by `/admin/model-routing`.

    Extracted so its claims can be tested. The shipped note asserted that
    «'databricks' in a preference only opens claude-* on the OpenAI-style entry
    points», which the code never did: that gate is
    `_model_pinned_to_openai_style_provider`, and it counts only copilot and
    azure_openai. An operator following that sentence would have built a rule
    that silently does nothing.
    """
    return (
        "A preference reorders providers, it does not remove any, so fallback is kept. "
        "Order is per protocol surface: /v1/messages is served by databricks, copilot and "
        "azure_anthropic (default databricks -> copilot -> azure_anthropic), while "
        "/v1/responses and /v1/chat/completions are served by copilot and azure_openai "
        "(default copilot -> azure_openai). A provider named for a surface it cannot serve "
        "is ignored on that surface. Naming copilot or azure_openai additionally opens a "
        "claude-* model on the OpenAI-style entry points, which are rejected by default. "
        "copilot_accounts subtracts accounts within the Copilot provider and does not "
        "affect provider fallback; an empty selection means <not limited>. "
        "A rule is matched by model identity, not by spelling: the same Claude model is "
        "named three ways (databricks-claude-opus-5-5, claude-opus-5.5, claude-opus-5-5) "
        "and one rule covers all of them, so writing one spelling replaces a rule stored "
        "under another instead of shadowing it."
    )


def _model_pinned_to_openai_style_provider(model: str) -> bool:
    """该模型是否被显式指到某个 OpenAI 风格 provider。"""
    store = key_policy_store
    if store is None:
        return False
    return any(p in OPENAI_STYLE_PROVIDERS for p in store.model_preference(model))


def _decision_models() -> set:
    endpoints = getattr(getattr(azure_proxy, "load_balancer", None), "endpoints", None) or []
    return {m for ep in endpoints
            for m in (getattr(ep, "decision_deployments", None) or {})}


def _reject_decision_model_on_openai(model: str, api_type: str):
    """判定模型不是生成式模型：在 chat/responses 上给出可操作的 400，而不是 404。

    错误码沿用 GHCP 对「模型存在但入口不对」的 `unsupported_api_for_model`，
    客户端已经按它分支，不需要再认一个新码。
    """
    if model in _decision_models():
        raise HTTPException(status_code=400, detail={"error": {
            "code": "unsupported_api_for_model",
            "message": (f"Model '{model}' is a decision model and is not accessible via the "
                        f"{api_type} endpoint; use POST /v1/decision."),
        }})


def _reject_image_model_on_openai(model: str, api_type: str):
    """图像模型在对话入口上的 400，与判定模型同一个错误码与形状。"""
    if model in _image_models():
        raise HTTPException(status_code=400, detail={"error": {
            "code": "unsupported_api_for_model",
            "message": (f"Model '{model}' is an image model and is not accessible via the "
                        f"{api_type} endpoint; use POST /v1/images/generations or /v1/images/edits."),
        }})


def _reject_anthropic_on_openai(model: str):
    """claude-* 默认不走 OpenAI 风格端点；逐模型显式指派后才放行。

    放行是**按模型 opt-in**，不是整族开闸：只有当运维给这个具体模型配了指向
    Copilot/Azure 的偏好时才允许。没配就保持与此前完全一致的 400，所以既有
    客户端行为不变。

    注意作用范围：Copilot 原生服务 claude 的 Responses/Chat 形状，所以这里能
    放行；`/v1/messages` 仍然只走 Databricks —— 从 Copilot 提供 Anthropic
    Messages 协议需要双向适配器（本仓库能解析 Anthropic SSE，但没有合成器）。
    """
    if "claude" in (model or "").lower() and not _model_pinned_to_openai_style_provider(model):
        raise HTTPException(
            status_code=400,
            detail={"error": {"message":
                f"Anthropic model '{model}' must use /v1/messages (Databricks), not OpenAI-style "
                f"endpoints. Map it to a provider explicitly to serve it here."}},
        )


def _azure_supports_model(model: str) -> bool:
    """Azure 是否能服务该模型（任意端点的 deployments 里有 + 该端点未熔断）"""
    return (
        azure_proxy is not None
        and azure_proxy.load_balancer.select_endpoint_for_model(model) is not None
    )


def _collect_model_catalog(azure=None, copilot=None, databricks=None) -> dict:
    """Map每个可发现模型到实测可用的入口。

    Copilot endpoints can use models=[] as a wildcard, so expose the verified
    static catalog in that case; explicit Azure deployments and Copilot model
    allow-lists are always included.

    配置发现来的条目（Azure deployments、Copilot 显式白名单）映射到空元组：
    它们的入口支持情况此处无从核验，宁可不声明，也不替上游断言。
    """
    azure = azure_proxy if azure is None else azure
    copilot = copilot_proxy if copilot is None else copilot
    databricks = proxy if databricks is None else databricks
    catalog = {}

    if azure:
        for ep in getattr(getattr(azure, "load_balancer", None), "endpoints", []):
            for model in getattr(ep, "deployments", []) or []:
                if model:
                    catalog.setdefault(str(model), ())
            # 判定模型的入口是确定的（只有一个），所以与配置发现来的生成式条目不同，
            # 这里**要**声明 —— 否则对话客户端会把它当成可聊天的模型去选。
            for model in getattr(ep, "decision_deployments", None) or {}:
                catalog[str(model)] = (DECISION_ENTRY_POINT,)
            for model in getattr(ep, "image_deployments", None) or {}:
                catalog[str(model)] = IMAGES_ENTRY_POINTS

    if copilot:
        wildcards = []
        for ep in getattr(getattr(copilot, "load_balancer", None), "endpoints", []):
            name = getattr(ep, "name", "")
            policy = _copilot_account_policy(name)
            if not _copilot_account_enabled(ep):
                continue  # 目录要反映「现在真能用什么」，不是配置里写了什么
            models = [str(m) for m in (getattr(ep, "models", []) or []) if m]
            if not models:
                # 通配端点：已发现的 capability 比静态核验表更准，优先用它；
                # 从未发现过才回落静态表。
                models = list(policy["capability"])
                if not models:
                    wildcards.append(ep)
                    continue
            for model in models:
                # 过 supports() 而不是只问 allowed_models —— 它是所有候选判断的
                # 唯一收口，per-model 的账户限定也在里面。少问一层会让目录宣传
                # 一个路由时根本没有候选账户的模型。
                if ep.supports(model):
                    # 两个来源答的是两个问题，都要保留：**可用性**来自发现的
                    # capability（快照比任何手写清单都准），**可用入口**来自核验表
                    # —— 快照只存 id，没有入口信息。早先这里写死 `()`，于是账户
                    # 一旦发现过 capability，核验过的入口就被整个丢掉：2026-10-26
                    # 线上 `/v1/models` 的 `gpt-6.1-sol` 没有 `supported_endpoints`，
                    # 而客户端正是靠它避开那个 400。核验表没覆盖的条目仍然不作断言。
                    catalog.setdefault(model, OPENAI_COMPAT_DEFAULT_MODELS.get(model)
                                       or COPILOT_IMAGE_MODELS.get(model, ()))
        # 通配且从未发现过 capability：它实际能服务什么无从枚举，拿静态核验表
        # 当上限，但仍逐个过 supports()，否则账户限定在目录里会失效。
        for ep in wildcards:
            for model, entry_points in OPENAI_COMPAT_DEFAULT_MODELS.items():
                if ep.supports(model):
                    catalog[model] = entry_points

    if databricks:
        catalog.update(DATABRICKS_CLAUDE_MODELS)
        for ep in getattr(getattr(databricks, "load_balancer", None), "endpoints", []):
            for model in getattr(ep, "unity_gateway_models", None) or []:
                catalog[model] = (MESSAGES_ENTRY_POINT,)

    return catalog


def _collect_openai_model_ids(azure=None, copilot=None, databricks=None) -> list:
    """Sorted id view of the catalog, for membership checks."""
    return sorted(_collect_model_catalog(azure=azure, copilot=copilot, databricks=databricks))


def _openai_model_entry(model_id: str, endpoints=None) -> dict:
    entry = {
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": "databricks-claude-lb",
    }
    # 非标准字段；OpenAI SDK 会忽略未知键。只有核验过的条目才带，避免把
    # 「不知道」说成「都支持」。
    if endpoints:
        entry["supported_endpoints"] = list(endpoints)
    return entry


def _build_openai_models_payload(client_version=None) -> dict:
    """Return a model catalog that satisfies both OpenAI-standard and codex-cli.

    - ``data``  —— OpenAI 官方规范字段（Python/JS SDK 都读它）。完整 catalog，
      含 Databricks Claude；形状与早先完全一致。
    - ``models`` —— Codex 私有字段，必须存在（否则旧版报 "missing field
      `models`"）。早先固定返 `[]`，依赖 codex-cli 回落到 config.toml 的
      `model`；Codex App 26.12（CLI 0.174）不再回落，模型选择器显示 0 个模型。
      现在按 `codex_catalog` 的种子填充，规则三条：
        1. 只列可路由的 slug（与 ``data`` 同一份 `_collect_model_catalog()`）；
        2. 只在请求带 `client_version` 时填充 —— Codex 目录请求总带它；不带
           的调用方保持旧的 `[]`，旧行为一字不改；
        3. 低于条目 `minimal_client_version` 的客户端拿不到该条目，所以旧客户端
           最多退化成旧的 `[]`，不会收到它解析不了的条目。
      Claude 不进 ``models``：种子里没有 Claude 条目（OpenAI 风格入口默认拒
      `claude-*`，套 GPT 的元数据也是错的），它们仍在 ``data`` 里、仍走
      `/v1/messages`，不受这里影响。
    """
    catalog = _collect_model_catalog()
    entries = [_openai_model_entry(model_id, catalog[model_id]) for model_id in sorted(catalog)]
    # 4. 运维可见性规则（`/admin/codex-models`）：隐藏种子条目，或以种子条目为
    #    模板显示种子外的可路由模型。传入带入口的 catalog，让「仅 chat」被排除。
    codex_models = (codex_catalog.build(catalog, client_version, _codex_visibility_rules())
                    if client_version else [])
    return {
        "object": "list",
        "data": entries,
        "models": codex_models,
    }


def _drop_nonpositive_token_limits(body: dict) -> list:
    removed = []
    for field_name in ("max_tokens", "max_completion_tokens"):
        if field_name not in body:
            continue
        value = body.get(field_name)
        if type(value) is int:
            numeric = value
        elif isinstance(value, str) and re.fullmatch(r'[+-]?[0-9]+', value):
            try:
                numeric = int(value)
            except (TypeError, ValueError):
                continue
        else:
            # Preserve invalid types for adapter/upstream validation. Coercing
            # False or 0.5 to zero would silently remove the caller's budget.
            continue
        if numeric <= 0:
            body.pop(field_name, None)
            removed.append(field_name)
    return removed


def _responses_adapter_removed_sampling_fields(chat_body: dict) -> list:
    model = str(chat_body.get("model") or "").strip().lower()
    if model not in OPENAI_CHAT_TO_RESPONSES_MODELS_LOWER:
        return []
    return [
        field for field in RESPONSES_ADAPTER_UNSUPPORTED_SAMPLING_FIELDS
        if field in chat_body and chat_body[field] is not None
    ]


def _strip_unsupported_responses_sampling_fields(body: dict) -> list:
    removed = _responses_adapter_removed_sampling_fields(body)
    for field_name in removed:
        body.pop(field_name, None)
    return removed


def _build_responses_payload_from_chat(chat_body: dict) -> dict:
    return build_chat_payload(chat_body, removed_sampling=_responses_adapter_removed_sampling_fields(chat_body))


def _responses_text(response_json: dict) -> str:
    output_text = response_json.get("output_text")
    if output_text:
        return str(output_text)

    parts = []
    for item in response_json.get("output") or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content") or []:
            if isinstance(content, dict) and content.get("text") is not None:
                parts.append(str(content.get("text")))
    return "".join(parts)


def _responses_tool_calls(response_json: dict) -> Optional[list]:
    calls = []
    for item in response_json.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        call_id = item.get('call_id')
        if (not isinstance(call_id, str) or not call_id or not isinstance(item.get('name'), str)
                or not item['name'] or not isinstance(item.get('arguments'), str)):
            note_failure('invalid_protocol', origin='local')
            raise _SemanticResponseError({'error': {'code': 'invalid_upstream_response',
                'message': 'The upstream tool call is missing its call ID, name or arguments.', 'retryable': False}})
        calls.append({
            "id": call_id,
            "type": "function",
            "function": {
                "name": item['name'],
                "arguments": item['arguments'],
            },
        })
    return calls or None


def _safe_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _responses_usage_to_chat_usage(usage: Optional[dict]) -> Optional[dict]:
    if not usage:
        return None
    prompt_tokens = _safe_int(usage.get("input_tokens"))
    completion_tokens = _safe_int(usage.get("output_tokens"))
    total_tokens = _safe_int(usage.get("total_tokens")) or prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _responses_json_to_chat_completion(response_json: dict, model: str) -> dict:
    tool_calls = _responses_tool_calls(response_json)
    if tool_calls:
        message = {"role": "assistant", "content": _responses_text(response_json) or None, "tool_calls": tool_calls}
        finish_reason = "tool_calls"
    else:
        message = {"role": "assistant", "content": _responses_text(response_json)}
        finish_reason = "stop"
    refusals = [part['refusal'] for item in response_json.get('output', []) if isinstance(item, dict)
                for part in (item.get('content') if isinstance(item.get('content'), list) else [])
                if isinstance(part, dict) and part.get('type') == 'refusal' and isinstance(part.get('refusal'), str)]
    if refusals:
        message['refusal'] = ''.join(refusals)
    if response_json.get('status') == 'incomplete':
        details = response_json.get('incomplete_details')
        reason = details.get('reason') if isinstance(details, dict) else None
        if reason not in ('max_output_tokens', 'content_filter'):
            raise _SemanticResponseError({'error': {'code': 'upstream_incomplete',
                'message': 'The upstream response is incomplete and cannot be represented as a completed Chat response.',
                'retryable': False}})
        finish_reason = 'length' if reason == 'max_output_tokens' else 'content_filter'
    if response_json.get('status') == 'failed' or response_json.get('error'):
        raise _SemanticResponseError({'error': {'code': 'upstream_failed',
            'message': 'The upstream response failed.', 'retryable': False}})

    payload = {
        "id": f"chatcmpl-lb-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
    }
    usage = _responses_usage_to_chat_usage(response_json.get("usage"))
    if usage:
        payload["usage"] = usage
    return payload


def _should_adapt_chat_to_responses(model: str) -> bool:
    return (model or "").strip().lower() in OPENAI_CHAT_TO_RESPONSES_MODELS_LOWER


async def _chat_completion_sse_from_payload(chat_payload: dict, *, include_usage=False):
    chat_id = chat_payload.get("id") or f"chatcmpl-lb-{uuid.uuid4().hex}"
    created = chat_payload.get("created") or int(time.time())
    model = chat_payload.get("model") or "unknown"
    choice = (chat_payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}

    if message.get("tool_calls"):
        if message.get('content'):
            text_chunk = {'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model,
                          'choices': [{'index': 0, 'delta': {'content': message['content']}, 'finish_reason': None}]}
            note_content_offered(True)
            yield ('data: ' + json.dumps(text_chunk, ensure_ascii=False) + '\n\n').encode()
        delta = {"tool_calls": [dict(call, index=index) for index, call in enumerate(message["tool_calls"])]}
        chunk = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        note_content_offered(True)
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()
        finish_reason = "tool_calls"
    else:
        text = message.get("content") or ""
        chunk_size = 220
        if not text:
            chunks = [""]
        else:
            chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
        for part in chunks:
            chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
            }
            note_content_offered(bool(part))
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()
        finish_reason = "stop"

    if message.get('refusal'):
        refusal_chunk = {'id': chat_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model,
                         'choices': [{'index': 0, 'delta': {'refusal': message['refusal']}, 'finish_reason': None}]}
        note_content_offered(True)
        yield ('data: ' + json.dumps(refusal_chunk, ensure_ascii=False) + '\n\n').encode()
    finish_reason = choice.get('finish_reason') or finish_reason
    final_chunk = {
        "id": chat_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n".encode()
    if include_usage and isinstance(chat_payload.get('usage'), dict):
        yield ('data: ' + json.dumps({'id': chat_id, 'object': 'chat.completion.chunk',
               'created': created, 'model': model, 'choices': [], 'usage': chat_payload['usage']}) + '\n\n').encode()
    yield b"data: [DONE]\n\n"


async def _route_chat_via_responses(body: dict, stream: bool, request_id: Optional[str] = None,
                                    disconnect_checker=None):
    note_parameter_drops(_responses_adapter_removed_sampling_fields(body))
    responses_body = _build_responses_payload_from_chat(body)
    model = responses_body.get("model", body.get("model", "unknown"))
    rid = request_id or "-"
    removed_sampling_fields = _responses_adapter_removed_sampling_fields(body)
    note_parameter_drops(removed_sampling_fields)
    if removed_sampling_fields:
        logger.info(
            f"[Chat->Responses][{rid}] removed unsupported Responses params for model={model}: "
            f"{', '.join(removed_sampling_fields)}",
            extra={
                "request_id": request_id,
                "model": model,
                "removed_params": removed_sampling_fields,
            },
        )
    logger.info(f"[Chat->Responses][{rid}] model={model}, stream={stream} (buffered)")
    upstream_call = _route_openai_responses(
        responses_body, stream=False, request_id=request_id,
        disconnect_checker=disconnect_checker,
    )
    if disconnect_checker is not None:
        response = await _await_with_disconnect(upstream_call, disconnect_checker)
    else:
        response = await upstream_call
    if not isinstance(response, JSONResponse):
        raise HTTPException(status_code=502, detail={"error": {"message": "Responses adapter expected a JSON response"}})

    try:
        response_json = json.loads(response.body.decode("utf-8"))
    except Exception as e:
        raise HTTPException(status_code=502, detail={"error": {"message": f"Responses adapter failed to parse upstream JSON: {e}"}}) from e

    chat_payload = _responses_json_to_chat_completion(response_json, str(model))
    note_reported_model(response_json.get('model'))
    note_json_result(chat_payload, 'chat', observe_model=False)
    if stream:
        note_parameter_transforms({'stream.buffered'})
        return StreamingResponse(
            _chat_completion_sse_from_payload(chat_payload, include_usage=bool((body.get('stream_options') or {}).get('include_usage'))),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-LB-Stream-Mode": "buffered-adapter",
            },
        )
    return JSONResponse(content=chat_payload, status_code=response.status_code, headers={'X-LB-Stream-Mode': 'buffered-adapter'})


def _copilot_endpoint_diagnostics(model: str, api_type: Optional[str] = None) -> list:
    if not copilot_proxy:
        return []
    now = int(time.time())
    diagnostics = []
    load_balancer = getattr(copilot_proxy, "load_balancer", None)
    for ep in getattr(load_balancer, "endpoints", []):
        remaining = ep.session_token_expires_at - now if ep.session_token else 0
        diagnostics.append({
            "name": ep.name,
            "circuit_open": ep.circuit_open,
            "model_allowed": (not ep.models or model in ep.models),
            "api_allowed": api_type is None or api_type in ep.api_types,
            "api_types": list(ep.api_types),
            "available": load_balancer.is_available(ep, model=model, api_type=api_type),
            "models_mode": "wildcard" if not ep.models else "allowlist",
            "has_session_token": bool(ep.session_token),
            "session_token_remaining_seconds": max(0, remaining),
            "total_errors": ep.total_errors,
        })
    return diagnostics


def _summarize_copilot_status(model: str, api_type: Optional[str] = None) -> str:
    diagnostics = _copilot_endpoint_diagnostics(model, api_type)
    if not copilot_proxy:
        return "Copilot not configured"
    if not diagnostics:
        return "Copilot configured with no endpoints"
    allowed = [d for d in diagnostics if d["model_allowed"] and d["api_allowed"]]
    selectable = [d for d in allowed if d["available"]]
    if not allowed:
        return f"Copilot has no endpoint allowing model '{model}' and API {api_type or 'any'}"
    if not selectable:
        names = ", ".join(d["name"] for d in allowed)
        return f"Copilot endpoints allowing model '{model}' are unavailable/circuit-open: {names}"
    names = ", ".join(d["name"] for d in selectable)
    return f"Copilot has selectable endpoint(s) for model '{model}': {names}"


def _request_auth_header_names(request: Request) -> list:
    names = []
    for name in ("authorization", "api-key", "x-api-key"):
        if request.headers.get(name):
            names.append(name)
    return names


def _log_openai_request(request_id: str, route: str, request: Request, body: dict, body_size: int, stream: bool):
    ua = (request.headers.get('user-agent') or '')[:256].lower()
    client_class = next((name for name in ('openclaw', 'codex', 'claude', 'openai', 'curl') if name in ua), 'other')
    # Client class is a hint, never a trusted tenant or authorization claim.
    log_event({'kind': 'lb_request_received', 'request_id': request_id, 'route': route,
               'body_size_bytes': body_size, 'stream': stream, 'client_class': client_class})


async def _route_openai(body: dict, stream: bool, api_type: str, request_id: Optional[str] = None,
                        disconnect_checker=None):
    """OpenAI 风格入口的通用路由：Copilot 优先 → Azure fallback；
    避免 fallback 时被 Azure 抛误导性 404（Azure 没该 deployment 但显示 'No endpoint available'）"""
    model = body.get("model", "")
    _reject_anthropic_on_openai(model)
    _reject_decision_model_on_openai(model, api_type)
    _reject_image_model_on_openai(model, api_type)

    azure_supports = _azure_supports_model(model)
    copilot_can = copilot_proxy is not None and copilot_proxy.can_handle(model, api_type)

    # per-key 渠道限制：**只做减法**。不新增候选、不改 Copilot 优先 → Azure
    # fallback 的既有顺序，所以不触碰 CLAUDE.md 的路由不变量。
    allowed = _allowed_providers(_CURRENT_TENANT.get())
    if allowed != ALL_PROVIDERS:
        could_serve = copilot_can or azure_supports
        copilot_can = copilot_can and 'copilot' in allowed
        azure_supports = azure_supports and 'azure_openai' in allowed
        # 过滤前有人能服务、过滤后没有 → 是策略拒绝，不是容量问题。
        if could_serve and not (copilot_can or azure_supports):
            _reject_provider(allowed, model)

    rid = request_id or "-"
    copilot_status = _summarize_copilot_status(model, api_type)

    logger.info(
        f"[route][{rid}] api_type={api_type} model={model} stream={stream} "
        f"copilot_configured={copilot_proxy is not None} copilot_can={copilot_can} "
        f"azure_configured={azure_proxy is not None} azure_supports={azure_supports}; {copilot_status}",
        extra={
            "request_id": request_id,
            "api_type": api_type,
            "model": model,
            "stream": stream,
            "copilot_configured": copilot_proxy is not None,
            "copilot_can": copilot_can,
            "copilot_endpoint_diagnostics": _copilot_endpoint_diagnostics(model, api_type),
            "azure_configured": azure_proxy is not None,
            "azure_supports": azure_supports,
        },
    )

    if api_type == "responses":
        copilot_call = copilot_proxy.proxy_responses if copilot_proxy else None
        azure_call = azure_proxy.proxy_responses if azure_proxy else None
    else:
        copilot_call = copilot_proxy.proxy_chat_completions if copilot_proxy else None
        azure_call = azure_proxy.proxy_chat_completions if azure_proxy else None

    # 都不能处理 → 早返回，且消息明确说明每个 provider 状态
    if not copilot_can and not azure_supports:
        if copilot_proxy and copilot_proxy.supports_model(model, api_type):
            raise copilot_proxy.load_balancer.unavailable(
                [ep for ep in copilot_proxy.load_balancer.endpoints if ep.supports(model, api_type)],
                model=model, api_type=api_type, payload=body)
        msg = _build_no_provider_message(model, api_type)
        raise HTTPException(status_code=404, detail={"error": {"message": msg}})

    copilot_failure: Optional[str] = None

    # 尝试顺序由 per-model 偏好决定；默认仍是 Copilot 优先 → Azure fallback。
    # 偏好只重排，不筛除，所以 fallback 能力保留。
    order = _openai_provider_order(model)
    if order[0] == "azure_openai" and azure_supports:
        # Azure 优先：失败后仍可落到 Copilot（与默认方向对称）。
        try:
            return await azure_call(body, stream=stream)
        except HTTPException as e:
            retryable = (e.status_code >= 500 or (
                e.status_code == 503 and isinstance(e.detail, dict)
                and e.detail.get("error", {}).get("code") == "endpoint_unavailable"))
            if not (retryable and copilot_can):
                raise
            azure_failure = f"Azure error {e.status_code}"
            logger.info(f"[route][{rid}] Azure (preferred) failed for '{model}' "
                        f"({e.status_code}), falling back to Copilot")
            try:
                if disconnect_checker is not None:
                    return await copilot_call(body, stream=stream,
                                              disconnect_checker=disconnect_checker,
                                              request_id=request_id)
                return await copilot_call(body, stream=stream, request_id=request_id)
            except HTTPException as inner:
                detail = inner.detail
                if isinstance(detail, dict) and "error" in detail:
                    detail["error"]["azure_attempt"] = azure_failure
                raise HTTPException(status_code=inner.status_code, detail=detail,
                                    headers=inner.headers) from inner

    # 1) 优先 Copilot
    if copilot_can:
        try:
            if disconnect_checker is not None:
                return await copilot_call(
                    body, stream=stream,
                    disconnect_checker=disconnect_checker,
                    request_id=request_id,
                )
            return await copilot_call(body, stream=stream, request_id=request_id)
        except _UnsupportedModelError as e:
            copilot_failure = f"Copilot does not support model: {e}"
            if azure_supports:
                logger.info(f"[route][{rid}] Copilot rejected '{model}' ({e}), falling back to Azure")
            else:
                logger.warning(f"[route][{rid}] Copilot rejected '{model}' and no Azure deployment for fallback: {e}")
                raise HTTPException(
                    status_code=404,
                    detail={"error": {
                        "message": f"Copilot upstream rejected model '{model}', and Azure is not configured for fallback. Original Copilot error: {e}",
                        "code": "unsupported_model",
                        "provider": "copilot",
                        "model": model,
                        "copilot_status": copilot_status,
                    }},
                ) from e
        except HTTPException as e:
            # Copilot 内部 503（全熔断 / token 失效）→ 看 Azure 能不能接
            if (e.status_code == 503 and isinstance(e.detail, dict)
                    and e.detail.get("error", {}).get("code") == "endpoint_unavailable"):
                copilot_failure = f"Copilot transient error {e.status_code}: {e.detail.get('error',{}).get('message','')}"
                if azure_supports:
                    logger.info(f"[route][{rid}] Copilot unavailable for '{model}' ({e.status_code}), trying Azure")
                else:
                    # Copilot 暂时不可用 + Azure 没这个模型 → 不能 fallback；返回明确 503
                    logger.warning(f"[route][{rid}] Copilot unavailable and no Azure fallback for '{model}': {e.detail}")
                    raise HTTPException(
                        status_code=503, headers=e.headers,
                        detail={"error": {"code": "endpoint_unavailable", "message":
                            f"Copilot temporarily unavailable for model '{model}' ({e.status_code}); "
                            f"Azure has no deployment to fall back to. "
                            f"Original Copilot error: {e.detail.get('error',{}).get('message','')}",
                            "copilot_status": copilot_status}},
                    ) from e
            else:
                # 4xx 客户端错误：直接返回原错误，不 fallback
                raise

    # 2) Azure fallback（只有 Azure 真支持时才走）
    if azure_supports:
        try:
            return await azure_call(body, stream=stream)
        except HTTPException as e:
            # Azure 失败也不再 fallback（已经是末端了），但消息里附上 Copilot 失败原因便于排查
            if copilot_failure:
                detail = e.detail
                if isinstance(detail, dict) and "error" in detail:
                    detail["error"]["copilot_attempt"] = copilot_failure
                raise HTTPException(status_code=e.status_code, detail=detail, headers=e.headers) from e
            raise

    # 不应该走到这（前面早返回了）；保险起见
    raise HTTPException(status_code=404, detail={"error": {"message": _build_no_provider_message(model, api_type)}})


def _build_no_provider_message(model: str, api_type: Optional[str] = None) -> str:
    parts = []
    if copilot_proxy:
        parts.append(_summarize_copilot_status(model, api_type))
    else:
        parts.append("Copilot not configured")
    if azure_proxy:
        parts.append(f"Azure has no deployment for '{model}'")
    else:
        parts.append("Azure not configured")
    return f"No provider available for model '{model}': {'; '.join(parts)}"


async def _route_openai_chat(body: dict, stream: bool, request_id: Optional[str] = None,
                             disconnect_checker=None):
    if _should_adapt_chat_to_responses(body.get("model", "")):
        return await _route_chat_via_responses(
            body, stream, request_id=request_id,
            disconnect_checker=disconnect_checker,
        )
    return await _route_openai(
        body, stream, "chat", request_id=request_id,
        disconnect_checker=disconnect_checker,
    )


async def _route_responses_via_chat(body: dict, stream: bool, request_id: Optional[str] = None,
                                   disconnect_checker=None):
    """Responses 请求 → chat 路由 → Responses 响应。见 responses_chat_bridge 的模块说明。

    走**完整的** `_route_openai(api_type='chat')`：账户策略、per-key allowlist、
    per-model 优先序、Azure fallback、用量与计价全部沿用 chat 面，桥只负责形状。
    上游在发出任何字节前失败时，`_route_openai` 抛出的 HTTPException 原样上抛（客户端
    拿到真实状态码）；流开始之后的失败在桥里变成 `response.failed`。
    """
    rid = request_id or "-"
    try:
        chat_body, ctx = responses_chat_bridge.responses_to_chat(body)
    except responses_chat_bridge.BridgeError as e:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "unsupported_for_bridged_model", "type": "invalid_request_error",
            "message": f"{body.get('model')} is served on /v1/responses through a Chat Completions "
                       f"bridge, which cannot represent this request: {e}"}}) from e
    note_parameter_transforms({'other'})
    if ctx.dropped_tools:
        note_parameter_drops({'tools'})
    logger.info(f"[Responses->Chat][{rid}] model={ctx.model} stream={stream} "
                f"messages={len(chat_body.get('messages', []))} tools={len(chat_body.get('tools', []))} "
                f"dropped_hosted_tools={ctx.dropped_tools or '-'} effort={chat_body.get('reasoning_effort', '-')}")
    upstream = await _route_openai(chat_body, stream, "chat", request_id=request_id,
                                   disconnect_checker=disconnect_checker)
    passthrough = {k: v for k, v in getattr(upstream, "headers", {}).items()
                   if k.lower() in ("x-request-id", "openai-request-id", "x-should-retry")}
    headers = {**passthrough, "X-LB-Protocol-Bridge": "responses-to-chat"}
    if not stream:
        if not isinstance(upstream, JSONResponse):
            raise HTTPException(status_code=502, detail={"error": {
                "code": "invalid_upstream_response", "message": "Bridge expected a JSON chat completion"}})
        chat_json = json.loads(upstream.body.decode("utf-8"))
        return JSONResponse(responses_chat_bridge.chat_json_to_response(chat_json, ctx),
                            status_code=upstream.status_code, headers=headers)
    if not isinstance(upstream, StreamingResponse):
        raise HTTPException(status_code=502, detail={"error": {
            "code": "invalid_upstream_response", "message": "Bridge expected a chat SSE stream"}})
    source = upstream.body_iterator

    async def raw():
        async for chunk in source:
            yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")

    async def release_upstream():
        # 必须在生成器之外持有 source：一个从未启动的 async generator 被 aclose 时
        # 不会执行它的 finally，客户端在第一帧之前断开就会漏掉上游 lease。
        close = getattr(source, "aclose", None)
        if close is not None:
            await _finish_cleanup(close())
    return _LifecycleStreamingResponse(
        _LifecycleAsyncIterator(responses_chat_bridge.chat_sse_to_responses_sse(raw(), ctx), release_upstream),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no",
                 **headers})


async def _route_openai_responses(body: dict, stream: bool, request_id: Optional[str] = None,
                                  disconnect_checker=None):
    if responses_chat_bridge.should_bridge(body.get("model"), enabled=RESPONSES_CHAT_BRIDGE_MODELS):
        return await _route_responses_via_chat(body, stream, request_id=request_id,
                                               disconnect_checker=disconnect_checker)
    removed_sampling_fields = _strip_unsupported_responses_sampling_fields(body)
    note_parameter_drops(removed_sampling_fields)
    if removed_sampling_fields:
        rid = request_id or "-"
        logger.info(
            f"[Responses][{rid}] removed unsupported Responses params for model={body.get('model')}: "
            f"{', '.join(removed_sampling_fields)}",
            extra={
                "request_id": request_id,
                "model": body.get("model"),
                "removed_params": removed_sampling_fields,
            },
        )
    # 选择器档位来自模板，可能超出模型实测可用范围（grok-4.7 不认 ultra）：降到
    # 最近可用档而不是让上游 400。只作用于 effort_compat 名单内的模型。
    clamped = clamp_responses_effort(body)
    if clamped:
        note_parameter_transforms({'reasoning_effort'})
        logger.info(f"[Responses][{request_id or '-'}] reasoning.effort {clamped[0]} -> {clamped[1]} "
                    f"for model={body.get('model')} (outside verified levels)")
    if codex_request_compat.needs_compat(body.get("model")):
        return await _route_responses_compat(body, stream, request_id=request_id,
                                             disconnect_checker=disconnect_checker)
    return await _route_openai(
        body, stream, "responses", request_id=request_id,
        disconnect_checker=disconnect_checker,
    )


async def _route_responses_compat(body: dict, stream: bool, request_id: Optional[str] = None,
                                  disconnect_checker=None):
    """原生 Responses，但先把 Codex App 的 OpenAI 专属扩展降成普通 function 工具。

    2026-12-18 实测 grok-4.7 对 additional_tools / namespace / custom 工具 / agent_message /
    无工具的 tool_choice 每一项都回 400。返回的函数调用按请求自己的工具表还原，App 才认得。
    """
    try:
        normalized, ctx = codex_request_compat.normalize(body)
    except codex_request_compat.CompatError as e:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "unsupported_for_model", "type": "invalid_request_error",
            "message": f"{body.get('model')} does not support this request shape: {e}"}}) from e
    if normalized != body:
        note_parameter_transforms({'tools'})
    if ctx.dropped_tools:
        note_parameter_drops({'tools'})
    logger.info(f"[Responses compat][{request_id or '-'}] model={body.get('model')} "
                f"tools={len(normalized.get('tools') or [])} dropped_hosted_tools={ctx.dropped_tools or '-'}")
    upstream = await _route_openai(normalized, stream, "responses", request_id=request_id,
                                   disconnect_checker=disconnect_checker)
    if not codex_request_compat.needs_restore(ctx):
        return upstream
    if isinstance(upstream, JSONResponse):
        payload = codex_request_compat.restore_response(json.loads(upstream.body.decode("utf-8")), ctx)
        headers = {k: v for k, v in upstream.headers.items() if k.lower() not in ("content-length", "content-type")}
        return JSONResponse(payload, status_code=upstream.status_code, headers=headers)
    if isinstance(upstream, StreamingResponse):
        source = upstream.body_iterator

        async def raw():
            async for chunk in source:
                yield chunk if isinstance(chunk, bytes) else chunk.encode("utf-8")

        async def release_upstream():
            close = getattr(source, "aclose", None)
            if close is not None:
                await _finish_cleanup(close())
        headers = {k: v for k, v in upstream.headers.items() if k.lower() not in ("content-length", "content-type")}
        return _LifecycleStreamingResponse(
            _LifecycleAsyncIterator(codex_request_compat.restore_responses_sse(raw(), ctx), release_upstream),
            status_code=upstream.status_code, media_type="text/event-stream", headers=headers)
    return upstream


def _verify_optional_models_auth(request: Request, x_api_key: Optional[str] = None):
    actual_key = _extract_api_key(request, x_api_key)
    if actual_key and not _verify_lb_api_key(actual_key):
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})


_DISCONNECT_CHECKER_WARNED = {"parsed": False, "fallback": False}


def _stream_disconnect_checker(request: Request, stream: bool):
    """Use Request.is_disconnected only when it cannot race Starlette's receive listener.

    ASGI spec 2.4 clarified how `receive` co-existence works with
    `Request.is_disconnected`; earlier versions would race with Starlette's own
    receive listener and corrupt one another. When the server reports an older
    version we return ``None`` so the Copilot connection monitor falls back to
    "owner task finished" as its only disconnect signal — the safety net still
    catches the common case, but latency to detect a client hangup grows to the
    order of ``COPILOT_STREAM_MONITOR_INTERVAL``. Warn once so operators know
    they lost the fast path (e.g. after a uvicorn downgrade).
    """
    if not stream:
        return None
    try:
        spec_version = tuple(
            int(part) for part in request.scope.get("asgi", {}).get("spec_version", "2.0").split(".")
        )
    except (TypeError, ValueError):
        if not _DISCONNECT_CHECKER_WARNED["parsed"]:
            logger.warning(
                "[Copilot] ASGI spec_version missing/unparseable in scope; "
                "downstream disconnect fast-path disabled. Streams will only "
                "be reclaimed after the owner task completes."
            )
            _DISCONNECT_CHECKER_WARNED["parsed"] = True
        return None
    if spec_version < (2, 4):
        if not _DISCONNECT_CHECKER_WARNED["fallback"]:
            logger.warning(
                "[Copilot] ASGI spec_version=%s < 2.4; Request.is_disconnected "
                "would race Starlette's receive listener. Fast disconnect path "
                "disabled; monitor will rely on owner-task completion only.",
                ".".join(str(p) for p in spec_version),
            )
            _DISCONNECT_CHECKER_WARNED["fallback"] = True
        return None
    return request.is_disconnected


@app.get("/models")
@app.get("/v1/models")
async def openai_models(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    # Databricks 也计入：它的 Claude 模型在目录里（走 /v1/messages），只配
    # Databricks 时清单不应为空。
    if not (azure_proxy or copilot_proxy or proxy):
        raise HTTPException(status_code=404, detail={"error": {"message": "No provider (Databricks / Azure / Copilot) configured"}})
    _verify_optional_models_auth(request, x_api_key)
    return JSONResponse(content=_build_openai_models_payload(
        client_version=request.query_params.get("client_version")))


@app.get("/models/{model_id}")
@app.get("/v1/models/{model_id}")
async def openai_model(model_id: str, request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    if not (azure_proxy or copilot_proxy or proxy):
        raise HTTPException(status_code=404, detail={"error": {"message": "No provider (Databricks / Azure / Copilot) configured"}})
    _verify_optional_models_auth(request, x_api_key)
    catalog = _collect_model_catalog()
    if model_id not in catalog:
        raise HTTPException(status_code=404, detail={"error": {"message": f"Model '{model_id}' is not listed by this proxy"}})
    return JSONResponse(content=_openai_model_entry(model_id, catalog[model_id]))


@app.get("/v1/responses")
@app.get("/v1/responses/{tail:path}")
async def responses_get_unsupported(request: Request, tail: Optional[str] = None):
    """Explicitly reject GET polling on /v1/responses.

    Codex 客户端会先 POST 创建 response，然后周期 GET 拉取状态。本 LB 只支持同步 POST（以 SSE 直接回流），没有
    服务器端 response 持久化。直接回 501 Not Implemented，带 error.type="unsupported_endpoint"，避免
    404/405 触发客户端指数重试风暴。
    """
    return JSONResponse(
        status_code=501,
        headers={"Allow": "POST"},
        content={
            "error": {
                "type": "unsupported_endpoint",
                "code": "responses_get_not_supported",
                "message": (
                    "This proxy only supports POST /v1/responses with streaming SSE. "
                    "GET /v1/responses (background/polling mode) is not implemented; "
                    "submit requests inline via POST and consume the SSE stream."
                ),
            }
        },
    )


@app.post("/v1/responses")
async def responses(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    # Honour inbound request id when the upstream proxy / ingress already
    # assigned one so log correlation survives an extra hop.
    request_id = (
        safe_id(request.headers.get("x-request-id"))
        or safe_id(request.headers.get("openai-request-id"))
        or f"req_{uuid.uuid4().hex[:8]}"
    )
    request.state.request_id = request_id
    if not (azure_proxy or copilot_proxy):
        raise HTTPException(status_code=404, detail={"error": {"message": "No OpenAI-style provider (Azure / Copilot) configured"}})

    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        logger.warning(
            f"[OpenAICompat][{request_id}] auth failed route=/v1/responses auth_headers={_request_auth_header_names(request)}"
        )
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    request.state.tenant = _lookup_tenant(actual_key) or "default"  # P3.2
    _CURRENT_TENANT.set(request.state.tenant)
    _note_tenant_request(request.state.tenant)
    set_parameter_policy(request.headers.get('x-lb-strict-parameters'), image_trim=request.headers.get('x-lb-image-trim'))

    body_bytes = await _read_bounded_request_body(request)
    if len(body_bytes) > MAX_RAW_REQUEST_SIZE:
        raise HTTPException(status_code=413, detail={"error": {"type": "request_too_large",
            "message": f"Request exceeds LB raw limit ({MAX_RAW_REQUEST_SIZE/1024/1024:.0f}MB)"}})
    try:
        body = json.loads(body_bytes)
        if not isinstance(body, dict):
            raise ValueError('JSON body must be an object')
        if 'model' in body and (not isinstance(body['model'],str) or not body['model'].strip()):
            raise ValueError('model must be a nonempty string')
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": {"message": f"Invalid JSON body: {e}"}})
    stream = body.get("stream", False)
    note_request_context(body.get("model"), stream=stream, body_size=len(body_bytes))
    _log_openai_request(request_id, "/v1/responses", request, body, len(body_bytes), stream)
    await prepare_images_async(body, route="/v1/responses")
    logger.info(f"[Responses] model={body.get('model')}, stream={stream}")
    return await _route_openai_responses(
        body, stream=stream, request_id=request_id,
        disconnect_checker=_stream_disconnect_checker(request, stream),
    )


@app.post("/v1/decision")
async def decision(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """Microsoft Decision 透传：请求与响应都是上游原样形状，只把 base URL 换成网关。"""
    request_id = (safe_id(request.headers.get("x-request-id")) or f"req_{uuid.uuid4().hex[:8]}")
    request.state.request_id = request_id
    # 先鉴权再报配置：未鉴权的调用方不该探得出网关配了哪些 provider。
    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        logger.warning(f"[Decision][{request_id}] auth failed auth_headers={_request_auth_header_names(request)}")
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    if not azure_proxy:
        raise HTTPException(status_code=404, detail={"error": {"message": "No Azure provider configured"}})
    request.state.tenant = _lookup_tenant(actual_key) or "default"
    _CURRENT_TENANT.set(request.state.tenant)
    _note_tenant_request(request.state.tenant)

    body_bytes = await _read_bounded_request_body(request)
    if len(body_bytes) > MAX_RAW_REQUEST_SIZE:
        raise HTTPException(status_code=413, detail={"error": {"type": "request_too_large",
            "message": f"Request exceeds LB raw limit ({MAX_RAW_REQUEST_SIZE/1024/1024:.0f}MB)"}})
    try:
        body = json.loads(body_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": {"message": f"Invalid JSON body: {e}"}})
    problem = decision_request_error(body)
    if problem:
        raise HTTPException(status_code=400, detail={"error": {"code": "invalid_request", "message": problem}})
    model = body["model"]
    note_request_context(model, stream=False, body_size=len(body_bytes))
    _log_openai_request(request_id, "/v1/decision", request, body, len(body_bytes), False)
    if model not in _decision_models():
        raise HTTPException(status_code=404, detail={"error": {
            "code": "model_not_found", "message": f"No decision deployment for model '{model}'"}})
    allowed = _allowed_providers(request.state.tenant)
    if "azure_openai" not in allowed:
        _reject_provider(allowed, model)
    return await azure_proxy.proxy_decision(body)


async def _route_images(request: "ImageRequest", operation: str, request_id: Optional[str] = None):
    """图像入口的路由：与 `_route_openai` 同一套 provider 规则的非流式子集。

    顺序取 per-model 偏好（默认 Copilot 优先 → Azure），只重排不筛除；per-key
    allowlist 只做减法。Copilot 只有在**明确未支持该模型**或**全部不可用**时才
    交给 Azure，执行状态不明的失败不换 provider 重放。
    """
    model = request.model
    copilot_can = copilot_proxy is not None and copilot_proxy.can_handle(model, "images")
    azure_can = (azure_proxy is not None
                 and azure_proxy.load_balancer.select_endpoint_for_model(model, api_type="images") is not None)
    allowed = _allowed_providers(_CURRENT_TENANT.get())
    if allowed != ALL_PROVIDERS:
        could_serve = copilot_can or azure_can
        copilot_can = copilot_can and "copilot" in allowed
        azure_can = azure_can and "azure_openai" in allowed
        if could_serve and not (copilot_can or azure_can):
            _reject_provider(allowed, model)
    logger.info(f"[route][{request_id or '-'}] api_type=images op={operation} model={model} "
                f"copilot_can={copilot_can} azure_supports={azure_can}")
    if not (copilot_can or azure_can):
        if copilot_proxy and copilot_proxy.supports_model(model, "images"):
            raise copilot_proxy.load_balancer.unavailable(
                [ep for ep in copilot_proxy.load_balancer.endpoints if ep.supports(model, "images")],
                model=model, api_type="images", payload=request.fields)
        raise HTTPException(status_code=404, detail={"error": {
            "code": "model_not_found", "message": f"No image route for model '{model}'"}})

    async def copilot_call():
        return await copilot_proxy.proxy_images(request, operation, request_id=request_id)

    async def azure_call():
        return await azure_proxy.proxy_images(request, operation)

    order = [p for p in _openai_provider_order(model)
             if (p == "copilot" and copilot_can) or (p == "azure_openai" and azure_can)]
    calls = {"copilot": copilot_call, "azure_openai": azure_call}
    for index, provider in enumerate(order):
        last = index == len(order) - 1
        try:
            return await calls[provider]()
        except _UnsupportedModelError as e:
            if last:
                raise HTTPException(status_code=404, detail={"error": {
                    "code": "unsupported_model", "provider": provider, "model": model,
                    "message": f"Upstream rejected image model '{model}': {e}"}}) from e
        except HTTPException as e:
            unavailable = (e.status_code == 503 and isinstance(e.detail, dict)
                           and e.detail.get("error", {}).get("code") == "endpoint_unavailable")
            if last or not unavailable:
                raise
        logger.info(f"[route][{request_id or '-'}] {provider} could not serve image model '{model}', trying next")
    raise HTTPException(status_code=404, detail={"error": {"message": f"No image route for model '{model}'"}})


async def _images_entry(request: Request, x_api_key: Optional[str], operation: str):
    request_id = (safe_id(request.headers.get("x-request-id")) or f"req_{uuid.uuid4().hex[:8]}")
    request.state.request_id = request_id
    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        logger.warning(f"[Images][{request_id}] auth failed auth_headers={_request_auth_header_names(request)}")
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    request.state.tenant = _lookup_tenant(actual_key) or "default"
    _CURRENT_TENANT.set(request.state.tenant)
    _note_tenant_request(request.state.tenant)

    body_bytes = await _read_bounded_request_body(request)
    if len(body_bytes) > MAX_RAW_REQUEST_SIZE:
        raise HTTPException(status_code=413, detail={"error": {"type": "request_too_large",
            "message": f"Request exceeds LB raw limit ({MAX_RAW_REQUEST_SIZE/1024/1024:.0f}MB)"}})
    content_type = request.headers.get("content-type", "")
    if content_type.lower().startswith("multipart/form-data"):
        image_request = ImageRequest.from_multipart(body_bytes, content_type)
    else:
        try:
            parsed = json.loads(body_bytes)
        except Exception as e:
            raise HTTPException(status_code=400, detail={"error": {"message": f"Invalid JSON body: {e}"}})
        image_request = ImageRequest.from_json(parsed)
    note_request_context(image_request.model, stream=False, body_size=len(body_bytes))
    log_event({'kind': 'lb_request_received', 'request_id': request_id,
               'route': f"/v1/images/{operation}", 'body_size_bytes': len(body_bytes),
               'stream': False, **image_request.log_view()})
    return await _route_images(image_request, operation, request_id=request_id)


@app.post("/v1/images/generations")
async def images_generations(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """OpenAI Images 生成：JSON 请求体，原样透传，只改写 model。"""
    return await _images_entry(request, x_api_key, "generations")


@app.post("/v1/images/edits")
async def images_edits(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """OpenAI Images 编辑：multipart（官方 SDK 形状）或 JSON（`images: [{image_url}]`）。"""
    return await _images_entry(request, x_api_key, "edits")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    # Honour inbound request id when the upstream proxy / ingress already
    # assigned one so log correlation survives an extra hop.
    request_id = (
        safe_id(request.headers.get("x-request-id"))
        or safe_id(request.headers.get("openai-request-id"))
        or f"req_{uuid.uuid4().hex[:8]}"
    )
    request.state.request_id = request_id
    if not (azure_proxy or copilot_proxy):
        raise HTTPException(status_code=404, detail={"error": {"message": "No OpenAI-style provider (Azure / Copilot) configured"}})

    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        logger.warning(
            f"[OpenAICompat][{request_id}] auth failed route=/v1/chat/completions auth_headers={_request_auth_header_names(request)}"
        )
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    request.state.tenant = _lookup_tenant(actual_key) or "default"  # P3.2
    _CURRENT_TENANT.set(request.state.tenant)
    _note_tenant_request(request.state.tenant)
    set_parameter_policy(request.headers.get('x-lb-strict-parameters'), image_trim=request.headers.get('x-lb-image-trim'))

    body_bytes = await _read_bounded_request_body(request)
    if len(body_bytes) > MAX_RAW_REQUEST_SIZE:
        raise HTTPException(status_code=413, detail={"error": {"type": "request_too_large",
            "message": f"Request exceeds LB raw limit ({MAX_RAW_REQUEST_SIZE/1024/1024:.0f}MB)"}})
    try:
        body = json.loads(body_bytes)
        if not isinstance(body, dict):
            raise ValueError('JSON body must be an object')
        if 'model' in body and (not isinstance(body['model'],str) or not body['model'].strip()):
            raise ValueError('model must be a nonempty string')
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": {"message": f"Invalid JSON body: {e}"}})
    stream = body.get("stream", False)
    note_request_context(body.get("model"), stream=stream, body_size=len(body_bytes))
    _log_openai_request(request_id, "/v1/chat/completions", request, body, len(body_bytes), stream)
    await prepare_images_async(body, route="/v1/chat/completions")
    removed_token_fields = _drop_nonpositive_token_limits(body)
    if removed_token_fields:
        note_parameter_drops(removed_token_fields)
        logger.info(f"[Chat] removed non-positive token fields: {', '.join(removed_token_fields)}")
    logger.info(f"[Chat] model={body.get('model')}, stream={stream}")
    disconnect_checker = _stream_disconnect_checker(request, stream)
    if stream and _should_adapt_chat_to_responses(body.get("model", "")):
        # The adapter buffers before Starlette starts a response, so it is the only
        # consumer of receive and can safely poll disconnects on every ASGI version.
        disconnect_checker = request.is_disconnected
    return await _route_openai_chat(
        body, stream=stream, request_id=request_id,
        disconnect_checker=disconnect_checker,
    )


@app.post("/api/event_logging/batch")
async def event_logging():
    return {"status": "ok"}


@app.get("/health")
async def health():
    """向后兼容的健康检查（等价于 /health/live）"""
    return {"status": "healthy"}


@app.get("/health/live")
async def health_live():
    """Liveness probe：进程能响应即视为存活，不检查任何依赖。
    K8s livenessProbe 用这个，避免上游故障导致 Pod 被 kill 重启。
    """
    return {"status": "alive"}


@app.get("/health/ready")
async def health_ready():
    """Readiness probe：检查依赖是否就绪。
    任一关键依赖失败 → 503，K8s 把 Pod 移出 Service endpoints。
    - Each configured provider needs a CLOSED or recovery-eligible endpoint.
    - Empty endpoint lists are disabled; no configured routes is not ready.
    - Copilot additionally needs valid cached auth, without known auth failure.
    - HALF_OPEN eligibility does not claim or certify successful inference.
    """
    issues = []

    if not any(instance and instance.load_balancer.endpoints
               for instance in (proxy, azure_proxy, copilot_proxy)):
        issues.append("routing: no configured endpoints")

    if proxy and proxy.load_balancer.endpoints:
        if not any(proxy.load_balancer.is_available(ep, readiness=True) for ep in proxy.load_balancer.endpoints):
            issues.append("databricks: no available endpoints (all circuits open)")

    if azure_proxy and azure_proxy.load_balancer.endpoints:
        if not any(azure_proxy.load_balancer.is_available(ep, readiness=True) for ep in azure_proxy.load_balancer.endpoints):
            issues.append("azure_openai: no available endpoints (all circuits open)")

    if copilot_proxy and copilot_proxy.load_balancer.endpoints:
        if not copilot_proxy.is_any_endpoint_healthy():
            issues.append("github_copilot: no healthy endpoint (token invalid or all circuits open)")

    if issues:
        raise HTTPException(status_code=503, detail={"status": "not_ready", "issues": issues})
    return {"status": "ready"}


@app.get('/health/accepting')
async def health_accepting():
    """Local routing readiness; shared provider faults remain /health/ready diagnostics."""
    draining = sync_drain(INFERENCE_ADMISSION)
    initialized = bool(getattr(app.state,'lb_initialized',False))
    configured = any(instance and instance.load_balancer.endpoints for instance in (proxy,azure_proxy,copilot_proxy))
    accepting = initialized and configured and not draining
    status = 'accepting' if accepting else 'draining' if draining else 'starting' if not initialized else 'not_configured'
    return JSONResponse(status_code=200 if accepting else 503,content={
        'status':status,'initialized':initialized,'draining':draining,
        'active_requests':INFERENCE_ADMISSION.active,'queued_requests':len(INFERENCE_ADMISSION.waiters),
        'maintenance_paused':INFERENCE_ADMISSION.maintenance_paused,
        'permanent_draining':INFERENCE_ADMISSION.permanent_draining,'release_control_version':2})


@app.get("/metrics")
async def metrics(schema: str = 'lb-metrics-v2'):
    """Prometheus 文本格式 metrics，供 AKS / Azure Monitor / Prometheus 抓取"""
    if schema not in ('lb-metrics-v2', 'lb-metrics-v3'):
        raise HTTPException(status_code=400, detail='Unsupported metrics schema')
    lines = []
    now = int(time.time())

    def emit(name: str, help_text: str, kind: str, samples: list):
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {kind}")
        lines.extend(samples)

    # Copilot endpoint metrics
    if copilot_proxy:
        token_expires_samples = []
        token_remaining_samples = []
        refresh_total_samples = []
        refresh_failed_samples = []
        reload_total_samples = []
        circuit_open_samples = []
        endpoint_requests_samples = []
        endpoint_errors_samples = []
        endpoint_active_samples = []
        endpoint_input_tokens_samples = []
        endpoint_output_tokens_samples = []
        endpoint_html_events_samples = []
        endpoint_html_cooldown_samples = []
        endpoint_html_cooldown_remaining_samples = []
        for ep in copilot_proxy.load_balancer.endpoints:
            lbl = f'endpoint="{ep.name}"'
            token_expires_samples.append(f'copilot_session_token_expires_at_seconds{{{lbl}}} {ep.session_token_expires_at}')
            token_remaining_samples.append(f'copilot_session_token_remaining_seconds{{{lbl}}} {max(0, ep.session_token_expires_at - now)}')
            refresh_total_samples.append(f'copilot_token_refresh_total{{{lbl}}} {ep.token_refresh_total}')
            refresh_failed_samples.append(f'copilot_token_refresh_failed_total{{{lbl}}} {ep.token_refresh_failed_total}')
            reload_total_samples.append(f'copilot_token_reload_total{{{lbl}}} {ep.token_reload_total}')
            circuit_open_samples.append(f'copilot_endpoint_circuit_open{{{lbl}}} {1 if ep.circuit_open else 0}')
            endpoint_requests_samples.append(f'copilot_endpoint_requests_total{{{lbl}}} {ep.total_requests}')
            endpoint_errors_samples.append(f'copilot_endpoint_errors_total{{{lbl}}} {ep.total_errors}')
            endpoint_active_samples.append(f'copilot_endpoint_active_requests{{{lbl}}} {ep.active_requests}')
            endpoint_input_tokens_samples.append(f'copilot_endpoint_input_tokens_total{{{lbl}}} {ep.total_input_tokens}')
            endpoint_output_tokens_samples.append(f'copilot_endpoint_output_tokens_total{{{lbl}}} {ep.total_output_tokens}')
            endpoint_html_events_samples.append(f'copilot_upstream_html_events_total{{{lbl}}} {ep.upstream_html_events_total}')
            in_cooldown = 1 if ep.html_soft_cooldown_until > now else 0
            endpoint_html_cooldown_samples.append(f'copilot_html_soft_cooldown_active{{{lbl}}} {in_cooldown}')
            remaining = max(0, ep.html_soft_cooldown_until - now)
            endpoint_html_cooldown_remaining_samples.append(f'copilot_html_soft_cooldown_remaining_seconds{{{lbl}}} {remaining}')
        emit("copilot_session_token_expires_at_seconds", "Unix epoch when current Copilot session token expires", "gauge", token_expires_samples)
        emit("copilot_session_token_remaining_seconds", "Seconds until current session token expires", "gauge", token_remaining_samples)
        emit("copilot_token_refresh_total", "Total successful token exchange calls", "counter", refresh_total_samples)
        emit("copilot_token_refresh_failed_total", "Total failed token exchange calls", "counter", refresh_failed_samples)
        emit("copilot_token_reload_total", "Total long-lived token re-reads from source (e.g. K8s secret rotation)", "counter", reload_total_samples)
        emit("copilot_endpoint_circuit_open", "1 if circuit breaker open (endpoint unhealthy)", "gauge", circuit_open_samples)
        emit("copilot_endpoint_requests_total", "Total requests handled per Copilot endpoint", "counter", endpoint_requests_samples)
        emit("copilot_endpoint_errors_total", "Total errors per Copilot endpoint", "counter", endpoint_errors_samples)
        emit("copilot_endpoint_active_requests", "Currently in-flight requests per Copilot endpoint", "gauge", endpoint_active_samples)
        emit("copilot_endpoint_input_tokens_total", "Cumulative input tokens per Copilot endpoint", "counter", endpoint_input_tokens_samples)
        emit("copilot_endpoint_output_tokens_total", "Cumulative output tokens per Copilot endpoint", "counter", endpoint_output_tokens_samples)
        emit("copilot_upstream_html_events_total",
             "Times upstream returned an HTML page (CDN challenge / gateway error) per endpoint",
             "counter", endpoint_html_events_samples)
        emit("copilot_html_soft_cooldown_active",
             "1 if endpoint is currently in the HTML soft-cooldown window (skipped by _select_endpoint)",
             "gauge", endpoint_html_cooldown_samples)
        emit("copilot_html_soft_cooldown_remaining_seconds",
             "Remaining seconds before the endpoint exits HTML soft cooldown",
             "gauge", endpoint_html_cooldown_remaining_samples)
        # Aggregate (all-endpoint) counter — easier alert target than summing per-endpoint labels.
        emit("copilot_upstream_html_events_all_total",
             "Aggregate upstream HTML events across all Copilot endpoints",
             "counter",
             [f"copilot_upstream_html_events_all_total {copilot_proxy.upstream_html_events_total}"])
        # Per-status-bucket breakdown so Grafana can distinguish Cloudflare "Just a moment"
        # 200-HTML challenges from 4xx/5xx upstream service errors (different root causes).
        html_status_samples = _labeled_counter_samples(
            "copilot_upstream_html_events_by_status_total", "status_bucket",
            copilot_proxy.upstream_html_events_by_status, _UPSTREAM_HTML_BUCKETS)
        emit("copilot_upstream_html_events_by_status_total",
             "Upstream HTML events broken down by upstream HTTP status bucket (200/4xx/5xx/other)",
             "counter", html_status_samples)
        # Stateful pinning: how many times _select_endpoint refused to switch endpoints
        # because the request carries opaque state (previous_response_id / encrypted_content).
        # A non-zero rate here proves the fix is doing its job — cross-account replay attempts
        # that would otherwise 401 are now fail-fast at the LB layer.
        pinned_samples = _labeled_counter_samples(
            "copilot_stateful_request_pinned_total", "reason",
            copilot_proxy.stateful_pinned_events, _STATEFUL_PIN_REASONS)
        emit("copilot_stateful_request_pinned_total",
             "Cross-endpoint failovers refused because the request carries opaque session state",
             "counter", pinned_samples)
        # Connection-bound `input[*].id` stripping. GHCP mints ~424-char signed item ids
        # scoped to a server-side connection; replaying one after that connection is gone
        # gets the conversation permanently rejected with "input item ID does not belong to
        # this connection". We strip them on every Responses request, so:
        #   *_stripped_total / *_stripped_requests_total — how many ids clients replay
        #   copilot_orphaned_item_id_events_total{stage="detected"} — MUST stay 0. Non-zero
        #     means an id reached upstream anyway and there is another id channel to find.
        emit("copilot_input_item_ids_stripped_total",
             "Connection-bound input[*].id fields removed from Copilot Responses requests",
             "counter",
             [f"copilot_input_item_ids_stripped_total {copilot_proxy.input_item_ids_stripped_total}"])
        emit("copilot_input_item_ids_stripped_requests_total",
             "Copilot Responses requests that carried at least one connection-bound input item id",
             "counter",
             [f"copilot_input_item_ids_stripped_requests_total {copilot_proxy.input_item_ids_stripped_requests_total}"])
        orphan_samples = _labeled_counter_samples(
            "copilot_orphaned_item_id_events_total", "stage",
            copilot_proxy.orphaned_item_id_events, _ORPHANED_ITEM_ID_STAGES)
        emit("copilot_orphaned_item_id_events_total",
             "Upstream rejections of orphaned input item ids (detected should stay 0)",
             "counter", orphan_samples)
        # 上游 401 的熔断归属。scope="request" 高而 "endpoint" 为 0 = 客户端在回放
        # 坏状态，账户是好的（这类 401 不再污染 endpoint 健康度）；"endpoint" 持续
        # 增长 = 真凭证/席位问题，会照旧走到熔断。详见 _classify_upstream_failure。
        emit("copilot_upstream_401_total",
             "Upstream 401s by circuit-breaker scope (request=neutral, endpoint=counted)",
             "counter",
             _labeled_counter_samples("copilot_upstream_401_total", "scope",
                                      copilot_proxy.upstream_401_events,
                                      _UPSTREAM_401_SCOPES))
        # 上游拒绝 opaque state 的观测三件套。读的顺序是：
        #   requests_total   受影响的唯一客户端请求数 —— 用户可见故障的规模看这个
        #   rejections{kind} orphaned_id = blob 归属对不上；unverifiable_content =
        #                    blob 解不开。两者是上游两级独立校验的两个不同结果
        #   recovery{outcome} attempted 未必救回；succeeded 只在最终有效完成后记；
        #                    exhausted = 阶梯走完仍失败，客户端收到
        #                    orphaned_conversation_state，需要重建会话
        # exhausted/requests_total 就是「携带坏状态的会话有多少比例救不回来」。
        emit("copilot_opaque_state_requests_total",
             "Unique client requests whose opaque state was rejected upstream",
             "counter",
             [f"copilot_opaque_state_requests_total {copilot_proxy.opaque_state_requests_total}"])
        emit("copilot_opaque_state_rejections_total",
             "Upstream opaque-state rejection events by kind (orphaned_id=ownership, "
             "unverifiable_content=blob could not be decrypted)",
             "counter",
             _labeled_counter_samples("copilot_opaque_state_rejections_total", "kind",
                                      copilot_proxy.opaque_state_rejections,
                                      _OPAQUE_STATE_KINDS))
        # 会话亲和。**单账户下 hit/unavailable 恒为 0**（只有一个合格端点时不走亲和
        # 分支），所以这三个数只在配了第二个账户之后才有解读价值：
        #   hit          同一会话被正确钉回原账户 —— 这是在阻止一次必然的 401
        #   unavailable  亲和目标熔断/冷却 → 落回常规策略 → 该会话这一轮会跨账户，
        #                由恢复阶梯兜住（代价是丢一次推理链）
        #   absent       Responses 请求没带 prompt_cache_key（非 Codex 客户端）
        emit("copilot_session_affinity_total",
             "Session-affinity outcomes for Copilot Responses requests "
             "(hit/unavailable are always 0 with a single account)",
             "counter",
             _labeled_counter_samples("copilot_session_affinity_total", "outcome",
                                      copilot_proxy.session_affinity_events,
                                      _SESSION_AFFINITY_OUTCOMES))
        identity_stats = getattr(copilot_proxy, 'responses_item_identity_stats', {})
        for field_name, help_text in (
            ('requests', 'Native Responses requests selected for identity compatibility'),
            ('drift_items', 'Message items with changed upstream IDs, counted once per item'),
            ('rewritten_frames', 'SSE frames rewritten by message identity compatibility'),
            ('rewritten_requests', 'Requests with at least one rewritten identity frame'),
            ('unsupported_requests', 'Requests containing identities without a safe binding'),
        ):
            name = f'copilot_response_identity_{field_name}_total'
            emit(name, help_text, 'counter', [
                f'{name}{{mode="{mode}"}} {identity_stats.get(mode, {}).get(field_name, 0)}'
                for mode in ('observe', 'stabilize')])
        name = 'copilot_response_identity_failures_total'
        emit(name, 'Requests with identity compatibility errors; no inference replay', 'counter', [
            f'{name}{{mode="{mode}",reason="{reason}"}} {identity_stats.get(mode, {}).get(reason, 0)}'
            for mode in ('observe', 'stabilize')
            for reason in ('identity_conflict', 'identity_mapping_limit', 'identity_transform_error')])
        name = 'copilot_response_identity_mapping_bytes'
        emit(name, 'Current cached identity string bytes; excludes Python object overhead', 'gauge', [
            f'{name} {getattr(copilot_proxy, "responses_item_identity_mapping_bytes", 0)}'])
        name = 'copilot_response_identity_peak_mapping_bytes'
        emit(name, 'Largest per-attempt cached identity string bytes from finished attempts', 'gauge', [
            f'{name}{{mode="{mode}"}} {identity_stats.get(mode, {}).get("peak_mapping_bytes", 0)}'
            for mode in ('observe', 'stabilize')])
        emit("copilot_opaque_state_recovery_total",
             "Bounded opaque-state recovery ladder outcomes (succeeded counts only after a "
             "valid terminal event)",
             "counter",
             _labeled_counter_samples("copilot_opaque_state_recovery_total", "outcome",
                                      copilot_proxy.opaque_state_recovery,
                                      _OPAQUE_STATE_RECOVERY_OUTCOMES))
        # Pool capacity gauges: expose configured upper bounds so scrapers / dashboards can alert on saturation
        emit("copilot_pool_max_connections", "Configured httpx max_connections for the Copilot shared client", "gauge",
             [f"copilot_pool_max_connections {CopilotProxy.POOL_MAX_CONNECTIONS}"])
        emit("copilot_pool_max_keepalive_connections", "Configured httpx max_keepalive_connections for the Copilot shared client", "gauge",
             [f"copilot_pool_max_keepalive_connections {CopilotProxy.POOL_MAX_KEEPALIVE}"])
        stream_stats = copilot_proxy.get_stream_connection_stats()
        emit("copilot_stream_connections_active", "Currently registered Copilot streaming connections", "gauge",
             [f"copilot_stream_connections_active {stream_stats['active']}"])
        emit("copilot_stream_connection_oldest_seconds", "Age of the oldest registered Copilot stream", "gauge",
             [f"copilot_stream_connection_oldest_seconds {stream_stats['oldest_seconds']:.3f}"])
        emit("copilot_stream_upstream_idle_max_seconds", "Longest time since an upstream byte among registered streams (diagnostic only)", "gauge",
             [f"copilot_stream_upstream_idle_max_seconds {stream_stats['max_upstream_idle_seconds']:.3f}"])
        emit("copilot_stream_overloaded_endpoints", "Endpoints continuously at or above the stream high watermark", "gauge",
             [f"copilot_stream_overloaded_endpoints {stream_stats['overloaded_endpoints']}"])
        emit("copilot_stream_disconnects_detected_total", "Downstream disconnects detected by the safety monitor", "counter",
             [f"copilot_stream_disconnects_detected_total {stream_stats['disconnects_detected_total']}"])
        emit("copilot_stream_forced_releases_total", "Abnormal Copilot streams force-released by the safety monitor", "counter",
             [f"copilot_stream_forced_releases_total {stream_stats['forced_releases_total']}"])
        emit("copilot_pool_timeout_total", "Local Copilot httpx connection pool timeouts", "counter",
             [f"copilot_pool_timeout_total {copilot_proxy.pool_timeout_total}"])
        emit("copilot_pool_timeout_saturated_total",
             "Pool acquisition timeouts with an observed full HTTPX pool (not root cause)", "counter",
             [f"copilot_pool_timeout_saturated_total {copilot_proxy.pool_timeout_saturated_total}"])
        emit("copilot_pool_timeout_upstream_stall_total",
             "Deprecated: pool wait does not establish upstream connect failure; no new increments",
             "counter",
             [f"copilot_pool_timeout_upstream_stall_total {copilot_proxy.pool_timeout_upstream_stall_total}"])
        emit("copilot_stream_truncated_no_completion_total",
             "Streams closed by upstream without the expected terminal event",
             "counter",
             [f"copilot_stream_truncated_no_completion_total {copilot_proxy.stream_truncated_no_completion_total}"])
        # Per (model, api_type) breakdown of the same signal.
        truncated_by_model_samples = [
            f'copilot_stream_truncated_no_completion_by_model_total'
            f'{{model="{_escape_label(model)}",api_type="{_escape_label(api_type)}"}} {count}'
            for (model, api_type), count in copilot_proxy.stream_truncated_no_completion_by_model.items()
        ]
        # 必须恒 0 的金丝雀：非 0 说明流式重试循环的不变量被破坏（见
        # docs/RESILIENCE.md 与 docs/TROUBLESHOOTING.md 第 17 节），客户端本会收到
        # HTTP 200 + 空 SSE 流。有零样本，所以告警直接写 `> 0`。
        emit("copilot_stream_retry_budget_exhausted_total",
             "Streams that exhausted the retry loop via in-place repairs (loop invariant "
             "violation; MUST stay 0)",
             "counter",
             [f"copilot_stream_retry_budget_exhausted_total "
              f"{copilot_proxy.stream_retry_budget_exhausted_total}"])
        emit("copilot_stream_truncated_no_completion_by_model_total",
             "Silent-truncation events broken down by (model, api_type)",
             "counter", truncated_by_model_samples)
        emit("copilot_stream_read_timeout_total",
             "httpx.ReadTimeout events hitting the Copilot stream pump. With POOL_READ_TIMEOUT=None this stays at 0.",
             "counter",
             [f"copilot_stream_read_timeout_total {copilot_proxy.stream_read_timeout_total}"])
        emit("copilot_stream_prefirst_content_stall_total",
             "Streams that received upstream headers but produced no content within "
             "COPILOT_STREAM_PREFIRST_CONTENT_WARN_SECONDS. Diagnostic only; at most one per stream. "
             "Makes the ~120s upstream cancellation observable before it fires.",
             "counter",
             [f"copilot_stream_prefirst_content_stall_total {copilot_proxy.stream_prefirst_content_stall_total}"])
        emit("copilot_stream_pump_queue_full_events_total",
             "Times the pump task hit a full internal queue before put; useful for tuning maxsize.",
             "counter",
             [f"copilot_stream_pump_queue_full_events_total {copilot_proxy.stream_pump_queue_full_events_total}"])
        # Connection lifecycle. 2026-10-17: one pooled h2 connection served ~340
        # streams, then refused every new one for nine minutes while httpcore
        # happily kept reusing it — GitHub sent no GOAWAY, so nothing in the
        # stack had a reason to retire it. These two make that state legible:
        # the watermark rises toward the ceiling, then retirements fire.
        emit("copilot_h2_connections_retired_total",
             "Pooled HTTP/2 connections taken out of service, by reason. "
             "refused_stream = the server refused a new stream on it (RFC 7540 code 7); "
             "prefirst_content_stall = it accepted a stream then went silent; "
             "stream_id_cap = proactive rotation before the server's own ceiling. "
             "Retirement is graceful: in-flight streams drain, new ones get a fresh connection.",
             "counter",
             [f'copilot_h2_connections_retired_total{{reason={json.dumps(reason, ensure_ascii=True)}}} {count}'
              for reason, count in sorted(getattr(copilot_proxy, 'h2_connections_retired_total', {}).items())])
        # No sample when there is no pooled h2 connection to measure: emitting 0
        # would make "no connection" and "a brand new connection" the same point.
        h2_watermark = _h2_stream_id_watermark(copilot_proxy.client)
        emit("copilot_h2_stream_id_watermark",
             "Highest outbound HTTP/2 stream id on any pooled Copilot connection. "
             "Climbs by 2 per request on a reused connection; production met the "
             "server's refusal ceiling below 683. Drops when a connection is retired.",
             "gauge",
             [] if h2_watermark is None else [f"copilot_h2_stream_id_watermark {h2_watermark}"])
        drain = h2_graceful_drain.stats()
        emit("h2_graceful_goaway_total",
             "NO_ERROR GOAWAYs received; the connection drained instead of aborting in-flight streams",
             "counter", [f"h2_graceful_goaway_total {drain['graceful_goaway_total']}"])
        emit("h2_drained_streams_total",
             "Streams at or below last_stream_id that finished after a graceful GOAWAY",
             "counter", [f"h2_drained_streams_total {drain['drained_streams_total']}"])
        emit("h2_rerouted_streams_total",
             "Streams above last_stream_id handed back to the pool (provably unprocessed, RFC 7540 §6.8)",
             "counter", [f"h2_rerouted_streams_total {drain['rerouted_streams_total']}"])
        emit("h2_drain_interrupted_total",
             "Drains where the socket failed before in-flight streams finished",
             "counter", [f"h2_drain_interrupted_total {drain['drain_interrupted_total']}"])
        # HTTP/2 三态状态：requested / enabled / negotiated
        emit("copilot_http2_requested",
             "1 if COPILOT_HTTP2=true was set at startup",
             "gauge",
             [f"copilot_http2_requested {1 if copilot_proxy.HTTP2_REQUESTED else 0}"])
        emit("copilot_http2_enabled",
             "1 if httpx was constructed with http2=True (COPILOT_HTTP2=true AND h2 package installed)",
             "gauge",
             [f"copilot_http2_enabled {1 if copilot_proxy.HTTP2_ENABLED else 0}"])
        emit("copilot_h2_package_available",
             "1 if the Python `h2` package can be imported",
             "gauge",
             [f"copilot_h2_package_available {1 if copilot_proxy.H2_PACKAGE_AVAILABLE else 0}"])
        # Negotiated protocol from the last successful upstream response. Value labels
        # let PromQL alert on protocol downgrade: alert if
        # copilot_http2_enabled == 1 AND copilot_upstream_http_version{version="HTTP/2"} == 0.
        neg = copilot_proxy.last_negotiated_http_version or "unknown"
        emit("copilot_upstream_http_version",
             "TLS ALPN-negotiated HTTP protocol observed on the most recent upstream response. Label carries the version string.",
             "gauge",
             [f'copilot_upstream_http_version{{version="{_escape_label(neg)}"}} 1'])
        # Read timeout is either None (unlimited) or a float; export as a numeric gauge
        # with -1 sentinel for unlimited so PromQL can filter without a string parse.
        _rt = copilot_proxy.POOL_READ_TIMEOUT
        emit("copilot_pool_read_timeout_seconds",
             "Configured httpx per-connection read timeout (-1 sentinel means unlimited / None)",
             "gauge",
             [f"copilot_pool_read_timeout_seconds {-1 if _rt is None else _rt}"])
        emit("copilot_stream_high_watermark", "Configured active-request high watermark for safety cleanup", "gauge",
             [f"copilot_stream_high_watermark {COPILOT_STREAM_HIGH_WATERMARK}"])

    # Databricks
    if proxy:
        db_circuit, db_active, db_req, db_err, db_in, db_out = [], [], [], [], [], []
        db_html, db_cd, db_cd_rem = [], [], []
        for ep in proxy.load_balancer.endpoints:
            lbl = f'endpoint="{ep.name}"'
            db_circuit.append(f'databricks_endpoint_circuit_open{{{lbl}}} {1 if ep.circuit_open else 0}')
            db_active.append(f'databricks_endpoint_active_requests{{{lbl}}} {ep.active_requests}')
            db_req.append(f'databricks_endpoint_requests_total{{{lbl}}} {ep.total_requests}')
            db_err.append(f'databricks_endpoint_errors_total{{{lbl}}} {ep.total_errors}')
            db_in.append(f'databricks_endpoint_input_tokens_total{{{lbl}}} {ep.total_input_tokens}')
            db_out.append(f'databricks_endpoint_output_tokens_total{{{lbl}}} {ep.total_output_tokens}')
            db_html.append(f'databricks_upstream_html_events_total{{{lbl}}} {ep.upstream_html_events_total}')
            in_cooldown = 1 if ep.html_soft_cooldown_until > now else 0
            db_cd.append(f'databricks_html_soft_cooldown_active{{{lbl}}} {in_cooldown}')
            db_cd_rem.append(f'databricks_html_soft_cooldown_remaining_seconds{{{lbl}}} {max(0, ep.html_soft_cooldown_until - now)}')
        emit("databricks_endpoint_circuit_open", "1 if Databricks endpoint circuit open", "gauge", db_circuit)
        emit("databricks_endpoint_active_requests", "In-flight requests", "gauge", db_active)
        emit("databricks_endpoint_requests_total", "Total requests", "counter", db_req)
        emit("databricks_endpoint_errors_total", "Total errors", "counter", db_err)
        emit("databricks_endpoint_input_tokens_total", "Cumulative input tokens", "counter", db_in)
        emit("databricks_endpoint_output_tokens_total", "Cumulative output tokens", "counter", db_out)
        emit("databricks_upstream_html_events_total",
             "Times upstream returned HTML page per Databricks endpoint (P1.3 provider-agnostic HTML cooldown)",
             "counter", db_html)
        emit("databricks_html_soft_cooldown_active",
             "1 if Databricks endpoint is currently in HTML soft-cooldown window", "gauge", db_cd)
        emit("databricks_html_soft_cooldown_remaining_seconds",
             "Remaining seconds before Databricks endpoint exits HTML soft cooldown", "gauge", db_cd_rem)

    # Azure
    if azure_proxy:
        az_circuit, az_active, az_req, az_err = [], [], [], []
        az_html, az_cd, az_cd_rem = [], [], []
        for ep in azure_proxy.load_balancer.endpoints:
            lbl = f'endpoint="{ep.name}"'
            az_circuit.append(f'azure_openai_endpoint_circuit_open{{{lbl}}} {1 if ep.circuit_open else 0}')
            az_active.append(f'azure_openai_endpoint_active_requests{{{lbl}}} {ep.active_requests}')
            az_req.append(f'azure_openai_endpoint_requests_total{{{lbl}}} {ep.total_requests}')
            az_err.append(f'azure_openai_endpoint_errors_total{{{lbl}}} {ep.total_errors}')
            az_html.append(f'azure_openai_upstream_html_events_total{{{lbl}}} {ep.upstream_html_events_total}')
            in_cooldown = 1 if ep.html_soft_cooldown_until > now else 0
            az_cd.append(f'azure_openai_html_soft_cooldown_active{{{lbl}}} {in_cooldown}')
            az_cd_rem.append(f'azure_openai_html_soft_cooldown_remaining_seconds{{{lbl}}} {max(0, ep.html_soft_cooldown_until - now)}')
        emit("azure_openai_endpoint_circuit_open", "1 if Azure OpenAI endpoint circuit open", "gauge", az_circuit)
        emit("azure_openai_endpoint_active_requests", "In-flight requests", "gauge", az_active)
        emit("azure_openai_endpoint_requests_total", "Total requests", "counter", az_req)
        emit("azure_openai_endpoint_errors_total", "Total errors", "counter", az_err)
        emit("azure_openai_upstream_html_events_total",
             "Times upstream returned HTML page per Azure endpoint (P1.3 provider-agnostic HTML cooldown)",
             "counter", az_html)
        emit("azure_openai_html_soft_cooldown_active",
             "1 if Azure endpoint is currently in HTML soft-cooldown window", "gauge", az_cd)
        emit("azure_openai_html_soft_cooldown_remaining_seconds",
             "Remaining seconds before Azure endpoint exits HTML soft cooldown", "gauge", az_cd_rem)

    # Foundry Claude（Anthropic Messages 面）。与 azure_openai 分开导出：同一个 Azure
    # 资源的两个面，协议、鉴权、模型 id、计费单位都不同，合并会让告警指向错的那一面。
    # 2026-10-17 发布时它已进入 /v1/messages 候选集却没有任何指标 —— 一旦 ADB 与 GHCP
    # 同时不可用，真正在服务的就是唯一看不见的那个。
    foundry_proxy = getattr(proxy, "foundry", None)
    if foundry_proxy is not None:
        fdy_circuit, fdy_active, fdy_req, fdy_err, fdy_in, fdy_out = [], [], [], [], [], []
        for ep in foundry_proxy.load_balancer.endpoints:
            lbl = f'endpoint="{ep.name}"'
            fdy_circuit.append(f'azure_anthropic_endpoint_circuit_open{{{lbl}}} {1 if ep.circuit_open else 0}')
            fdy_active.append(f'azure_anthropic_endpoint_active_requests{{{lbl}}} {ep.active_requests}')
            fdy_req.append(f'azure_anthropic_endpoint_requests_total{{{lbl}}} {ep.total_requests}')
            fdy_err.append(f'azure_anthropic_endpoint_errors_total{{{lbl}}} {ep.total_errors}')
            fdy_in.append(f'azure_anthropic_endpoint_input_tokens_total{{{lbl}}} {ep.total_input_tokens}')
            fdy_out.append(f'azure_anthropic_endpoint_output_tokens_total{{{lbl}}} {ep.total_output_tokens}')
        emit("azure_anthropic_endpoint_circuit_open",
             "1 if Foundry Claude endpoint circuit open", "gauge", fdy_circuit)
        emit("azure_anthropic_endpoint_active_requests", "In-flight requests", "gauge", fdy_active)
        emit("azure_anthropic_endpoint_requests_total", "Total requests", "counter", fdy_req)
        emit("azure_anthropic_endpoint_errors_total", "Total errors", "counter", fdy_err)
        emit("azure_anthropic_endpoint_input_tokens_total",
             "Cumulative input tokens; Foundry bills in CCU so this is not a cost basis",
             "counter", fdy_in)
        emit("azure_anthropic_endpoint_output_tokens_total",
             "Cumulative output tokens; Foundry bills in CCU so this is not a cost basis",
             "counter", fdy_out)

    for provider, instance in (("copilot", copilot_proxy), ("azure_openai", azure_proxy),
                               ("databricks", proxy), ("azure_anthropic", foundry_proxy)):
        if not instance:
            continue
        for field_name, kind in (("consecutive_errors", "gauge"), ("usage_record_errors", "counter"), ("cancelled_requests", "counter"),
                                 ("neutral_requests", "counter"), ("completed_requests", "counter"),
                                 ("rejected_requests", "counter"), ("half_open_in_flight", "gauge"),
                                 ("retry_after_seconds", "gauge"),
                                 # Recovery needs a suitable business request to
                                 # arrive. «Cooldown ended N seconds ago and
                                 # nobody has tried» is the number that was
                                 # missing when a 2026-10-16 GHCP circuit sat
                                 # open for nine minutes.
                                 ("cooldown_elapsed_seconds", "gauge"),
                                 ("trial_in_flight_age_seconds", "gauge")):
            metric = f"{provider}_endpoint_{field_name}" + ("_total" if kind == "counter" else "")
            samples = []
            for ep in instance.load_balancer.endpoints:
                label = json.dumps(ep.name, ensure_ascii=True)
                stat = instance.load_balancer.resilience_stats(ep)[field_name]
                # None means "no trial in flight", which is not zero seconds.
                # Emitting 0 for it would make «nothing running» and «just
                # started» the same sample.
                if stat is None:
                    continue
                samples.append(f'{metric}{{endpoint={label}}} {int(stat)}')
            emit(metric, "Local admission/accounting state; not a synthetic upstream health probe", kind, samples)

    # Latency histogram (p50/p95/p99 per provider+api_type)
    hist_text = LATENCY_HISTOGRAM.render_prom("proxy_request_latency")
    if hist_text.strip():
        lines.append(hist_text.rstrip())

    lines.append(TELEMETRY.render().rstrip())
    lines.append(CLEANUP.render().rstrip())
    lines.append(error_body_metrics().rstrip())
    lines.append(INFERENCE_ADMISSION.render_metrics().rstrip())
    if schema == 'lb-metrics-v3':
        lines.append(TELEMETRY.phases.render().rstrip())
        lines.append(diagnostic_metrics().rstrip())
    if usage_store:
        lines.append(usage_store.render_metrics().rstrip())
        if schema == 'lb-metrics-v3':
            lines.append(usage_store.render_extended_metrics().rstrip())
    body = "\n".join(lines) + "\n" if lines else "# no providers configured\n"
    return Response(content=body, media_type="text/plain; version=0.0.4", headers={'X-LB-Metrics-Schema': schema})


@app.post("/admin/copilot/reset-pool")
async def admin_copilot_reset_pool(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：重建 Copilot 共享 httpx.AsyncClient，逐出所有 keepalive 连接。

    用途：怀疑 httpx 连接池泄漏或者 keepalive 连接卡在半开状态时的自救按钮。表现常
    见于 `copilot_pool_timeout_total` 持续增长，而结构化日志里 `httpx_pool_observed_full`
    为 false、本地 `active_requests` 也明显低于 `POOL_MAX_CONNECTIONS` —— 即池没满却
    acquire 不到连接。（**不要**看 `copilot_pool_timeout_upstream_stall_total`：那是
    withdrawn 因果分类的遗留，恒 0，见 docs/STREAM_OWNERSHIP.md「Diagnostic/API
    compatibility」。）重建会：
      1) 用同样的配置新起一个 `httpx.AsyncClient`
      2) 原子替换 `proxy.client`（新请求立刻走新池）
      3) 后台 `aclose()` 旧 client（不影响正在进行的请求；旧请求 EOF 后自然收敛）
      4) 触发一次 `warmup()` 让新池预热一条 keepalive 连接

    鉴权同其他 /admin 端点。返回 `previous_pool` 快照方便对照。
    """
    if not copilot_proxy:
        raise HTTPException(status_code=404, detail={"error": {"message": "GitHub Copilot is not configured"}})
    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})

    previous_pool = copilot_proxy._httpx_pool_stats()
    old_client = copilot_proxy.client
    new_client = httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=10.0,
            read=copilot_proxy.POOL_READ_TIMEOUT,
            write=60.0,
            pool=copilot_proxy.POOL_ACQUIRE_TIMEOUT,
        ),
        limits=httpx.Limits(
            max_connections=copilot_proxy.POOL_MAX_CONNECTIONS,
            max_keepalive_connections=copilot_proxy.POOL_MAX_KEEPALIVE,
            keepalive_expiry=copilot_proxy.POOL_KEEPALIVE_EXPIRY,
        ),
        http2=copilot_proxy.HTTP2_ENABLED,
        event_hooks={'response': [_guard_upstream_error_response]},
    )
    copilot_proxy.client = new_client
    logger.warning(
        "[Copilot] httpx client rebuilt via /admin/copilot/reset-pool; previous_pool=%s",
        previous_pool,
    )

    async def _drain_old_client():
        # Give in-flight requests on the old client a grace period before closing.
        await asyncio.sleep(30)
        try:
            await old_client.aclose()
        except Exception as e:  # noqa: BLE001
            logger.warning("[Copilot] old httpx client close failed: %s", e)
    asyncio.create_task(_drain_old_client())
    asyncio.create_task(copilot_proxy.warmup())
    return {
        "rebuilt": True,
        "previous_pool": previous_pool,
        "http2_enabled": copilot_proxy.HTTP2_ENABLED,
        "config": {
            "max_connections": copilot_proxy.POOL_MAX_CONNECTIONS,
            "max_keepalive": copilot_proxy.POOL_MAX_KEEPALIVE,
            "keepalive_expiry": copilot_proxy.POOL_KEEPALIVE_EXPIRY,
            "acquire_timeout": copilot_proxy.POOL_ACQUIRE_TIMEOUT,
        },
    }


@app.post("/admin/copilot/reload")
async def admin_copilot_reload(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：强制从源（env / file）重读所有 Copilot endpoint 的 long-lived token，
    然后用新 token 强制刷新 session token。

    用途：K8s Secret rotation 后立刻生效，无需等待后台周期或重启 Pod。

    鉴权同其他端点（auth.api_key），仅运维使用。
    """
    if not copilot_proxy:
        raise HTTPException(status_code=404, detail={"error": {"message": "GitHub Copilot is not configured"}})
    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})

    results = []
    for ep in copilot_proxy.load_balancer.endpoints:
        item = {"name": ep.name, "source": ep.token_source.get("type"), "reloaded": False, "session_refreshed": False}
        try:
            item["reloaded"] = reload_github_token(ep)
        except Exception as e:
            item["error"] = f"reload failed: {e}"
            results.append(item)
            continue
        try:
            await copilot_proxy.get_session_token(ep, force=True)
            item["session_refreshed"] = True
            item["session_expires_at"] = ep.session_token_expires_at
        except HTTPException as e:
            item["error"] = e.detail.get("error", {}).get("message", str(e))
        except Exception as e:
            item["error"] = f"{type(e).__name__}: {e}"
        results.append(item)
    return {"endpoints": results}


async def _validate_credential(provider: str, account: str, secret: str, meta: dict) -> dict:
    """向上游证明凭据可用。失败就返回失败，不入库。

    三个 provider 都用最便宜的只读调用，不发推理请求：Databricks 列 serving
    endpoints、Foundry 用 v1 的 OpenAI 兼容模型清单、Copilot 换会话 token。
    """
    if provider == "copilot":
        headers = {"Authorization": f"Bearer {secret}", "Accept": "application/json",
                   "User-Agent": COPILOT_HEADERS["User-Agent"],
                   "Editor-Version": COPILOT_HEADERS["Editor-Version"],
                   "Editor-Plugin-Version": COPILOT_HEADERS["Editor-Plugin-Version"]}
        async with httpx.AsyncClient(timeout=25.0) as client:
            exchange = await client.get(COPILOT_TOKEN_URL, headers=headers)
            if exchange.status_code != 200:
                # GitHub 对缺少 editor 头部的请求回 403 "approved clients"，
                # 上面已带齐，所以这里的失败是凭据本身的问题。
                return {"ok": False, "status": exchange.status_code,
                        "reason": "token_exchange_rejected"}
            data = decode_json_response(exchange) or {}
            base = (data.get("endpoints") or {}).get("api") or COPILOT_DEFAULT_BASE_URL
            models_response = await client.get(
                base.rstrip("/") + "/models",
                headers={"Authorization": f"Bearer {data.get('token', '')}",
                         "Accept": "application/json",
                         "Editor-Version": COPILOT_HEADERS["Editor-Version"],
                         "Copilot-Integration-Id": COPILOT_HEADERS["Copilot-Integration-Id"]})
        models = []
        if models_response.status_code == 200:
            payload = decode_json_response(models_response) or {}
            models = _copilot_capability_models(payload)
        return {"ok": True, "sku": data.get("sku"), "chat_enabled": data.get("chat_enabled"),
                "models": models, "model_count": len(models)}

    if provider == "databricks":
        api_base = str(meta.get("api_base") or "").rstrip("/")
        if not api_base:
            return {"ok": False, "reason": "api_base_required"}
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.get(api_base, headers={"Authorization": f"Bearer {secret}"})
        return ({"ok": True, "status": response.status_code} if response.status_code == 200
                else {"ok": False, "status": response.status_code, "reason": "rejected_by_workspace"})

    api_base = str(meta.get("api_base") or "").rstrip("/")
    if not api_base:
        return {"ok": False, "reason": "api_base_required"}
    async with httpx.AsyncClient(timeout=25.0) as client:
        response = await client.get(f"{api_base}/openai/v1/models", headers={"api-key": secret})
    if response.status_code != 200:
        return {"ok": False, "status": response.status_code, "reason": "rejected_by_resource"}
    payload = decode_json_response(response) or {}
    models = sorted({str(item.get("id")) for item in (payload.get("data") or [])
                     if isinstance(item, dict) and item.get("id")})
    return {"ok": True, "models": models, "model_count": len(models)}


def _credential_store_or_503():
    if credential_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "credential_store_unavailable",
            "message": "Credential storage is not configured."}})
    if not credential_store.sealing_available:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "credential_key_missing",
            "message": ("LB_CREDENTIAL_KEY is not configured. Credentials are only stored "
                        "sealed, so entry is disabled rather than writing plaintext.")}})
    return credential_store


def _config_declared_accounts(provider: str) -> set:
    proxies = {"databricks": proxy, "azure_openai": azure_proxy, "copilot": copilot_proxy}
    target = proxies.get(provider)
    endpoints = getattr(getattr(target, "load_balancer", None), "endpoints", []) if target else []
    return {getattr(ep, "name", "") for ep in endpoints} - set(CREDENTIAL_SOURCED_ACCOUNTS.get(provider, ()))


@app.get("/admin/credentials")
async def admin_credentials(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：已录入凭据的**身份**与校验结果。绝不返回明文或密文。"""
    _require_admin_access(request, x_api_key)
    if credential_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "credential_store_unavailable", "message": "Credential storage is not configured."}})
    active = {p: sorted(CREDENTIAL_SOURCED_ACCOUNTS.get(p, ())) for p in PROVIDER_IDS}
    return {
        "credentials": [{**item, "active": item["account"] in active.get(item["provider"], [])}
                        for item in credential_store.listing()],
        "providers": list(PROVIDER_IDS),
        "store": credential_store.status(),
        "note": ("Identity and validation result only; neither plaintext nor ciphertext is "
                 "returned. A newly entered credential becomes active on the next rolling "
                 "restart — endpoints are built at startup by design."),
    }


@app.put("/admin/credentials/{provider}/{account}")
async def admin_put_credential(provider: str, account: str, request: Request,
                               x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：录入凭据。先向上游校验，通过才封装入库。"""
    _require_admin_access(request, x_api_key)
    store = _credential_store_or_503()
    if provider not in PROVIDER_IDS:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "unknown_provider", "message": f"Unknown provider '{provider}'"}})
    if account in _config_declared_accounts(provider):
        # 静默遮蔽配置里的端点会让人无法判断某个请求用的是哪份凭据。
        raise HTTPException(status_code=409, detail={"error": {
            "code": "account_declared_in_config",
            "message": (f"'{account}' is already declared for {provider} in config; rename it or "
                        f"remove the config entry instead of shadowing it.")}})
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail={"error": {"message": "Body must be JSON"}})
    payload = payload or {}
    secret = payload.get("secret")
    meta = {k: v for k, v in (payload.get("meta") or {}).items()
            if k in ("api_base", "deployments", "weight")}
    if not isinstance(secret, str) or not secret.strip():
        raise HTTPException(status_code=400, detail={"error": {
            "code": "secret_required", "message": "Provide the credential as 'secret'"}})
    try:
        validation = await _validate_credential(provider, account, secret, meta)
    except Exception as e:
        raise HTTPException(status_code=502, detail={"error": {
            "code": "validation_unreachable", "message": f"{type(e).__name__}"}})
    if not validation.get("ok"):
        raise HTTPException(status_code=400, detail={"error": {
            "code": "credential_rejected_upstream",
            "message": "Upstream did not accept this credential; nothing was stored.",
            "validation": validation}})
    try:
        stored = await store.put(provider, account, secret, meta, validation=validation)
    except (ValueError, CredentialKeyError) as e:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_credential", "message": str(e)}})
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "credential_write_failed", "message": f"{type(e).__name__}"}})
    # Copilot 的校验顺带带回模型清单，直接喂给账户 capability。
    if provider == "copilot" and key_policy_store is not None and validation.get("models"):
        try:
            await key_policy_store.set_account_capability(account, validation["models"])
        except Exception as e:
            logger.warning("credentials: capability write failed for %s: %s", account, type(e).__name__)
    return {"credential": stored, "validation": validation, "store": store.status(),
            "activation": "next rolling restart"}


@app.delete("/admin/credentials/{provider}/{account}")
async def admin_delete_credential(provider: str, account: str, request: Request,
                                  x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：删除已录入凭据（已生效的端点要到下次重启才消失）。"""
    _require_admin_access(request, x_api_key)
    store = _credential_store_or_503()
    try:
        await store.delete(provider, account)
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "credential_write_failed", "message": f"{type(e).__name__}"}})
    return {"provider": provider, "account": account, "deleted": True,
            "store": store.status(), "activation": "next rolling restart"}


@app.post("/admin/credentials/{provider}/{account}/validate")
async def admin_validate_credential(provider: str, account: str, request: Request,
                                    x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：对已存凭据重新校验（会调一次上游）。"""
    _require_admin_access(request, x_api_key)
    store = _credential_store_or_503()
    secret = store.resolve(provider, account)
    if secret is None:
        raise HTTPException(status_code=404, detail={"error": {
            "code": "credential_unavailable",
            "message": f"No openable credential stored for {provider}/{account}"}})
    entry = store.listing_for(provider, account)
    try:
        validation = await _validate_credential(provider, account, secret, entry.get("meta") or {})
    except Exception as e:
        raise HTTPException(status_code=502, detail={"error": {
            "code": "validation_unreachable", "message": f"{type(e).__name__}"}})
    try:
        updated = await store.note_validation(provider, account, validation)
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "credential_write_failed", "message": f"{type(e).__name__}"}})
    return {"credential": updated, "validation": validation}


@app.post("/admin/credentials/copilot/device/start")
async def admin_device_start(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：启动 GitHub device flow。device_code 只留在进程内。"""
    _require_admin_access(request, x_api_key)
    _credential_store_or_503()
    DEVICE_FLOWS.prune()
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            COPILOT_DEVICE_CODE_URL, headers={"Accept": "application/json"},
            json={"client_id": COPILOT_CLIENT_ID, "scope": "read:user"})
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail={"error": {
            "code": "device_flow_start_failed", "message": f"GitHub returned {response.status_code}"}})
    payload = decode_json_response(response) or {}
    if not payload.get("device_code"):
        raise HTTPException(status_code=502, detail={"error": {
            "code": "device_flow_start_failed", "message": "No device code returned"}})
    handle = DEVICE_FLOWS.start(payload)
    return {**DEVICE_FLOWS.view(handle),
            "note": "Authorise in the browser, then poll. The device code never leaves the gateway."}


@app.post("/admin/credentials/copilot/device/poll")
async def admin_device_poll(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：轮询一次 device flow；成功则校验后封装入库。"""
    _require_admin_access(request, x_api_key)
    store = _credential_store_or_503()
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail={"error": {"message": "Body must be JSON"}})
    payload = payload or {}
    handle = payload.get("handle")
    account = (payload.get("account") or "").strip()
    if not handle or not account:
        raise HTTPException(status_code=400, detail={"error": {
            "message": "Provide 'handle' and the 'account' name to store it under"}})
    if account in _config_declared_accounts("copilot"):
        raise HTTPException(status_code=409, detail={"error": {
            "code": "account_declared_in_config",
            "message": f"'{account}' is already declared for copilot in config"}})
    try:
        device_code = DEVICE_FLOWS.device_code(handle)
    except DeviceFlowExpired as e:
        raise HTTPException(status_code=410, detail={"error": {
            "code": "device_flow_expired", "message": str(e)}})
    except KeyError:
        raise HTTPException(status_code=404, detail={"error": {
            "code": "device_flow_unknown", "message": "No such device flow; start a new one"}})
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            COPILOT_ACCESS_TOKEN_URL, headers={"Accept": "application/json"},
            json={"client_id": COPILOT_CLIENT_ID, "device_code": device_code,
                  "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
    body = decode_json_response(response) or {}
    token = body.get("access_token")
    if not token:
        # authorization_pending / slow_down 是正常的中间态，不是错误。
        error = body.get("error") or "unknown"
        pending = error in ("authorization_pending", "slow_down")
        return {"pending": pending, "error": None if pending else error,
                "interval": DEVICE_FLOWS.view(handle)["interval"] if pending else None}
    try:
        validation = await _validate_credential("copilot", account, token, {})
    except Exception as e:
        raise HTTPException(status_code=502, detail={"error": {
            "code": "validation_unreachable", "message": f"{type(e).__name__}"}})
    if not validation.get("ok"):
        raise HTTPException(status_code=400, detail={"error": {
            "code": "credential_rejected_upstream",
            "message": "GitHub issued a token but Copilot did not accept it; nothing was stored.",
            "validation": validation}})
    try:
        stored = await store.put("copilot", account, token, {}, validation=validation)
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "credential_write_failed", "message": f"{type(e).__name__}"}})
    DEVICE_FLOWS.finish(handle)
    if key_policy_store is not None and validation.get("models"):
        try:
            await key_policy_store.set_account_capability(account, validation["models"])
        except Exception as e:
            logger.warning("credentials: capability write failed for %s: %s", account, type(e).__name__)
    return {"pending": False, "credential": stored, "validation": validation,
            "activation": "next rolling restart"}


def _copilot_endpoints() -> list:
    """已配置的 Copilot 端点；未配置渠道时为空。

    用 getattr 逐层取，与 `_collect_model_catalog` 同一写法 —— 这些运维视图在
    渠道未配置或只装了一半时也必须能返回，不能靠属性存在来假设。
    """
    return list(getattr(getattr(copilot_proxy, "load_balancer", None), "endpoints", []) or [])


# Why a provider is not a path for this model, as a closed set so the
# Dashboard can branch and tests can assert. `None` means it is a candidate.
MESSAGES_PATH_REASONS = frozenset({'provider_not_configured', 'no_endpoint_permits_model'})


def _messages_path_views(model: str) -> list:
    """每个 Anthropic Messages provider 对这个模型的路径状态，按生效顺序。

    为什么要逐个列出而不是只列能服务的：工作台此前只显示 OpenAI 风格那一份顺序，
    于是 ADB 根本不出现，运维无法区分「有意不在此面」和「漏了」。**缺席本身就是
    那个问题**，所以服务不了的 provider 也要出现并说明原因。

    `forwarded_model` 把「同一模型三种拼法」摆出来 —— 配 Foundry 的 deployments
    必须用 Foundry 的拼法，这是运维最容易配错的一处。
    """
    pools = _messages_pools()
    views = []
    for provider in _messages_provider_order(model):
        pool = pools.get(provider)
        endpoints = list(getattr(getattr(pool, 'load_balancer', None), 'endpoints', ()) or ())
        forwarded = claude_identity.rewrite(model, provider) if model else model
        if pool is None:
            serving, reason = 0, 'provider_not_configured'
        else:
            # 问 supports() 的那一个收口，不在这里复述它的条件（会漂移）。
            # Databricks/Foundry 的 WorkspaceEndpoint 没有 supports()，由同一个
            # endpoint_permits_model 按 models / unity_gateway_models 门控。
            serving = sum(1 for ep in endpoints if endpoint_permits_model(
                ep, forwarded if hasattr(ep, 'supports') or not forwarded else forwarded.lower()))
            reason = None if serving else 'no_endpoint_permits_model'
        views.append({
            'provider': provider,
            'label': PROVIDER_LABELS.get(provider, provider),
            'configured': pool is not None,
            'forwarded_model': forwarded,
            'endpoints_total': len(endpoints),
            'endpoints_serving_model': serving,
            'reason': reason,
        })
    return views


def _copilot_model_id(model: str) -> str:
    """How GHCP spells this model — for **diagnostics only**.

    The Copilot capability snapshot holds the ids the upstream returned, so a
    question about a Claude model has to be asked in Copilot's spelling or the
    answer is `not_in_capability` for a model it serves.

    Deliberately *not* pushed down into `_copilot_support_reason`: that is the
    candidate-decision choke point, and the OpenAI-style path forwards the
    caller's model id verbatim (only `_serve_messages_across_providers`
    rewrites). Rewriting inside the choke point would let `supports()` promise a
    spelling the request body then sends unchanged — a 404 from the upstream
    instead of an honest refusal here.
    """
    return claude_identity.rewrite(model, 'copilot') if model else model


def _model_routing_reset_view(model: str) -> dict:
    """`DELETE /admin/model-routing/{model}` 之后这条规则会变成什么。

    删除是「回到基线」而不是「回到默认顺序」—— 与 `allowed_models` 回落 config
    的 `models`、启用态回落 `enabled:` 完全同一条降级规则。把它算在服务端是因为
    它要与生效顺序共用那一个折算函数；在前端照抄一遍，两边就会在有基线的模型上
    给出不同答案，而不一致的那一份正是确认框里被当真的那份。
    """
    store = key_policy_store
    baseline = store.model_routing_baseline(model) if store is not None else {}
    providers = baseline.get("providers", ())
    return {
        "providers": list(providers),
        "copilot_accounts": list(baseline.get("copilot_accounts", ())),
        "effective_openai_order": list(_openai_order_from(providers)),
        "effective_messages_order": list(_messages_order_from(providers)),
        # 基线自己就可能把 claude 开在 OpenAI 风格入口上，那种情况下清除规则
        # **不会**关闭那两个入口。
        "opens_claude_on_openai_entry_points": (
            "claude" in model.lower()
            and any(p in OPENAI_STYLE_PROVIDERS for p in providers)),
        "source": "config" if baseline else "default",
    }


def _model_routing_view(model: str) -> dict:
    """一条规则的三段：模型 → provider 顺序 → GHCP 账户。"""
    store = key_policy_store
    endpoints = _copilot_endpoints()
    # 直接问 `supports()` 而不是复述它的条件：启用态、per-model 账户选择、
    # allowed_models、capability 与 config 的 models 列表全在那一个收口里，
    # 在这里再写一遍必然漂移。不传 api_type —— 要答的是「这条规则有没有把
    # 候选清空」，而不是某一个入口的候选集。
    #
    # 问的是 **GHCP 自己的拼法**：capability 快照存的是上游返回的 id，而
    # `_messages_path_views` 早就按 `forwarded` 问同一个收口。两处拼法不同
    # 时，同一个响应会既说 Copilot 这一跳能服务、又说没有账户能服务它。
    effective = [ep.name for ep in endpoints if ep.supports(_copilot_model_id(model))]
    # 两段各自问一次「值 + 来源」。来源必须由查找本身给出：一条 config 基线规则
    # 若渲染成「已保存」，运维会去找一行并不存在的数据库记录 —— 本仓库视为
    # 比没有诊断更糟的那种「诊断与判断打架」。
    preference, preference_source = (store.model_preference_resolution(model)
                                     if store is not None else ((), None))
    accounts, accounts_source = (store.model_accounts_resolution(model)
                                 if store is not None else ((), None))
    return {
        "model": model,
        "providers": list(preference),
        # 'overlay' = 策略库里的行，'config' = ConfigMap 的 model_routing 基线，
        # null = 两处都没有规则（按默认顺序）。
        "providers_source": preference_source,
        "effective_openai_order": list(_openai_provider_order(model)),
        "copilot_accounts": list(accounts),
        "copilot_accounts_source": accounts_source,
        # 客户端算不出这个：要同时拿到 capability、allowed_models 和启用态。
        "effective_copilot_accounts": effective,
        # 有端点却一个都不合格 = 这条规则把 GHCP 候选清空了。不是错误（provider
        # fallback 仍在），但运维必须被告知，否则会以为流量已经指到 GHCP。
        # 压根没配 Copilot 不算 —— 那不是规则造成的。
        "copilot_candidates_empty": bool(endpoints) and not effective,
        "opens_claude_on_openai_entry_points": ("claude" in model.lower()
                                                and _model_pinned_to_openai_style_provider(model)),
        # 清除这条规则后会回到什么。没有 config 基线时就是今天的默认顺序与
        # 「不限定账户」，所以调用方不需要分支判断「有没有基线」。
        "reset_to": _model_routing_reset_view(model),
        # /v1/messages 面的三条路径各自状态。服务不了的也列出来并说明原因 ——
        # 缺席正是「看不出 ADB 是有意不在此面还是漏了」的根源。
        "effective_messages_order": list(_messages_provider_order(model)),
        "messages_paths": _messages_path_views(model),
    }


@app.get("/admin/model-routing")
async def admin_model_routing(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：per-model 的 provider 优先序与 GHCP 账户选择。

    同时返回两个下拉的数据源，让这一个端点自足 —— Dashboard 把三段呈现为一行，
    分三次请求去凑选项会让「有哪些模型可选」和「规则里写了什么」不同步。
    """
    _require_admin_access(request, x_api_key)
    store = key_policy_store
    preferences = store.model_preferences_snapshot() if store is not None else {}
    selections = store.model_accounts_snapshot() if store is not None else {}
    # config 基线声明的模型也要列出来，否则策略库不可达时整页是空的 —— 而那恰好
    # 是基线在生效、最需要看见它的时候。每行自带 `*_source` 说明来自哪一层。
    baseline = store.routing_baseline_snapshot() if store is not None else {}
    accounts = [{"account": ep.name, "enabled": _copilot_account_enabled(ep)}
                for ep in _copilot_endpoints()]
    return {
        # 两个维度各自都能单独成规则，所以列表是它们的并集。
        "preferences": [_model_routing_view(model)
                        for model in sorted(set(preferences) | set(selections)
                                            | set(baseline))],
        "providers": list(PROVIDER_IDS),
        "provider_labels": dict(PROVIDER_LABELS),
        # 两个协议面各发一份选项。只给 OpenAI 面那一份时，工作台的顺序下拉里唯一的
        # 「Foundry」是 azure_openai（gpt 那一面），选它对 Claude 毫无作用，而真正
        # 想选的 azure_anthropic 根本无法命名 —— 一个没有选项的面就是配不了的面。
        "default_openai_order": list(OPENAI_STYLE_PROVIDERS),
        "default_messages_order": list(claude_identity.DEFAULT_CLAUDE_ORDER),
        # 下拉数据源。known_models 是运维核验过的时点目录，不是供应商能力认证。
        "known_models": _collect_openai_model_ids(),
        "copilot_accounts_available": accounts,
        "policy": _policy_status_view(),
        "note": _model_routing_note(),
    }


def _codex_visibility_rules() -> dict:
    store = key_policy_store
    return store.codex_visibility() if store is not None else dict(CODEX_VISIBILITY_BASELINE)


def _codex_visibility_row(model, catalog, client_version, rules) -> dict:
    store = key_policy_store
    rule, source = (store.codex_visibility_resolution(model) if store is not None
                    else (CODEX_VISIBILITY_BASELINE.get(model), "config" if model in CODEX_VISIBILITY_BASELINE else None))
    in_seed = model in codex_catalog._seed()
    return {
        "model": model,
        # reason 与 /models 的 `models` 数组同一份判断，null = Codex 里看得到。
        "reason": codex_catalog.exclusion_reason(model, catalog, client_version, rules),
        "in_seed": in_seed,
        "routable": model in catalog,
        "entry_points": list(catalog.get(model) or ()),
        "rule": rule,
        "source": source,
        # 种子外条目的上下文窗口、reasoning 档位等全取自模板，不是该模型自己的。
        "inferred_metadata": bool(not in_seed and rule and rule.get("template")),
    }


@app.get("/admin/codex-models")
async def admin_codex_models(request: Request, client_version: Optional[str] = None,
                             x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：Codex 选择器里每个模型看得到与否、以及为什么。

    行集合 = 可路由模型 ∪ 种子 ∪ 有规则的模型（Claude 除外 —— 它们永不进 Codex，
    列出来只是噪音）。`client_version` 可选，按它判版本门槛。
    """
    _require_admin_access(request, x_api_key)
    catalog = _collect_model_catalog()
    rules = _codex_visibility_rules()
    universe = (set(catalog) | set(codex_catalog._seed()) | set(rules))
    models = sorted(m for m in universe
                    if codex_catalog.exclusion_reason(m, catalog, None, rules) != "claude_excluded")
    return {
        "models": [_codex_visibility_row(m, catalog, client_version, rules) for m in models],
        "templates": sorted(codex_catalog._seed()),
        "reasons": list(codex_catalog.EXCLUSION_REASONS),
        "client_version": client_version,
        "policy": _policy_status_view(),
    }


@app.put("/admin/codex-models/{model}")
async def admin_set_codex_model(model: str, request: Request,
                                x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """设置一个模型的 Codex 可见性：`{"shown": bool, "template": slug|null}`。

    运行时 overlay，即时生效。规则在写入前整条校验，非法则 400 且不落库。
    """
    _require_admin_access(request, x_api_key)
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Codex visibility storage is not configured."}})
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail={"error": {"message": "Body must be JSON"}})
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail={"error": {"message": "Body must be a JSON object"}})
    entry_points = _collect_model_catalog().get(model)
    if entry_points and RESPONSES_ENTRY_POINT not in entry_points:
        # 这条规则永远不会生效：Codex 只走 Responses。落库只会留下一条看着像配好了的死规则。
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_codex_visibility",
            "message": f"{model} has no verified /v1/responses entry point, so Codex cannot use it."}})
    try:
        codex_catalog.validate_rule(model, payload)
        await key_policy_store.set_codex_visibility(
            model, shown=payload.get("shown"), template=payload.get("template"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_codex_visibility", "message": str(e)}})
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    catalog = _collect_model_catalog()
    return {**_codex_visibility_row(model, catalog, None, _codex_visibility_rules()),
            "policy": _policy_status_view()}


@app.delete("/admin/codex-models/{model}")
async def admin_clear_codex_model(model: str, request: Request,
                                  x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """清除该模型的 overlay 规则，回到 config `codex_models` 基线（没声明则为种子默认）。幂等。"""
    _require_admin_access(request, x_api_key)
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Codex visibility storage is not configured."}})
    try:
        await key_policy_store.clear_codex_visibility(model)
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    catalog = _collect_model_catalog()
    return {**_codex_visibility_row(model, catalog, None, _codex_visibility_rules()),
            "policy": _policy_status_view()}


@app.put("/admin/model-routing/{model}")
async def admin_set_model_routing(model: str, request: Request,
                                  x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：设置某模型的 provider 优先序与 GHCP 账户选择。

    两段都是可选的：省略 `providers` 只改账户，省略 `copilot_accounts` 不动账户。
    `copilot_accounts: []` / `null` 是**显式清除**，回到「不限定」的基线。

    两段都在任何写入**之前**校验完 —— 第三个字段打错一个字母却让 provider 那半边
    已经生效，是最难排查的一种半应用。
    """
    _require_admin_access(request, x_api_key)
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Model routing storage is not configured."}})
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail={"error": {"message": "Body must be JSON"}})
    payload = payload or {}
    has_providers = "providers" in payload
    has_accounts = "copilot_accounts" in payload
    if not has_providers and not has_accounts:
        raise HTTPException(status_code=400, detail={"error": {
            "message": "Provide 'providers' and/or 'copilot_accounts'"}})
    selection = ()
    try:
        if has_providers:
            ordered_providers(payload.get("providers"))
        if has_accounts:
            selection = normalise_accounts(payload.get("copilot_accounts"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_model_routing", "message": str(e)}})
    if has_accounts and selection:
        configured = {ep.name for ep in _copilot_endpoints()}
        unknown = sorted(set(selection) - configured)
        if unknown:
            # 名字写错就静默生效 = 把该模型的 GHCP 候选清空，而 UI 上看着像配好了。
            raise HTTPException(status_code=400, detail={"error": {
                "code": "unknown_copilot_account",
                "message": (f"Not configured Copilot endpoints: {', '.join(unknown)}. "
                            "GET /admin/copilot/accounts lists the available names.")}})
    try:
        if has_providers:
            await key_policy_store.set_model_preference(model, payload.get("providers"))
        if has_accounts:
            await key_policy_store.set_model_accounts(model, payload.get("copilot_accounts"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_model_routing", "message": str(e)}})
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    return {**_model_routing_view(model), "policy": _policy_status_view()}


@app.get("/admin/model-routing/{model}")
async def admin_model_routing_candidates(model: str, request: Request,
                                         x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：**一个模型、每个账户、各自被哪一层摘掉**。

    回答的是「这个账户为什么不接这个模型的流量」。逐层裁决与总裁决一起返回，
    所以不必靠对照两个页面去推 —— 两个账户维度的层（per-model 的账户选择与
    per-account 的 allowed_models）是交集，光看一边永远得不出结论。

    列出**全部**已配置账户而不只是候选：被摘掉的那几行正是打开这个视图要看的。
    reason 取自 `CopilotEndpoint.supports()` 背后那同一个函数，不是另写一份判断。

    `serves_model_ignoring_selection` 回答「若选上它，它能服务吗」，让 Dashboard
    能在**保存之前**算出生效候选（客户端只做一次交集，不复制策略）。

    注意 reason 和 capability 一样是**时点**判断，不是能力认证。
    """
    _require_admin_access(request, x_api_key)
    if not copilot_proxy:
        raise HTTPException(status_code=404, detail={"error": {
            "message": "GitHub Copilot is not configured"}})
    store = key_policy_store
    selection = set(store.model_accounts(model)) if store is not None else set()
    accounts = []
    # 同 `_model_routing_view`：capability 存的是上游的拼法，逐层裁决必须用
    # GHCP 自己的 id 去问，否则一个它确实在服务的 Claude 模型会被报成
    # `not_in_capability`。
    asked = _copilot_model_id(model)
    for ep in _copilot_endpoints():
        policy = _copilot_account_policy(ep.name)
        reason = _copilot_support_reason(ep, asked)
        ignoring = _copilot_support_reason(ep, asked, ignore_model_selection=True)
        accounts.append({
            "account": ep.name,
            "enabled": _copilot_account_enabled(ep),
            "enablement_source": "operator" if policy.get("enabled_decided") else "config",
            "selected": ep.name in selection,
            "serves_model": reason is None,
            "reason": reason,
            # 「选上它会怎样」与「现在它怎样」分开报：没有前者，勾一个没有该
            # 模型能力的账户会看起来成功，直到请求失败才暴露。
            "serves_model_ignoring_selection": ignoring is None,
            "reason_ignoring_selection": ignoring,
            # 不是排除原因，是通配警告：没发现过能力的账户服务所有模型。
            "capability_known": bool(policy["capability"]),
            "requests": ep.total_requests,
            "circuit_open": ep.circuit_open,
        })
    return {
        **_model_routing_view(model),
        "accounts": accounts,
        "reasons": sorted(COPILOT_EXCLUSION_REASONS),
        "policy": _policy_status_view(),
        "counters_are_process_local": True,
        "note": ("Per-account verdicts for one model, each naming the layer that decided. "
                 "A null reason means the account is a candidate. reason is point-in-time, "
                 "like capability, and is not a capability certification."),
    }


@app.delete("/admin/model-routing/{model}")
async def admin_clear_model_routing(model: str, request: Request,
                                    x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：清除整条规则，回到默认顺序与不限定账户（claude-* 随之重新被拒）。

    两个维度一起清：UI 上这是一行，「清除」只清一半会留下看不见的账户限定。
    """
    _require_admin_access(request, x_api_key)
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Model routing storage is not configured."}})
    try:
        await key_policy_store.clear_model_preference(model)
        await key_policy_store.clear_model_accounts(model)
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    return {**_model_routing_view(model), "policy": _policy_status_view()}


async def _discover_copilot_capability(endpoint: "CopilotEndpoint") -> list:
    """问上游该账户实际服务哪些模型。时点发现，不是能力认证。

    用网关自己的 editor 头部 —— 缺了它们 GitHub 会以 `Please only use
    approved clients for Copilot.` 回 403，我排查时就先被这一点误导过。
    """
    session = await copilot_proxy.get_session_token(endpoint)
    headers = {"Authorization": f"Bearer {session}", "Accept": "application/json",
               "Editor-Version": COPILOT_HEADERS["Editor-Version"],
               "Editor-Plugin-Version": COPILOT_HEADERS["Editor-Plugin-Version"],
               "Copilot-Integration-Id": COPILOT_HEADERS["Copilot-Integration-Id"],
               "User-Agent": COPILOT_HEADERS["User-Agent"]}
    url = (endpoint.session_base_url or COPILOT_DEFAULT_BASE_URL).rstrip("/") + "/models"
    async with httpx.AsyncClient(timeout=25.0) as client:
        response = await client.get(url, headers=headers)
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail={"error": {
            "code": "capability_discovery_failed",
            "message": f"Upstream returned {response.status_code} for the account model list."}})
    payload = decode_json_response(response)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=502, detail={"error": {
            "code": "capability_discovery_failed", "message": "Unparsable model list."}})
    return _copilot_capability_models(payload)


# 只收网关有入口的类型：上游同一清单里还有 embeddings（实测 3 个）与 decisions
# （2 个），本网关没有对应的 GHCP 入口，收进来会让 /models 宣传一个不存在的能力。
# `image` 自 2026-12-17 起有了 `/v1/images/*`。
#
# 上游每个条目还自带 supported_endpoints（实测与我手工核验的结果一致），
# 用它替代静态注解表是更准的做法，但会改变 capability 的数据形状，留到第二步。
COPILOT_DISCOVERED_TYPES = ("chat", "image")


def _copilot_capability_models(payload: dict) -> list:
    return sorted({str(item.get("id")) for item in (payload.get("data") or [])
                   if isinstance(item, dict) and item.get("id")
                   and (item.get("capabilities") or {}).get("type") in COPILOT_DISCOVERED_TYPES})


def _copilot_candidate_universe() -> tuple:
    """要拿来问「这个账户服务得了几个模型」的模型集合。

    目录 ∪ 各账户已发现的 capability：目录是人工核验过的时点快照，而 capability
    是上游事实，刚发现、还没进目录的模型照样是真实可服务的。只取目录会把它们
    算成零，于是一个正常工作的账户看起来像是闲置的。
    """
    models = set(_collect_openai_model_ids())
    for ep in _copilot_endpoints():
        models |= set(_copilot_account_policy(ep.name)["capability"])
    return tuple(sorted(models))


def _copilot_account_view(endpoint: "CopilotEndpoint", universe=None) -> dict:
    policy = _copilot_account_policy(endpoint.name)
    # 「已启用」与「真的在接流量」是两个问题。账户可以开着却一个模型都服务不了
    # —— 因为**另一层**（路由页写的 per-model 账户选择）把它从每个模型上摘掉了。
    # 只显示开关会让人读成「开着就是在用」。ALB 把这种「已注册但没有规则路由到
    # 它」单独报成 unused 而不是 unhealthy，正是同一个理由。
    if universe is None:
        universe = _copilot_candidate_universe()
    serves = sum(1 for model in universe if endpoint.supports(model))
    return {
        "account": endpoint.name,
        "serves_models": serves,
        "receiving_traffic": serves > 0,
        # 生效态 = 配置基线，被显式写入接管后由写入决定。enablement_source 说明
        # 这个值现在由谁决定 —— 「未启用」与「已停用」都不接流量，但只有后者
        # 是运维的决定，两者混为一谈会让人以为自己关过某个从没开过的账户。
        "enabled": _copilot_account_enabled(endpoint),
        "enabled_in_config": bool(getattr(endpoint, "enabled_in_config", True)),
        "enablement_source": "operator" if policy.get("enabled_decided") else "config",
        "configured_models": list(endpoint.models or []),
        "api_types": list(endpoint.api_types),
        "capability": list(policy["capability"]),
        "capability_at": policy["capability_at"],
        "allowed_models": list(policy["allowed_models"]) if policy["allowed_models"] else None,
        "token_source": endpoint.token_source.get("type"),
        "requests": endpoint.total_requests,
        "circuit_open": endpoint.circuit_open,
    }


@app.get("/admin/copilot/accounts")
async def admin_copilot_accounts(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：Copilot 账户的启用态、已发现能力与允许模型。

    只返回账户名与模型名，**不返回任何 token 或可反推的前缀**。请求数是端点
    的进程内累计，重启归零。
    """
    _require_admin_access(request, x_api_key)
    if not copilot_proxy:
        raise HTTPException(status_code=404, detail={"error": {"message": "GitHub Copilot is not configured"}})
    # 一次算好，所有账户共用 —— 每行各算一遍会把这个只读视图变成 N× 的工作。
    universe = _copilot_candidate_universe()
    return {
        "accounts": [_copilot_account_view(ep, universe)
                     for ep in copilot_proxy.load_balancer.endpoints],
        # 说清 serves_models 是按什么数出来的：时点目录 ∪ 已发现能力，
        # 不是「世上所有模型」。
        "catalogue_models": len(universe),
        "policy": _policy_status_view(),
        "counters_are_process_local": True,
        "note": ("capability is a point-in-time discovery from upstream, not a capability "
                 "certification. The effective model set is capability ∩ allowed_models. "
                 "receiving_traffic is 'enabled AND a candidate for at least one known "
                 "model' — an enabled account can still serve nothing if a per-model "
                 "account selection excluded it everywhere."),
    }


@app.put("/admin/copilot/accounts/{account}")
async def admin_set_copilot_account(account: str, request: Request,
                                    x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：切换账户启用态与允许模型（只能在已发现 capability 内勾选）。"""
    _require_admin_access(request, x_api_key)
    if not copilot_proxy:
        raise HTTPException(status_code=404, detail={"error": {"message": "GitHub Copilot is not configured"}})
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Account policy storage is not configured."}})
    endpoint = next((ep for ep in copilot_proxy.load_balancer.endpoints if ep.name == account), None)
    if endpoint is None:
        raise HTTPException(status_code=404, detail={"error": {
            "message": f"Account '{account}' is not a configured Copilot endpoint"}})
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail={"error": {"message": "Body must be JSON"}})
    payload = payload or {}
    kwargs = {}
    if "enabled" in payload:
        kwargs["enabled"] = payload["enabled"]
    if "allowed_models" in payload:
        kwargs["allowed_models"] = payload["allowed_models"]
    if not kwargs:
        raise HTTPException(status_code=400, detail={"error": {
            "message": "Provide 'enabled' and/or 'allowed_models'"}})
    # 配置声明为 inert 的账户没有 configured_models，直接启用就等于通配：它会
    # 成为每个模型的候选，包括自己席位没有的那些。先发现能力，再启用。
    if (kwargs.get("enabled") is True and not getattr(endpoint, "enabled_in_config", True)
            and not endpoint.models and not _copilot_account_policy(account)["capability"]):
        raise HTTPException(status_code=400, detail={"error": {
            "code": "capability_unknown",
            "message": (f"Account '{account}' is declared inert in config and has no discovered "
                        "capability, so enabling it would make it a candidate for every model. "
                        f"POST /admin/copilot/accounts/{account}/discover first.")}})
    try:
        await key_policy_store.set_account(account, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_account_policy", "message": str(e)}})
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    return {"account": _copilot_account_view(endpoint), "policy": _policy_status_view()}


@app.post("/admin/copilot/accounts/{account}/discover")
async def admin_discover_copilot_account(account: str, request: Request,
                                          x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：重新发现该账户的模型能力并存快照。会调用一次上游。"""
    _require_admin_access(request, x_api_key)
    if not copilot_proxy:
        raise HTTPException(status_code=404, detail={"error": {"message": "GitHub Copilot is not configured"}})
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Account policy storage is not configured."}})
    endpoint = next((ep for ep in copilot_proxy.load_balancer.endpoints if ep.name == account), None)
    if endpoint is None:
        raise HTTPException(status_code=404, detail={"error": {
            "message": f"Account '{account}' is not a configured Copilot endpoint"}})
    models = await _discover_copilot_capability(endpoint)
    try:
        await key_policy_store.set_account_capability(account, models)
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    return {"account": _copilot_account_view(endpoint), "discovered": len(models),
            "policy": _policy_status_view()}


def _require_admin_key(request: Request, x_api_key: Optional[str]) -> str:
    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    return actual_key


# ---- Dashboard 面板会话 ----
#
# 面板的每次写入都需要凭据，而用 LB API Key 充当它意味着要么每保存一次重输一遍，
# 要么把 key 放在页面脚本的变量里。独立密码配 HttpOnly cookie 同时解决两件事：
# 会话由浏览器携带，**页面脚本什么都不持有**，XSS 也就没有可偷的东西。
#
# 它不替代 API Key —— curl、脚本、以及没配密码的部署仍按 header 鉴权。这是多一条
# 入口，不是换一条。
#
# 为什么必须有长度下限和退避：密码是人设的、天生低熵，所以在线猜测才是现实威胁；
# 而 `/admin/*` 由没有 OAuth 的那个 ingress 提供，对公网可达。
PANEL_PASSWORD_ENV = "LB_DASHBOARD_PASSWORD"
PANEL_SESSION_COOKIE = "lb_panel"
PANEL_SESSION_TTL_SECONDS = 1800          # 30 分钟滑动窗口
PANEL_PASSWORD_MIN_LENGTH = 12
PANEL_LOCKOUT_THRESHOLD = 5
PANEL_LOCKOUT_BASE_SECONDS = 30
PANEL_LOCKOUT_MAX_SECONDS = 3600
# 存验证器而不是密码。上游凭据必须可重放给上游所以用 AES 封装；面板密码只需要
# **验证**，所以单向哈希严格更好 —— 即使 LB_CREDENTIAL_KEY 泄露也推不出密码，
# 而且这条路径压根不依赖那把密钥。
PANEL_PASSWORD_ALGORITHM = "pbkdf2_sha256"
PANEL_PASSWORD_ITERATIONS = 600_000
PANEL_PASSWORD_SALT_BYTES = 16

# token 的 sha256 → 过期时刻。**存摘要不存明文**：真正的 token 只在浏览器 cookie 里，
# 进程重启后全部会话失效（与「刷新页面即失效」相当，不是故障）。
_PANEL_SESSIONS: Dict[str, float] = {}
# 客户端标识 → (连续失败次数, 锁定到期时刻)。进程内，重启归零；它挡的是在线暴力，
# 不是分布式撞库。
_PANEL_FAILURES: Dict[str, tuple] = {}


def _panel_password_env() -> Optional[str]:
    """env 里的面板密码（**基线**）；未配置或过短时返回 None。

    返回 None 意味着这条基线不可用，**不是无需密码** —— 调用方必须在两个来源
    都没有时让登录整体不可用。

    故意不进 `LB_SETTINGS`：`/config/effective` 会把整个 settings 字典返回给任何
    持有效 key 的调用方。
    """
    raw = os.getenv(PANEL_PASSWORD_ENV) or ""
    if not raw:
        return None
    if len(raw) < PANEL_PASSWORD_MIN_LENGTH:
        # 只报长度要求，不报配了什么。长度判的是**字符数**而不是字节数 ——
        # `kubectl describe secret` 报字节，多字节密码会在那边看着够长。
        logger.error("panel: %s is shorter than %d characters; panel login stays disabled",
                     PANEL_PASSWORD_ENV, PANEL_PASSWORD_MIN_LENGTH)
        return None
    return raw


def _panel_password_overlay() -> Optional[str]:
    """存储里的验证器（**overlay**），没有则 None。

    与其他每一层共用那条降级规则：overlay 缺失或未加载时回落配置基线，这里的
    基线是 env。注意回落的后果在这一层比别处尖锐 —— 多副本下改过密码的副本用
    新的，其余副本到重启前仍认 env 里的旧密码。
    """
    store = key_policy_store
    if store is None:
        return None
    return store.panel_password_verifier()


def _panel_password_source() -> str:
    """密码此刻由谁提供：`store` / `env` / `none`。只回来源，不回内容。"""
    if _panel_password_overlay():
        return "store"
    return "env" if _panel_password_env() is not None else "none"


def _panel_password_configured() -> bool:
    return _panel_password_source() != "none"


def _panel_password_seal(password: str) -> str:
    """把密码变成 `算法$迭代数$盐$哈希`。同步 CPU 操作，调用方必须丢进线程。"""
    salt = secrets.token_bytes(PANEL_PASSWORD_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PANEL_PASSWORD_ITERATIONS)
    return "$".join((PANEL_PASSWORD_ALGORITHM, str(PANEL_PASSWORD_ITERATIONS),
                     base64.b64encode(salt).decode(), base64.b64encode(digest).decode()))


def _panel_password_verify_sealed(password: str, verifier: str) -> bool:
    """同步校验。迭代数从验证器里读，所以调整成本不会作废既有记录。"""
    try:
        algorithm, iterations, salt_b64, digest_b64 = verifier.split("$")
        if algorithm != PANEL_PASSWORD_ALGORITHM:
            return False
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(),
                                     base64.b64decode(salt_b64), int(iterations))
    except Exception:
        # 坏掉的验证器不放行 —— 它是 overlay，但「读不懂」不等于「没有」。
        logger.error("panel: stored password verifier is unreadable; refusing to accept it")
        return False
    return hmac.compare_digest(actual, expected)


async def _panel_password_matches(supplied: str) -> bool:
    """overlay 优先，缺失回落 env。两个都没有 → 一律不通过。"""
    verifier = _panel_password_overlay()
    if verifier:
        # PBKDF2 是六十万轮 HMAC，放在事件循环里会把整个进程卡住。
        return await asyncio.to_thread(_panel_password_verify_sealed, supplied, verifier)
    baseline = _panel_password_env()
    if baseline is None:
        return False
    return hmac.compare_digest(supplied, baseline)


async def _panel_check_password(client: str, supplied: str) -> None:
    """校验密码并维护退避；不通过就抛，通过则清计数。

    登录与改密码共用这一个 —— 改密码要出示当前密码，如果那条路径不计退避，
    它就是一个绕过登录退避的猜测通道。
    """
    remaining = _panel_lockout_remaining(client)
    if remaining:
        # 锁定期内连正确密码也拒 —— 否则退避只是减速带，第六次猜对照样进得去。
        # 响应也不区分对错，不然它就成了一个旁路的密码预言机。
        raise HTTPException(status_code=429, headers={"Retry-After": str(remaining)},
                            detail={"error": {
                                "code": "too_many_attempts",
                                "message": "Too many attempts. Try again later."}})
    if not await _panel_password_matches(supplied):
        _panel_note_failure(client)
        raise HTTPException(status_code=401, detail={"error": {
            "code": "invalid_panel_password", "message": "Incorrect password."}})
    _PANEL_FAILURES.pop(client, None)


def _panel_client_id(request: Request) -> str:
    """退避的计数单位。取直连地址而不是 XFF —— 后者由调用方提供，可以随手伪造，
    拿它做 key 等于让攻击者自带无限多个配额。"""
    return getattr(getattr(request, "client", None), "host", None) or "unknown"


def _panel_lockout_remaining(client: str) -> int:
    count, until = _PANEL_FAILURES.get(client, (0, 0.0))
    if count < PANEL_LOCKOUT_THRESHOLD:
        return 0
    remaining = until - time.time()
    if remaining <= 0:
        return 0
    return max(1, int(math.ceil(remaining)))


def _panel_note_failure(client: str) -> None:
    count, _ = _PANEL_FAILURES.get(client, (0, 0.0))
    count += 1
    # 到达阈值后每次失败再翻倍，有上限。
    excess = max(0, count - PANEL_LOCKOUT_THRESHOLD)
    delay = min(PANEL_LOCKOUT_BASE_SECONDS * (2 ** excess), PANEL_LOCKOUT_MAX_SECONDS)
    _PANEL_FAILURES[client] = (count, time.time() + delay)


def _panel_session_create() -> str:
    token = secrets.token_urlsafe(32)
    _PANEL_SESSIONS[hashlib.sha256(token.encode()).hexdigest()] = (
        time.time() + PANEL_SESSION_TTL_SECONDS)
    return token


def _panel_session_expiry(request: Request, *, renew: bool = False) -> Optional[float]:
    """该请求携带的会话的到期时刻；无效或过期返回 None。

    `renew=True` 时滑动续期 —— 持续操作不该被踢，闲置才该。
    """
    token = request.cookies.get(PANEL_SESSION_COOKIE)
    if not token:
        return None
    digest = hashlib.sha256(token.encode()).hexdigest()
    expires_at = _PANEL_SESSIONS.get(digest)
    if expires_at is None:
        return None
    if expires_at <= time.time():
        # 过期条目立刻丢掉，不留在表里。
        _PANEL_SESSIONS.pop(digest, None)
        return None
    if renew:
        expires_at = time.time() + PANEL_SESSION_TTL_SECONDS
        _PANEL_SESSIONS[digest] = expires_at
    return expires_at


def _panel_cookie_kwargs(request: Request) -> dict:
    # Secure 只在 https 下加：本地 http 调试时带 Secure 的 cookie 根本不会被存下来。
    forwarded = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    secure = request.url.scheme == "https" or forwarded == "https"
    return {"httponly": True, "samesite": "strict", "secure": secure,
            # 最小作用域：`/stats/dashboard` 本身不需要这个 cookie。
            "path": "/admin"}


def _require_admin_access(request: Request, x_api_key: Optional[str]) -> str:
    """面板会话或 API Key，二者之一。

    所有 admin 端点共用这一处收口，所以加一种入口不需要逐个端点改。
    """
    if _panel_session_expiry(request, renew=True) is not None:
        return "panel-session"
    return _require_admin_key(request, x_api_key)


@app.get("/admin/session")
async def admin_session_status(request: Request):
    """面板会话状态。**不需要凭据** —— 页面第一个请求就是它，用来回答「要不要登录、
    怎么登录」；要求凭据才能问这个问题是循环的。

    只回答布尔与剩余秒数，不回显密码、不回显 token。
    """
    expires_at = _panel_session_expiry(request)
    return {
        "authenticated": expires_at is not None,
        "expires_in": max(0, int(expires_at - time.time())) if expires_at else 0,
        "password_configured": _panel_password_configured(),
        # 来源而非内容。页面要据此说清「改密码会覆盖 env」还是「这是首次设置」，
        # 否则运维改完会以为 Secret 里那份还在生效。
        "password_source": _panel_password_source(),
        # 让 UI 知道该显示密码框还是回落到 API Key 框。
        "auth_methods": (["panel_password", "api_key"] if _panel_password_configured()
                         else ["api_key"]),
        "session_ttl_seconds": PANEL_SESSION_TTL_SECONDS,
        "note": ("The session cookie is HttpOnly, so page scripts never hold a credential. "
                 "Sessions are process-local and do not survive a restart."),
    }


@app.post("/admin/session")
async def admin_session_login(request: Request,
                              x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """用面板密码**或**一个有效的 API Key 换一个 HttpOnly 会话 cookie。

    为什么 API Key 也能换：没配面板密码的部署要回落到 key，而如果那条路径让页面
    脚本一直持着 key，「脚本不持有凭据」就只在一半情况下成立。两条入口都换成
    同一种会话，这个性质才是无条件的。安全上也等价 —— 能出示有效 key 的人本来
    就能直接调用每个 admin 端点。

    退避只计密码路径：API Key 是高熵的，而且拿面板的失败去锁住运维脚本是另一种
    自伤。
    """
    configured = _panel_password_configured()
    client = _panel_client_id(request)
    try:
        payload = await request.json()
    except Exception:
        # 纯 API Key 登录不需要 body，所以无法解析不等于出错。
        payload = {}
    supplied = (payload or {}).get("password")

    if isinstance(supplied, str) and supplied:
        if not configured:
            raise HTTPException(status_code=503, detail={"error": {
                "code": "panel_password_not_configured",
                "message": (f"No panel password is set: neither a stored one nor "
                            f"{PANEL_PASSWORD_ENV} (at least "
                            f"{PANEL_PASSWORD_MIN_LENGTH} characters). Panel login is "
                            "disabled; use an API key.")}})
        await _panel_check_password(client, supplied)
    else:
        key = _extract_api_key(request, x_api_key)
        if not (key and _verify_lb_api_key(key)):
            if not configured:
                raise HTTPException(status_code=503, detail={"error": {
                    "code": "panel_password_not_configured",
                    "message": (f"No panel password is set: neither a stored one nor "
                                f"{PANEL_PASSWORD_ENV} (at least "
                                f"{PANEL_PASSWORD_MIN_LENGTH} characters). Supply a valid "
                                "API key instead.")}})
            raise HTTPException(status_code=400, detail={"error": {
                "code": "password_required",
                "message": "Provide a 'password' string, or a valid API key."}})

    # 重新登录替换旧会话，而不是越堆越多。单用户面板不需要并发会话。
    if _panel_session_expiry(request) is not None:
        stale = request.cookies.get(PANEL_SESSION_COOKIE) or ""
        _PANEL_SESSIONS.pop(hashlib.sha256(stale.encode()).hexdigest(), None)
    token = _panel_session_create()
    response = JSONResponse({
        "authenticated": True,
        "expires_in": PANEL_SESSION_TTL_SECONDS,
        "note": "The session is in the cookie; nothing is returned for scripts to store.",
    })
    response.set_cookie(PANEL_SESSION_COOKIE, token,
                        max_age=PANEL_SESSION_TTL_SECONDS, **_panel_cookie_kwargs(request))
    return response


@app.delete("/admin/session")
async def admin_session_logout(request: Request):
    """登出：服务端失效 token，并清掉浏览器里的那一份。

    没有会话时也返回 200 —— 这是幂等的「确保已登出」，不是「删除一条记录」。
    """
    token = request.cookies.get(PANEL_SESSION_COOKIE)
    if token:
        _PANEL_SESSIONS.pop(hashlib.sha256(token.encode()).hexdigest(), None)
    response = JSONResponse({"authenticated": False})
    kwargs = _panel_cookie_kwargs(request)
    # 只删服务端条目会让浏览器继续发一个已经没用的 cookie。
    response.delete_cookie(PANEL_SESSION_COOKIE, path=kwargs["path"],
                           samesite=kwargs["samesite"], secure=kwargs["secure"],
                           httponly=kwargs["httponly"])
    return response


async def _panel_password_proof(request: Request, x_api_key: Optional[str],
                                payload: dict) -> str:
    """证明调用方有权改面板密码。返回用了哪条凭据，便于回执说清。

    会话本身不够：它可能是用 API Key 换来的，那并不证明调用方知道当前密码。
    所以要么出示当前密码，要么出示一把有效的 API Key —— 后者是 break-glass，
    它不多给任何权限（持 key 的人本来就能调每个 admin 端点），但它是**存储里的
    密码被忘记之后唯一的回头路**。
    """
    key = _extract_api_key(request, x_api_key)
    if key and _verify_lb_api_key(key):
        return "api_key"
    current = payload.get("current_password")
    if not (isinstance(current, str) and current):
        raise HTTPException(status_code=400, detail={"error": {
            "code": "current_password_required",
            "message": ("Provide 'current_password', or a valid API key. A session alone "
                        "does not prove knowledge of the current password.")}})
    if not _panel_password_configured():
        raise HTTPException(status_code=503, detail={"error": {
            "code": "panel_password_not_configured",
            "message": "No panel password is set; supply a valid API key to set the first one."}})
    await _panel_check_password(_panel_client_id(request), current)
    return "current_password"


def _panel_sessions_except(keep: Optional[str]) -> None:
    """除调用方自己那一条外，全部失效。

    改过密码还留着旧会话等于改了一半。保留自己那条只是不让人刚改完就被踢出去。
    """
    survivor = hashlib.sha256(keep.encode()).hexdigest() if keep else None
    for digest in [d for d in _PANEL_SESSIONS if d != survivor]:
        _PANEL_SESSIONS.pop(digest, None)


@app.put("/admin/panel-password")
async def admin_set_panel_password(request: Request,
                                   x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：设置或更改面板密码（存**单向验证器**，不存密码）。

    写入的是 PBKDF2-SHA256 验证器，所以即使 `LB_CREDENTIAL_KEY` 泄露也推不出
    密码，而且这条路径不依赖那把密钥。**忘记即不可恢复** —— 回头路是用一把
    有效的 LB API Key 重新设置。

    存储是 overlay、env 是基线，所以写入成功后这个副本就不再认 env 里那份。
    **策略存储只在启动时加载**，因此多副本部署里其余副本在重启前仍认旧密码；
    改完请同步 Secret 再滚动重启。
    """
    _require_admin_access(request, x_api_key)
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": ("Panel password storage is not configured; set "
                        f"{PANEL_PASSWORD_ENV} instead.")}})
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    payload = payload if isinstance(payload, dict) else {}
    new = payload.get("new_password")
    if not isinstance(new, str) or not new:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "new_password_required", "message": "Provide a 'new_password' string."}})
    # 校验顺序：先证明身份，再看新密码是否合格，最后才写。长度判**字符数**。
    used = await _panel_password_proof(request, x_api_key, payload)
    if len(new) < PANEL_PASSWORD_MIN_LENGTH:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "panel_password_too_short",
            "message": (f"The panel password must be at least {PANEL_PASSWORD_MIN_LENGTH} "
                        "characters. Note that is characters, not bytes.")}})
    try:
        verifier = await asyncio.to_thread(_panel_password_seal, new)
        await key_policy_store.set_panel_password_verifier(verifier)
    except Exception as e:
        # 写失败则旧密码仍然有效，不假装成功。
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    logger.info("panel: password verifier updated (proof=%s); other sessions invalidated", used)
    _panel_sessions_except(request.cookies.get(PANEL_SESSION_COOKIE))
    return {"configured": True, "password_source": _panel_password_source(),
            "other_sessions_invalidated": True,
            "note": ("A verifier was stored; the password itself is not kept and cannot be "
                     "recovered. The stored password overrides the environment variable on "
                     "this replica only — the policy store is read at startup, so other "
                     "replicas keep accepting the environment password until they restart.")}


@app.delete("/admin/panel-password")
async def admin_clear_panel_password(request: Request,
                                     x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：清除存储的密码，回到 env 基线。

    与「重置渠道限制」同一个形状：overlay 只能被显式删除，删掉就回落基线。
    env 也没配时，这会让面板登录整体不可用 —— 那是正确结果，不是故障。
    """
    _require_admin_access(request, x_api_key)
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Panel password storage is not configured."}})
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    await _panel_password_proof(request, x_api_key, payload if isinstance(payload, dict) else {})
    try:
        await key_policy_store.clear_panel_password_verifier()
    except Exception as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    logger.info("panel: stored password verifier cleared; falling back to the environment")
    _panel_sessions_except(request.cookies.get(PANEL_SESSION_COOKIE))
    source = _panel_password_source()
    return {"configured": source != "none", "password_source": source,
            "other_sessions_invalidated": True,
            "note": ("Back to the environment baseline. If it is unset, panel login is now "
                     "unavailable — which is the intended outcome, not a failure.")}


def _policy_status_view() -> dict:
    if key_policy_store is None:
        return {"state": "disabled", "backend": "none", "tenants": 0,
                "last_loaded_at": None, "last_error_type": None,
                "unrestricted_when_unavailable": True}
    return key_policy_store.status()


@app.get("/admin/api-keys")
async def admin_api_keys(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：列出已激活密钥的**身份**与渠道限制。

    只返回掩码与 sha256 前缀，绝不返回密钥明文；短密钥连掩码都不给，因为
    露出 8/10 个字符等于交出大半个秘密。请求数与最后使用时间是**进程内**
    计数，Pod 重启归零，不代表密钥未被使用。
    """
    _require_admin_access(request, x_api_key)
    keys = []
    for key, tenant in sorted(API_KEY_TO_TENANT.items(), key=lambda item: item[1]):
        usage = TENANT_USAGE.get(tenant) or {}
        allowed = _allowed_providers(tenant)
        keys.append({
            "tenant": tenant,
            "masked": key_mask(key),
            "fingerprint": key_fingerprint(key),
            "providers": sorted(allowed),
            "restricted": allowed != ALL_PROVIDERS,
            "requests": usage.get("requests", 0),
            "last_used_at": usage.get("last_used_at"),
        })
    return {
        "keys": keys,
        "providers": list(PROVIDER_IDS),
        "provider_labels": dict(PROVIDER_LABELS),
        "policy": _policy_status_view(),
        "counters_are_process_local": True,
        "note": ("Masked identity and fingerprint only; plaintext keys are never returned. "
                 "Request counts are process-local and reset on restart."),
    }


@app.put("/admin/api-keys/{tenant}/providers")
async def admin_set_tenant_providers(tenant: str, request: Request,
                                     x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：设置某租户允许使用的后端 provider（allowlist）。

    allowlist 只做减法 —— 它不能让某 provider 服务它本来不支持的模型。
    """
    _require_admin_access(request, x_api_key)
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Provider policy storage is not configured."}})
    if tenant not in set(API_KEY_TO_TENANT.values()):
        raise HTTPException(status_code=404, detail={"error": {
            "message": f"Tenant '{tenant}' has no registered API key"}})
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail={"error": {"message": "Body must be JSON"}})
    try:
        providers = normalise_providers((payload or {}).get("providers"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_providers", "message": str(e)}})
    try:
        stored = await key_policy_store.set_providers(tenant, providers)
    except Exception as e:
        # 写失败时执行中的策略保持不变，不假装成功。
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    return {"tenant": tenant, "providers": list(stored), "policy": _policy_status_view()}


@app.delete("/admin/api-keys/{tenant}/providers")
async def admin_reset_tenant_providers(tenant: str, request: Request,
                                       x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：清除该租户的渠道限制，回到配置基线。

    PUT 要求至少一个 provider（允许空集等于把租户锁在门外），所以设过限制之后
    一直没有回到「不限制」的路径。这就是那个反向操作：它落在与降级规则同一个
    位置 —— config 声明了哪些 provider，就回到那些。

    已经没有限制时也返回 200：这是幂等的重置，不是「删除一条记录」。
    """
    _require_admin_access(request, x_api_key)
    if key_policy_store is None:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_store_unavailable",
            "message": "Provider policy storage is not configured."}})
    if tenant not in set(API_KEY_TO_TENANT.values()):
        raise HTTPException(status_code=404, detail={"error": {
            "message": f"Tenant '{tenant}' has no registered API key"}})
    try:
        await key_policy_store.clear_providers(tenant)
    except Exception as e:
        # 与 PUT 对称：写失败时执行中的限制保持不变，不假装已经重置。
        raise HTTPException(status_code=503, detail={"error": {
            "code": "policy_write_failed", "message": f"{type(e).__name__}"}})
    return {"tenant": tenant, "providers": sorted(_allowed_providers(tenant)),
            "restricted": False, "policy": _policy_status_view()}


@app.post("/admin/api-keys/reload")
async def admin_api_keys_reload(request: Request, x_api_key: Optional[str] = Header(None, alias="x-api-key")):
    """运维端点：从源（CONFIG_PATH）重读客户端密钥，无需重启 Pod。

    与 /admin/copilot/reload 同一个模型：**在源头轮换，再让网关重读**。网关
    不生成也不存储客户端密钥。

    只重读 auth 段，不重建 proxy —— 重建会影响在途请求，超出轮换需要。
    解析或校验失败时保留原有注册，绝不留下空 map。`${ENV}` 形式的值取自
    进程环境，文件更新不会改变它们，仍需滚动重启。
    """
    _require_admin_access(request, x_api_key)
    config_path = os.getenv("CONFIG_PATH", "config.yaml")
    try:
        raw = Path(config_path).read_text()
    except OSError as e:
        raise HTTPException(status_code=503, detail={"error": {
            "code": "config_source_unreadable", "message": f"{type(e).__name__}"}})
    try:
        document = yaml.safe_load(raw)
        if not isinstance(document, dict):
            raise ValueError("configuration root must be a mapping")
        auth_config = document.get("auth") or {}
        if not isinstance(auth_config, dict):
            raise ValueError("auth section must be a mapping")
        single = expand_env_vars(auth_config.get("api_key", "") or "")
        keys_dict = auth_config.get("api_keys")
        env_interpolated = any(
            isinstance(value, str) and "${" in value
            for value in [auth_config.get("api_key", "") or "", *((keys_dict or {}).values())])
        built = _build_api_key_map(single, keys_dict)
        if not built:
            raise ValueError("source declares no usable API key")
    except Exception as e:
        # 校验在替换之前，所以此处旧密钥仍然有效。
        raise HTTPException(status_code=400, detail={"error": {
            "code": "invalid_key_source", "message": str(e)}})

    before = sorted(set(API_KEY_TO_TENANT.values()))
    API_KEY_TO_TENANT.clear()
    API_KEY_TO_TENANT.update(built)
    after = sorted(set(API_KEY_TO_TENANT.values()))
    logger.info("[Auth] api keys re-read from source: %d key(s), tenants=%s", len(built), after)
    return {
        "reloaded": True,
        "source": config_path,
        "keys": len(built),
        "tenants": after,
        "tenants_added": sorted(set(after) - set(before)),
        "tenants_removed": sorted(set(before) - set(after)),
        "env_interpolated": env_interpolated,
        "note": ("Only the auth section was re-read; providers and pools are untouched. "
                 "Values written as ${ENV} come from the process environment, so a file "
                 "update alone does not change them — those still need a rolling restart."),
    }


@app.get("/stats")
async def stats():
    result = proxy.get_stats()
    # 渠道限制的降级要可见：未加载时不施加限制，这里如实报告而不是静默。
    result["provider_policy"] = _policy_status_view()
    # 端点级 per-model Est. Cost 仍反映本次会话内的负载分布
    for ep in result.get("endpoints", []):
        for model_name, mstats in (ep.get("model_stats") or {}).items():
            cost = calculate_cost(model_name, mstats["input_tokens"], mstats["output_tokens"],
                                  mstats.get("cache_creation_tokens", 0), mstats.get("cache_read_tokens", 0))
            if cost is not None:
                mstats["estimated_cost_usd"] = cost
    # KPI Est. Cost 和 Anthropic Models 表格统一以当天（per-model）累计为准
    # 仅保留 Anthropic/Databricks 模型；Copilot/OpenAI 模型由各自 tab 展示
    today_models = {}
    total_cost = 0.0
    for model_name, mstats in (proxy.today_model_stats or {}).items():
        if not _is_anthropic_model(model_name):
            continue
        entry = dict(mstats)
        cost = calculate_cost(model_name, mstats["input_tokens"], mstats["output_tokens"],
                              mstats.get("cache_creation_tokens", 0), mstats.get("cache_read_tokens", 0))
        if cost is not None:
            entry["estimated_cost_usd"] = cost
            total_cost += cost
        today_models[model_name] = entry
    result["today_model_stats"] = today_models
    result["today_date"] = proxy.today_date
    result["global"]["estimated_total_cost_usd"] = round(total_cost, 4)
    if azure_proxy:
        azure_stats = azure_proxy.get_stats()
        for ep in azure_stats.get("endpoints", []):
            for model_name, mstats in (ep.get("model_stats") or {}).items():
                cost = calculate_cost(model_name, mstats["input_tokens"], mstats["output_tokens"],
                                      mstats.get("cache_creation_tokens", 0), mstats.get("cache_read_tokens", 0))
                if cost is not None:
                    mstats["estimated_cost_usd"] = cost
        result["azure_openai"] = azure_stats
    if copilot_proxy:
        result["github_copilot"] = copilot_proxy.get_stats()
    foundry = getattr(proxy, "foundry", None)
    if foundry is not None:
        # 刻意不走 calculate_cost：MODEL_PRICING 按模型名**子串**匹配，Foundry 的
        # `claude-opus-5-5` 会命中 `opus-5-5` 从而被套上 Anthropic 公开 per-token 价。
        # Foundry 按 Azure Marketplace 的 CCU 计量，是另一个单位 —— 自信的错数字比
        # 空白更糟，而 0 会在面板里汇总成「免费」。pricing 显式说明这是未知而非遗漏。
        result["azure_anthropic"] = {
            **foundry.get_stats(),
            "pricing": {"status": "unknown", "basis": "ccu_not_per_token"},
        }
    return result


@app.get("/stats/history")
async def stats_history(days: int = 7):
    if not usage_store:
        return {"error": "Usage data persistence is not configured"}
    end = date.today()
    start = end - timedelta(days=days - 1)
    history = []
    current = start
    while current <= end:
        day_data = await usage_store.get_day_data(current)
        history.append(day_data or {"date": current.isoformat(), "models": {}, "totals": {}})
        current += timedelta(days=1)
    # No awaits while pricing the response: one catalog version covers all days.
    # New dictionaries also prevent response prices leaking into JSON's cache.
    priced_history = []
    for day in history:
        models = {name: historical_model_cost(name, values) for name, values in day.get('models', {}).items()}
        priced_history.append({**day, 'models': models, **historical_cost_summary(models)})
    return {"history": priced_history, "days": days,
            "pricing": {"basis": "current_reference_rates_not_historical_invoice",
                        "copilot": copilot_pricing_metadata(), "unknown_tiers": "bounded_range"}}


@app.delete("/stats/history")
async def delete_history(
    request: Request,
    keep_days: int = 30,
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
):
    # Auth: 删除持久化用量数据，防止误操作 / 未授权破坏
    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    if not usage_store:
        return {"error": "Usage data persistence is not configured"}
    deleted = await usage_store.cleanup(keep_days)
    return {"deleted": deleted, "keep_days": keep_days}


@app.post("/reset")
async def reset(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
):
    # Auth: 清空内存 stats（circuit / counters）——运维操作，不给匿名调用
    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    for ep in proxy.load_balancer.endpoints:
        proxy.load_balancer.reset_circuit(ep)
        ep.total_errors = 0
        ep.total_input_tokens = 0
        ep.total_output_tokens = 0
        ep.total_cache_creation_tokens = 0
        ep.total_cache_read_tokens = 0
        ep.total_response_time = 0.0
        ep.successful_requests = 0
        ep.model_stats = {}
    proxy.global_stats = GlobalStats()
    proxy.today_model_stats = {}
    proxy.today_date = date.today().isoformat()
    if azure_proxy:
        for ep in azure_proxy.load_balancer.endpoints:
            azure_proxy.load_balancer.reset_circuit(ep)
            ep.total_errors = 0
            ep.total_input_tokens = 0
            ep.total_output_tokens = 0
            ep.total_cache_creation_tokens = 0
            ep.total_cache_read_tokens = 0
            ep.total_response_time = 0.0
            ep.successful_requests = 0
            ep.model_stats = {}
        azure_proxy.global_stats = GlobalStats()
    if usage_store:
        await usage_store._flush()
    return {"status": "reset", "note": "In-memory stats reset. Persisted usage data preserved."}


@app.get("/version")
async def version():
    """Read-only public release identity for the Dashboard; never checks GitHub at runtime."""
    return JSONResponse(release_identity(), headers={"Cache-Control": "no-store"})


@app.get("/config/effective")
async def config_effective(
    request: Request,
    x_api_key: Optional[str] = Header(None, alias="x-api-key"),
):
    """P2.3: Return the effective LB settings loaded from env at process start.
    Auth-gated (any valid api_key/tenant) to avoid leaking internal defaults."""
    actual_key = _extract_api_key(request, x_api_key)
    if not _verify_lb_api_key(actual_key):
        raise HTTPException(status_code=401, detail={"error": {"message": "Invalid API key"}})
    return {
        "settings": LB_SETTINGS.as_dict(),
        "build_identity": runtime_identity(),
        "note": "Values are read once at process startup; rolling restart required to pick up env changes.",
    }


@app.get("/stats/dashboard", response_class=HTMLResponse)
async def dashboard():
    # P3.4: 加 CSP + 其他安全头。CSP 允许 fonts.googleapis.com / cdn.jsdelivr.net
    # / self-inline（dashboard 内嵌 style + script）。'unsafe-inline' 保留是因为
    # 页面里有 inline <style> 与 <script>——若日后换用 nonce/hash 可以收紧。
    csp = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src https://fonts.gstatic.com data:; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )
    return HTMLResponse(
        content=DASHBOARD_HTML,
        headers={
            "Content-Security-Policy": csp,
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        },
    )


_DASHBOARD_HTML_PATH = Path(__file__).parent / "dashboard.html"
def _load_dashboard_html() -> str:
    """P2.1: dashboard body 抽到 dashboard.html（1286 行 / 58KB），
    避免 main.py 单文件超过 8500 行。文件缺失时降级到最小占位页。"""
    try:
        return _DASHBOARD_HTML_PATH.read_text(encoding="utf-8")
    except OSError:
        return "<!DOCTYPE html><html><body><h1>Dashboard unavailable</h1><p>dashboard.html not found next to main.py</p></body></html>"


DASHBOARD_HTML = _load_dashboard_html()


async def _copilot_device_flow_login(endpoint_name: str) -> str:
    """GitHub Device Flow：终端引导用户在浏览器授权，返回 long-lived OAuth token。

    复刻 copilot-lb/src/token-manager.ts 的实现，使用 VS Code Copilot 公开 client_id。
    """
    async with httpx.AsyncClient(timeout=15.0) as client:
        # Step 1: device code
        start = await client.post(
            COPILOT_DEVICE_CODE_URL,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": COPILOT_HEADERS["User-Agent"],
            },
            json={"client_id": COPILOT_CLIENT_ID, "scope": "read:user"},
        )
        if start.status_code != 200:
            raise RuntimeError(f"device code request failed: {start.status_code} {start.text}")
        s = start.json()
        device_code = s["device_code"]
        user_code = s["user_code"]
        verification_uri = s["verification_uri"]
        expires_in = int(s.get("expires_in", 600))
        interval = max(int(s.get("interval", 5)), 1)

        print()
        print(f"[auth] 1) Open: {verification_uri}")
        print(f"[auth] 2) Enter code: {user_code}")
        print(f"[auth] Waiting for authorization (expires in {expires_in}s)...")
        print()

        # Step 2: poll
        deadline = time.time() + expires_in
        while time.time() < deadline:
            await asyncio.sleep(interval)
            poll = await client.post(
                COPILOT_ACCESS_TOKEN_URL,
                headers={
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "User-Agent": COPILOT_HEADERS["User-Agent"],
                },
                json={
                    "client_id": COPILOT_CLIENT_ID,
                    "device_code": device_code,
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
            )
            data = poll.json()
            if data.get("access_token"):
                token = data["access_token"]
                path = save_copilot_auth(endpoint_name, token)
                print(f"[auth] Token saved to {path} (mode 0600)")
                return token
            err = data.get("error")
            if err == "authorization_pending":
                continue
            if err == "slow_down":
                interval += 5
                continue
            if err:
                raise RuntimeError(f"device flow failed: {data.get('error_description') or err}")

        raise RuntimeError("device flow timed out before authorization")


def _maybe_run_cli() -> bool:
    """处理 --copilot-login / --copilot-logout / --copilot-test 子命令。
    返回 True 表示已处理 CLI 命令并应当退出（不要继续启动 server）。
    """
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--copilot-login", action="store_true")
    parser.add_argument("--copilot-logout", action="store_true")
    parser.add_argument("--endpoint", default="default")
    args, _unknown = parser.parse_known_args()

    if args.copilot_login:
        try:
            asyncio.run(_copilot_device_flow_login(args.endpoint))
            print(f"\n[auth] Login complete for endpoint '{args.endpoint}'.")
            print("[auth] You can now reference it from config.yaml: ")
            print(f"  github_copilot:\n    endpoints:\n      - name: {args.endpoint}")
            print("        # github_token: 留空即从缓存读取\n")
        except Exception as e:
            print(f"[auth] Login failed: {e}")
            sys.exit(1)
        return True

    if args.copilot_logout:
        path = _copilot_local_auth_path(args.endpoint)
        if path.exists():
            try:
                path.unlink()
                print(f"[auth] Removed saved token: {path}")
            except Exception as e:
                print(f"[auth] Failed to remove {path}: {e}")
                sys.exit(1)
        else:
            print(f"[auth] No saved token at {path}")
        return True

    return False


if __name__ == "__main__":
    if _maybe_run_cli():
        sys.exit(0)

    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        timeout_keep_alive=600,
        timeout_graceful_shutdown=30,
    )
