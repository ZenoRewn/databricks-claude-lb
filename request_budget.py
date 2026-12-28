"""Monotonic inference budgets with protocol-correct timeout results. Author: Zeno Ren."""
import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
import json
import math
import os
import time

import httpx
from request_timing import CURRENT as CURRENT_TIMING

TOTAL_TIMEOUT = float(os.getenv('INFERENCE_TOTAL_TIMEOUT_SECONDS', '1800'))
STARTUP_TIMEOUT = float(os.getenv('UPSTREAM_STARTUP_TIMEOUT_SECONDS', '180'))
if not all(math.isfinite(v) and v > 0 for v in (TOTAL_TIMEOUT, STARTUP_TIMEOUT)):
    raise ValueError('Inference and upstream startup deadlines must be finite positive seconds')

CURRENT_DEADLINE = ContextVar('inference_deadline', default=None)
HEADER_TIMER = ContextVar('upstream_header_timer', default=None)
ROUTES = {'/v1/messages':'messages', '/v1/responses':'responses', '/v1/chat/completions':'chat',
          '/v1/decision':'decision', '/v1/images/generations':'images', '/v1/images/edits':'images'}


def parse_startup_overrides(value):
    if not isinstance(value, list) or len(value) > 32:
        raise ValueError('Startup overrides must be a list with at most 32 exact routes')
    result = {}
    for rule in value:
        if not isinstance(rule, dict) or set(rule) != {'provider', 'api_type', 'model', 'seconds'}:
            raise ValueError('Each startup override requires provider, api_type, model and seconds')
        provider, api, model, seconds = (rule[k] for k in ('provider', 'api_type', 'model', 'seconds'))
        if (provider not in ('databricks', 'azure_openai', 'copilot') or api not in ROUTES.values()
                or not isinstance(model, str) or not model or len(model) > 128 or '*' in model
                or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError('Invalid exact route startup budget')
        key = (provider, api, model)
        if key in result:
            raise ValueError('Duplicate startup budget route')
        result[key] = float(seconds)
    return result


_raw_overrides = os.getenv('LB_STARTUP_BUDGET_OVERRIDES', '[]')
if len(_raw_overrides) > 16384:
    raise ValueError('Startup overrides exceed configuration size limit')
STARTUP_OVERRIDES = parse_startup_overrides(json.loads(_raw_overrides))


def startup_seconds(provider, api_type, model):
    return STARTUP_OVERRIDES.get((provider, api_type, model), STARTUP_TIMEOUT)


# A retry with less than this much budget left cannot plausibly finish, so
# starting it only buys tail latency, upstream load and replay exposure.
MIN_RETRY_SECONDS = float(os.getenv('UPSTREAM_MIN_RETRY_SECONDS', '5'))
if not math.isfinite(MIN_RETRY_SECONDS) or MIN_RETRY_SECONDS <= 0:
    raise ValueError('UPSTREAM_MIN_RETRY_SECONDS must be finite and positive')
# Clamping to exactly zero would make asyncio.timeout fire before the call is
# even issued, converting a deadline into a different failure mode. Expiry is
# the middleware's job; this floor keeps the per-attempt timer meaningful.
_BUDGET_FLOOR_SECONDS = 0.05


def effective_startup_seconds(provider, api_type, model):
    """The fixed per-attempt budget, capped by what the request has left.

    A retry inherits the remaining deadline rather than a fresh full budget.
    Otherwise three replay-safe retries can each wait the whole startup budget,
    long after the caller stopped waiting — which is what the 2026-10-16 GHCP
    review asked for under "重试只使用剩余预算".

    Returns (seconds, source) so the log can say whether the deadline actually
    bound the attempt; `remaining_seconds()` used to be logged and never used.
    """
    budget = startup_seconds(provider, api_type, model)
    remaining = remaining_seconds()
    if remaining is None or remaining >= budget:
        return budget, 'fixed'
    return max(_BUDGET_FLOOR_SECONDS, remaining), 'clamped_by_remaining'


def retry_within_budget():
    """Is there enough budget left for another attempt to be worth starting?

    No deadline means this route is not under the budget middleware; absence is
    not "no time left", so it never blocks a retry.
    """
    remaining = remaining_seconds()
    return remaining is None or remaining >= MIN_RETRY_SECONDS


class UpstreamStartupTimeout(httpx.ReadTimeout):
    """Headers did not arrive in budget; execution is unknown, never replay-safe."""


def remaining_seconds():
    deadline = CURRENT_DEADLINE.get()
    return max(0, deadline-time.monotonic()) if deadline is not None else None


def headers_received():
    timeline = CURRENT_TIMING.get()
    if timeline is not None:
        timeline.headers_received()
    timer = HEADER_TIMER.get()
    if timer is not None and not timer.expired():
        timer.reschedule(None)


@asynccontextmanager
async def startup_budget(seconds=None):
    timer = asyncio.timeout(STARTUP_TIMEOUT if seconds is None else seconds)
    token = HEADER_TIMER.set(timer)
    try:
        async with timer:
            yield
    except TimeoutError as exc:
        if timer.expired():
            raise UpstreamStartupTimeout('Upstream headers did not arrive within startup budget; execution may have occurred. Not replayed.') from exc
        raise
    finally:
        HEADER_TIMER.reset(token)


class RequestBudgetMiddleware:
    def __init__(self, app, *, error_frame_factory, timeout=None):
        self.app = app
        self.timeout = TOTAL_TIMEOUT if timeout is None else timeout
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('Request timeout must be finite and positive')
        self.error_frame_factory = error_frame_factory

    async def __call__(self, scope, receive, send):
        api = ROUTES.get(scope.get('path'))
        if scope['type'] != 'http' or scope.get('method') != 'POST' or api is None:
            return await self.app(scope,receive,send)
        attempted_start = False
        headers_sent = False
        body_complete = False
        is_sse = False

        async def observed_send(message):
            nonlocal attempted_start, headers_sent, body_complete, is_sse
            if message['type'] == 'http.response.start':
                attempted_start = True
                is_sse = dict(message.get('headers',[])).get(b'content-type',b'').lower().startswith(b'text/event-stream')
            await send(message)
            if message['type'] == 'http.response.start':
                headers_sent = True
            elif message['type'] == 'http.response.body' and not message.get('more_body',False):
                body_complete = True

        token = CURRENT_DEADLINE.set(time.monotonic()+self.timeout)
        timeline = CURRENT_TIMING.get()
        deadline_observer = None
        if timeline is not None:
            timeline.total_budget = self.timeout
            loop = asyncio.get_running_loop()
            deadline_observer = loop.call_at(loop.time() + self.timeout, timeline.capture_deadline)
        timer = asyncio.timeout(self.timeout)
        try:
            async with timer:
                await self.app(scope,receive,observed_send)
        except TimeoutError:
            if not timer.expired():
                raise
            # A completed response must not receive another terminal during cleanup.
            if body_complete:
                return
            scope.setdefault('state',{})['lb_deadline_exceeded'] = True
            code = 'request_deadline_exceeded'
            message = 'Inference deadline exceeded; upstream execution may have occurred. Not replayed.'
            # Once response-start is attempted, never emit a second status line or
            # append SSE to a partial JSON response. Let the server close that case.
            if attempted_start and (not headers_sent or not is_sse):
                raise
            async with asyncio.timeout(1):
                if headers_sent:
                    await send({'type':'http.response.body',
                                'body':self.error_frame_factory(api,code,message), 'more_body':False})
                else:
                    body = json.dumps({'error':{'code':code,'message':message,
                                               'execution_certainty':'unknown','retryable':False}}).encode()
                    await send({'type':'http.response.start','status':504,
                                'headers':[(b'content-type',b'application/json'),(b'content-length',str(len(body)).encode())]})
                    await send({'type':'http.response.body','body':body,'more_body':False})
        finally:
            if deadline_observer is not None:
                deadline_observer.cancel()
            CURRENT_DEADLINE.reset(token)
