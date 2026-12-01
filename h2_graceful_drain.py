"""Honour RFC 7540 §6.8 graceful GOAWAY on the client side. Author: Zeno Ren.

A GOAWAY with NO_ERROR means «open no new streams; streams up to
last_stream_id will still be processed». h2 4.4.1 instead moves the whole
connection to CLOSED (refusing even the remaining DATA of an accepted
request), and httpcore 1.0.9 raises RemoteProtocolError on every stream once
it has seen any GOAWAY. 2026-12-01 production lost a Codex request that way:
`http2_goaway`, code 0, `last_stream_id=2147483647` (the first half of the
two-step shutdown), 0.26s after send — the upstream promised to finish it.

What this module changes, for **client-side** connections and **NO_ERROR**
only (every other code keeps the abort-everything behaviour):

* h2 keeps the connection open and emits `GracefulGoAway` instead of moving
  to CLOSED, so in-flight streams can still send their body and read their
  response.
* httpcore stops assigning new streams to the connection (`_used_all_stream_ids`,
  the same lever `main._retire_h2_connection` uses), lets streams ≤
  last_stream_id finish, and closes the connection once they have.
* A stream above last_stream_id gets httpcore's own `ConnectionNotAvailable`,
  which the pool re-routes to a fresh connection — §6.8 guarantees the
  server never processed it. That is the library's existing semantics, not a
  new replay rule.
* If the socket dies mid-drain, the error is raised with the GOAWAY event as
  its argument, so `transport_details` still classifies it as a graceful
  shutdown (kept out of the circuit breaker, **not** replay-safe).

Private internals of both libraries are replaced. `tests/test_h2_graceful_goaway.py`
pins the source fingerprints the patch was written against, so an upgrade
fails there instead of silently changing behaviour in production.
"""
import hashlib
import inspect
import logging
import threading

logger = logging.getLogger(__name__)

EXPECTED_FINGERPRINTS = {
    'h2.H2Connection._receive_goaway_frame': 'adb9adfae94088c4',
    'httpcore.AsyncHTTP2Connection._read_incoming_data': '09d5a074526d4702',
    'httpcore.AsyncHTTP2Connection._receive_events': '5bffe75c8a591f1d',
    'httpcore.AsyncHTTP2Connection._response_closed': '2364b8819667e703',
}

ORIGINALS = {}
_STATS = {'graceful_goaway_total': 0, 'drained_streams_total': 0,
          'rerouted_streams_total': 0, 'drain_interrupted_total': 0}
_LOCK = threading.Lock()


def source_fingerprint(function):
    return hashlib.sha256(inspect.getsource(function).encode()).hexdigest()[:16]


def stats():
    with _LOCK:
        return dict(_STATS)


def _count(key):
    with _LOCK:
        _STATS[key] += 1


class GracefulGoAway:
    """Deliberately *not* a ConnectionTerminated: httpcore would treat that as fatal."""

    def __init__(self, terminated):
        self.terminated = terminated


def install():
    """Idempotent. Returns False (and patches nothing) if either library is absent."""
    if ORIGINALS:
        return True
    try:
        import h2.connection
        import h2.events
        from h2.errors import ErrorCodes
        import httpcore
        from httpcore._async.http2 import AsyncHTTP2Connection
    except ImportError:
        return False

    original_goaway = h2.connection.H2Connection._receive_goaway_frame
    original_read = AsyncHTTP2Connection._read_incoming_data
    original_receive = AsyncHTTP2Connection._receive_events
    original_closed = AsyncHTTP2Connection._response_closed

    def _receive_goaway_frame(self, frame):
        if not self.config.client_side or frame.error_code != ErrorCodes.NO_ERROR:
            return original_goaway(self, frame)
        # Same event the original builds, minus the CLOSED transition and the
        # outbound-buffer flush that would drop an accepted stream's body.
        event = h2.events.ConnectionTerminated()
        event.error_code = ErrorCodes.NO_ERROR
        event.last_stream_id = frame.last_stream_id
        event.additional_data = frame.additional_data or None
        return [], [GracefulGoAway(event)]

    async def _read_incoming_data(self, request):
        try:
            events = await original_read(self, request)
        except Exception as exc:
            draining = getattr(self, '_lb_drain', None)
            if draining is None or isinstance(exc, httpcore.RemoteProtocolError) and exc.args and exc.args[0] is draining:
                raise
            _count('drain_interrupted_total')
            typed = httpcore.RemoteProtocolError(draining)
            typed.__cause__ = exc
            self._read_exception = typed
            raise typed from exc
        kept = []
        for event in events:
            if isinstance(event, GracefulGoAway):
                if getattr(self, '_lb_drain', None) is None:
                    _count('graceful_goaway_total')
                    logger.info('h2 graceful GOAWAY: draining connection', extra={
                        'kind': 'h2_graceful_goaway',
                        'http2_last_stream_id': event.terminated.last_stream_id,
                        'in_flight_streams': len(self._events)})
                self._lb_drain = event.terminated
                self._used_all_stream_ids = True
            else:
                kept.append(event)
        return kept

    async def _receive_events(self, request, stream_id=None):
        draining = getattr(self, '_lb_drain', None)
        if draining is not None and stream_id and stream_id > draining.last_stream_id:
            _count('rerouted_streams_total')
            self._request_count -= 1
            raise httpcore.ConnectionNotAvailable()
        return await original_receive(self, request, stream_id)

    async def _response_closed(self, stream_id):
        draining = getattr(self, '_lb_drain', None)
        if draining is not None and stream_id <= draining.last_stream_id and self._read_exception is None:
            _count('drained_streams_total')
        await original_closed(self, stream_id)
        if draining is not None and not self._events and not self.is_closed():
            try:
                await self.aclose()
            except Exception:  # noqa: BLE001 - peer may already have closed the socket
                pass

    ORIGINALS.update({
        'h2.H2Connection._receive_goaway_frame': original_goaway,
        'httpcore.AsyncHTTP2Connection._read_incoming_data': original_read,
        'httpcore.AsyncHTTP2Connection._receive_events': original_receive,
        'httpcore.AsyncHTTP2Connection._response_closed': original_closed,
    })
    h2.connection.H2Connection._receive_goaway_frame = _receive_goaway_frame
    # h2 dispatches through a per-instance table built in __init__ from bound
    # methods, so the class attribute alone is not enough for new connections.
    original_init = h2.connection.H2Connection.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        from hyperframe.frame import GoAwayFrame
        self._frame_dispatch_table[GoAwayFrame] = self._receive_goaway_frame

    ORIGINALS['h2.H2Connection.__init__'] = original_init
    h2.connection.H2Connection.__init__ = __init__
    AsyncHTTP2Connection._read_incoming_data = _read_incoming_data
    AsyncHTTP2Connection._receive_events = _receive_events
    AsyncHTTP2Connection._response_closed = _response_closed
    return True
