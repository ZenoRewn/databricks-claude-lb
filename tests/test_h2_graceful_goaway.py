"""A graceful GOAWAY must drain in-flight streams, not abort them. Author: Zeno Ren.

2026-12-01, production, Codex → `gpt-6.2-sol` on Copilot account ZenoRewn:

    protocol_error_kind=http2_goaway http2_error_code=0
    http2_last_stream_id=2147483647 upstream_headers_received=false elapsed=0.263s

That GOAWAY is the first half of RFC 7540 §6.8's two-step shutdown: «stop
opening streams; everything already open will still be processed». h2 4.4.1
moves its whole connection state machine to CLOSED on any GOAWAY (so even the
remaining request DATA of an accepted stream is refused), and httpcore 1.0.9
raises on every stream once it has seen one. The upstream promised to finish
the request; the client threw it away and reported «execution may have
occurred» — which is true, and is exactly why the gateway could not replay it.

The fix is to honour the protocol, not to relax the no-replay invariant:
NO_ERROR GOAWAY only stops new streams; streams ≤ last_stream_id keep running;
streams above it get httpcore's own ConnectionNotAvailable, which re-routes
them to a fresh connection (§6.8: those were provably never processed). Any
other error code keeps the old abort-everything behaviour.
"""
import asyncio
import inspect
import unittest

import hpack
import httpcore
from hyperframe.frame import (DataFrame, GoAwayFrame, HeadersFrame, RstStreamFrame,
                              SettingsFrame, WindowUpdateFrame)

import h2_graceful_drain
import safe_diagnostics

ALL_STREAMS = 2**31 - 1


def goaway(last_stream_id=ALL_STREAMS, code=0):
    frame = GoAwayFrame(0)
    frame.last_stream_id, frame.error_code = last_stream_id, code
    return frame.serialize()


def response(stream_id=1, body=b'done'):
    headers = HeadersFrame(stream_id)
    headers.data = hpack.Encoder().encode([(':status', '200')])
    headers.flags.add('END_HEADERS')
    data = DataFrame(stream_id)
    data.data = body
    data.flags.add('END_STREAM')
    return headers.serialize() + data.serialize()


def window(stream_id, increment=1 << 20):
    frame = WindowUpdateFrame(stream_id)
    frame.window_increment = increment
    return frame.serialize()


async def post(server_frames, body=b'x' * 100):
    backend = httpcore.AsyncMockBackend(server_frames, http2=True)
    async with httpcore.AsyncConnectionPool(network_backend=backend, http2=True) as pool:
        result = await pool.request('POST', 'https://upstream.test/', content=body)
        return result, pool


class GracefulDrainTests(unittest.TestCase):
    def setUp(self):
        h2_graceful_drain.install()

    def test_an_in_flight_stream_completes_after_a_graceful_goaway(self):
        result, _ = asyncio.run(post([SettingsFrame(0).serialize(), goaway(), response()]))
        self.assertEqual((result.status, result.content), (200, b'done'))

    def test_the_request_body_keeps_flowing_after_a_graceful_goaway(self):
        """The production request was 1 MB and failed 0.26s after send started:
        the GOAWAY most likely arrived while its body was still being written."""
        frames = [SettingsFrame(0).serialize(), goaway(), window(0) + window(1), response()]
        result, _ = asyncio.run(post(frames, body=b'x' * 200_000))
        self.assertEqual(result.status, 200)

    def test_the_final_goaway_naming_this_stream_still_lets_it_finish(self):
        frames = [SettingsFrame(0).serialize(), goaway(), goaway(last_stream_id=1), response()]
        result, _ = asyncio.run(post(frames))
        self.assertEqual(result.content, b'done')

    def test_an_error_goaway_still_aborts(self):
        with self.assertRaises(httpcore.RemoteProtocolError):
            asyncio.run(post([SettingsFrame(0).serialize(), goaway(code=2), response()]))

    def test_a_disconnect_during_the_drain_is_still_classified_as_the_graceful_goaway(self):
        """Breaker accounting depends on it: `_graceful_shutdown_failure` keeps
        NO_ERROR GOAWAYs out of the circuit, and it can only see typed h2 evidence."""
        with self.assertRaises(httpcore.RemoteProtocolError) as caught:
            asyncio.run(post([SettingsFrame(0).serialize(), goaway()]))
        details = safe_diagnostics.transport_details(caught.exception)
        self.assertEqual((details['protocol_error_kind'], details.get('http2_error_code')),
                         ('http2_goaway', 0))

    def test_a_stream_reset_during_the_drain_is_still_reported(self):
        rst = RstStreamFrame(1)
        rst.error_code = 8
        with self.assertRaises(httpcore.RemoteProtocolError):
            asyncio.run(post([SettingsFrame(0).serialize(), goaway(), rst.serialize()]))

    def test_a_draining_connection_takes_no_new_streams(self):
        async def scenario():
            backend = httpcore.AsyncMockBackend([SettingsFrame(0).serialize(), goaway(), response()], http2=True)
            async with httpcore.AsyncConnectionPool(network_backend=backend, http2=True) as pool:
                async with pool.stream('POST', 'https://upstream.test/', content=b'x') as result:
                    connection = pool.connections[0]._connection
                    available = connection.is_available()
                    await result.aread()
                return available
        self.assertFalse(asyncio.run(scenario()))

    def test_a_stream_beyond_last_stream_id_is_rerouted_to_a_fresh_connection(self):
        """§6.8: streams above last_stream_id were never processed, so httpcore's own
        ConnectionNotAvailable re-route is safe. First connection: final GOAWAY with
        last=0 (stream 1 not accepted). Second connection: a normal response."""
        class ScriptedBackend(httpcore.AsyncMockBackend):
            def __init__(self, scripts):
                super().__init__([], http2=True)
                self.scripts = scripts

            async def connect_tcp(self, *args, **kwargs):
                return httpcore.AsyncMockStream(list(self.scripts.pop(0)), http2=True)

        before = h2_graceful_drain.stats()['rerouted_streams_total']
        async def scenario():
            backend = ScriptedBackend([[SettingsFrame(0).serialize(), goaway(last_stream_id=0)],
                                       [SettingsFrame(0).serialize(), response()]])
            async with httpcore.AsyncConnectionPool(network_backend=backend, http2=True) as pool:
                return await pool.request('POST', 'https://upstream.test/', content=b'x')
        result = asyncio.wait_for(scenario(), 5)
        self.assertEqual(asyncio.run(result).content, b'done')
        self.assertEqual(h2_graceful_drain.stats()['rerouted_streams_total'] - before, 1)

    def test_the_counters_record_what_happened(self):
        before = h2_graceful_drain.stats()
        asyncio.run(post([SettingsFrame(0).serialize(), goaway(), response()]))
        after = h2_graceful_drain.stats()
        self.assertEqual(after['graceful_goaway_total'] - before['graceful_goaway_total'], 1)
        self.assertEqual(after['drained_streams_total'] - before['drained_streams_total'], 1)

    def test_install_is_idempotent(self):
        h2_graceful_drain.install()
        h2_graceful_drain.install()
        result, _ = asyncio.run(post([SettingsFrame(0).serialize(), goaway(), response()]))
        self.assertEqual(result.status, 200)


class LibraryContractTests(unittest.TestCase):
    """The patch replaces one httpcore method and one h2 frame handler per
    connection. Both are private. A library upgrade that changes either must
    fail here, so someone re-reads the new code instead of shipping a patch
    written against code that no longer exists."""

    def test_every_replaced_function_is_the_one_the_patch_was_written_against(self):
        h2_graceful_drain.install()
        for name, expected in h2_graceful_drain.EXPECTED_FINGERPRINTS.items():
            with self.subTest(name=name):
                self.assertEqual(h2_graceful_drain.source_fingerprint(h2_graceful_drain.ORIGINALS[name]), expected)

    def test_h2_dispatches_goaway_through_a_per_instance_table(self):
        import h2.connection
        self.assertIn('_frame_dispatch_table', inspect.getsource(h2_graceful_drain.ORIGINALS['h2.H2Connection.__init__']))

    def test_httpcore_still_reroutes_streams_beyond_last_stream_id(self):
        h2_graceful_drain.install()
        source = inspect.getsource(h2_graceful_drain.ORIGINALS['httpcore.AsyncHTTP2Connection._receive_events'])
        self.assertIn('ConnectionNotAvailable', source)


if __name__ == '__main__':
    unittest.main()
