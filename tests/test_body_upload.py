"""Slow uploads and compressed request bodies. Author: Zeno Ren.

2026-12-12: Codex on a ~50 KB/s uplink sent 8–15 MB /v1/responses bodies;
14 died at the 300 s total body budget while bytes were still arriving.
"""
import asyncio
import unittest
from unittest.mock import patch

import zstandard
from starlette.requests import Request

import main


def make_request(chunks, delays=None, headers=()):
    read = []

    async def receive():
        n = len(read); read.append(n)
        if delays:
            await asyncio.sleep(delays[n])
        return {'type': 'http.request', 'body': chunks[n], 'more_body': n < len(chunks) - 1}
    hdrs = [(k.encode(), v.encode()) for k, v in headers]
    return Request({'type': 'http', 'method': 'POST', 'path': '/v1/responses', 'headers': hdrs}, receive)


class IdleTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_progressing_upload_outlives_idle_window(self):
        req = make_request([b'a'] * 6, delays=[.03] * 6)
        with patch.object(main, 'REQUEST_BODY_IDLE_SECONDS', .05), patch.object(main, 'REQUEST_BODY_TIMEOUT_SECONDS', 5):
            self.assertEqual(await main._read_bounded_request_body(req), b'aaaaaa')

    async def test_stalled_upload_is_408(self):
        req = make_request([b'a', b'b'], delays=[0, 1])
        with patch.object(main, 'REQUEST_BODY_IDLE_SECONDS', .05), patch.object(main, 'REQUEST_BODY_TIMEOUT_SECONDS', 5):
            with self.assertRaises(main.HTTPException) as caught:
                await main._read_bounded_request_body(req)
        self.assertEqual(caught.exception.status_code, 408)

    async def test_total_cap_still_applies(self):
        req = make_request([b'a'] * 20, delays=[.02] * 20)
        with patch.object(main, 'REQUEST_BODY_IDLE_SECONDS', 1), patch.object(main, 'REQUEST_BODY_TIMEOUT_SECONDS', .1):
            with self.assertRaises(main.HTTPException) as caught:
                await main._read_bounded_request_body(req)
        self.assertEqual(caught.exception.status_code, 408)


class ZstdBodyTests(unittest.IsolatedAsyncioTestCase):
    async def test_zstd_body_is_decoded_and_cached(self):
        raw = b'{"model":"gpt-6.3-astra","input":"' + b'x' * 5000 + b'"}'
        comp = zstandard.ZstdCompressor().compress(raw)
        req = make_request([comp[:100], comp[100:]], headers=[('content-encoding', 'zstd')])
        self.assertEqual(await main._read_bounded_request_body(req), raw)
        self.assertEqual(await req.body(), raw)

    async def test_decompressed_size_is_bounded(self):
        comp = zstandard.ZstdCompressor().compress(b'0' * 10000)
        req = make_request([comp], headers=[('content-encoding', 'zstd')])
        with patch.object(main, 'MAX_RAW_REQUEST_SIZE', 1000):
            with self.assertRaises(main.HTTPException) as caught:
                await main._read_bounded_request_body(req)
        self.assertEqual(caught.exception.status_code, 413)

    async def test_corrupt_zstd_is_400(self):
        req = make_request([b'not zstd'], headers=[('content-encoding', 'zstd')])
        with self.assertRaises(main.HTTPException) as caught:
            await main._read_bounded_request_body(req)
        self.assertEqual(caught.exception.status_code, 400)

    async def test_unknown_encoding_is_415(self):
        req = make_request([b'x'], headers=[('content-encoding', 'br')])
        with self.assertRaises(main.HTTPException) as caught:
            await main._read_bounded_request_body(req)
        self.assertEqual(caught.exception.status_code, 415)

    async def test_identity_unchanged(self):
        req = make_request([b'{}'], headers=[('content-encoding', 'identity')])
        self.assertEqual(await main._read_bounded_request_body(req), b'{}')


if __name__ == '__main__':
    unittest.main()
