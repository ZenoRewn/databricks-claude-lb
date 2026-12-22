"""Databricks endpoints authenticated by Entra (workload identity). Author: Zeno Ren.

2026-12-22: all nine ADB workspace PATs answered 403 «Invalid access token» at
once, and the only symptom was Claude requests without a GHCP-first rule
failing. `auth: aad` replaces the long-lived PAT with the pod's federated
identity (`claude-lb-id`, added to each workspace as a service principal),
verified from a pod the same day: 200 on two workspaces.
"""
import os
import sys
import tempfile
import textwrap
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main


def _load(endpoint_yaml):
    cfg = 'endpoints:\n' + textwrap.indent(textwrap.dedent(endpoint_yaml), '  ')
    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
        f.write(cfg)
    try:
        loaded = main.load_config(f.name)
    finally:
        os.unlink(f.name)
    return loaded[0].load_balancer.endpoints[0]


class ConfigTests(unittest.TestCase):
    def test_aad_endpoint_needs_no_token(self):
        ep = _load('- name: w\n  api_base: https://w.invalid/serving-endpoints\n  auth: aad\n')
        self.assertEqual(ep.auth, 'aad')
        self.assertEqual(ep.token, '')

    def test_token_endpoint_is_unchanged(self):
        ep = _load('- name: w\n  api_base: https://w.invalid/serving-endpoints\n  token: dapi1\n')
        self.assertEqual((ep.auth, ep.token), ('token', 'dapi1'))

    def test_unknown_auth_mode_refuses_to_start(self):
        with self.assertRaises(ValueError):
            _load('- name: w\n  api_base: https://w.invalid/serving-endpoints\n  auth: pat\n')

    def test_token_mode_still_requires_a_token(self):
        with self.assertRaises(Exception):
            _load('- name: w\n  api_base: https://w.invalid/serving-endpoints\n')


class HeaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_aad_endpoint_sends_an_entra_token_for_the_databricks_resource(self):
        cred = MagicMock()
        cred.get_token.return_value = SimpleNamespace(token='entra-abc')
        ep = main.WorkspaceEndpoint('w', 'https://w.invalid/serving-endpoints', '', auth='aad')
        pool = object.__new__(main.ClaudeProxy)
        with patch.object(main, '_azure_credential', return_value=cred):
            url, headers = await pool._upstream_target(ep)
        self.assertEqual(url, 'https://w.invalid/serving-endpoints/anthropic/v1/messages')
        self.assertEqual(headers['Authorization'], 'Bearer entra-abc')
        cred.get_token.assert_called_once_with(main.DATABRICKS_ENTRA_SCOPE)

    async def test_token_endpoint_never_touches_entra(self):
        ep = main.WorkspaceEndpoint('w', 'https://w.invalid/serving-endpoints', 'dapi1')
        pool = object.__new__(main.ClaudeProxy)
        with patch.object(main, '_azure_credential', side_effect=AssertionError):
            _, headers = await pool._upstream_target(ep)
        self.assertEqual(headers['Authorization'], 'Bearer dapi1')


if __name__ == '__main__':
    unittest.main()
