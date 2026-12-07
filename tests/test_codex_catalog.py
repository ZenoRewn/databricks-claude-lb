import unittest

import codex_catalog
import main


class FakeLB:
    def __init__(self, eps): self.endpoints = eps


class FakeCopilot:
    def __init__(self, eps): self.load_balancer = FakeLB(eps)


class CodexCatalogTests(unittest.TestCase):
    def test_only_routable_slugs_are_listed(self):
        models = codex_catalog.build({"gpt-6.1-sol", "not-in-seed"}, None)
        self.assertEqual([m["slug"] for m in models], ["gpt-6.1-sol"])

    def test_unsupported_transport_and_tiers_are_cleared(self):
        (entry,) = codex_catalog.build({"gpt-6.1-sol"}, None)
        self.assertIs(entry["prefer_websockets"], False)
        self.assertEqual(entry["service_tiers"], [])
        self.assertEqual(entry["additional_speed_tiers"], [])
        self.assertIsNone(entry["default_service_tier"])
        # 种子本身不被就地修改
        self.assertTrue(codex_catalog._seed()["gpt-6.1-sol"]["prefer_websockets"])

    def test_client_version_filters_by_minimal_client_version(self):
        ids = {"gpt-6.2-sol", "gpt-5.6-sol"}  # 0.166.0 / 0.144.0
        self.assertEqual([m["slug"] for m in codex_catalog.build(ids, "0.154.0")], ["gpt-5.6-sol"])
        self.assertEqual(len(codex_catalog.build(ids, "0.174.0")), 2)
        self.assertEqual(len(codex_catalog.build(ids, "0.174.0-alpha.17")), 2)
        # 不认识的版本串不报错，按无版本处理
        self.assertEqual(len(codex_catalog.build(ids, "garbage")), 2)

    def test_claude_never_enters_codex_models(self):
        self.assertEqual(codex_catalog.build({"claude-opus-5.5", "databricks-claude-opus-5-5"}, None), [])

    def test_slugs_unique(self):
        slugs = [m["slug"] for m in codex_catalog.build(set(codex_catalog._seed()), None)]
        self.assertEqual(len(slugs), len(set(slugs)))


class ModelsPayloadTests(unittest.TestCase):
    def _payload(self, models, client_version=None):
        fake = FakeCopilot([main.CopilotEndpoint(name="unit-fake", github_token="tok",
                                                  token_source={"type": "literal"}, models=models)])
        original = main.copilot_proxy
        main.copilot_proxy = fake
        try:
            return main._build_openai_models_payload(client_version=client_version)
        finally:
            main.copilot_proxy = original

    def test_codex_models_filled_and_data_unchanged(self):
        payload = self._payload(["gpt-6.1-sol", "gemini-2.5-pro"], "0.174.0")
        self.assertEqual([m["slug"] for m in payload["models"]], ["gpt-6.1-sol"])
        ids = {e["id"] for e in payload["data"]}
        self.assertTrue({"gpt-6.1-sol", "gemini-2.5-pro"} <= ids)
        for entry in payload["data"]:
            self.assertEqual(set(entry) - {"supported_endpoints"}, {"id", "object", "created", "owned_by"})

    def test_claude_stays_in_data(self):
        original = main.proxy
        main.proxy = object()
        try:
            payload = self._payload(["gpt-6.1-sol"], "0.174.0")
        finally:
            main.proxy = original
        self.assertEqual([m["slug"] for m in payload["models"]], ["gpt-6.1-sol"])
        ids = {e["id"] for e in payload["data"]}
        self.assertTrue(any(i.startswith("databricks-claude-") for i in ids))
        self.assertFalse(any("claude" in m["slug"] for m in payload["models"]))

    def test_without_client_version_models_stays_empty(self):
        self.assertEqual(self._payload(["gpt-6.1-sol"])["models"], [])

    def test_old_client_below_every_minimum_gets_empty_models(self):
        payload = self._payload(["gpt-6.1-sol"], "0.145.0")
        self.assertEqual(payload["models"], [])
        self.assertTrue(payload["data"])


if __name__ == "__main__":
    unittest.main()
