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


class Gpt63AstraTests(unittest.TestCase):
    """2026-12-12：GHCP 上线 gpt-6.3-astra（仅 Responses、business seat），
    Codex 0.176 内置目录还没有它，种子先由 gpt-6.2-astra 派生；2026-12-28 换成
    Codex App 0.180 内置目录的官方内容。"""

    def test_official_entry_minus_what_the_gateway_cannot_serve(self):
        seed = codex_catalog._seed()["gpt-6.3-astra"]
        self.assertIn("persistent", [l["effort"] for l in seed["supported_reasoning_levels"]])
        self.assertIn("audio", seed["input_modalities"])
        (entry,) = codex_catalog.build({"gpt-6.3-astra"}, "0.180.0")
        self.assertEqual(entry["description"], "Our most capable and intuitive model.")
        self.assertEqual([l["effort"] for l in entry["supported_reasoning_levels"]],
                         ["low", "medium", "high", "xhigh", "max", "ultra"])
        self.assertEqual(entry["input_modalities"], ["text", "image"])

    def test_seed_has_entry(self):
        (entry,) = codex_catalog.build({"gpt-6.3-astra"}, "0.176.0")
        self.assertEqual(entry["slug"], "gpt-6.3-astra")
        self.assertEqual(entry["display_name"], "GPT-6.3-Astra")
        self.assertIs(entry["prefer_websockets"], False)
        self.assertEqual(entry["context_window"], 272000)

    def test_verified_responses_only(self):
        self.assertEqual(main.OPENAI_COMPAT_DEFAULT_MODELS["gpt-6.3-astra"], (main.RESPONSES_ENTRY_POINT,))

    def test_priced_like_6_2_astra(self):
        import copilot_pricing
        self.assertEqual(copilot_pricing.MODELS["gpt-6.3-astra"], copilot_pricing.MODELS["gpt-6.2-astra"])
        self.assertEqual(copilot_pricing.LONG_CONTEXT["gpt-6.3-astra"], copilot_pricing.LONG_CONTEXT["gpt-6.2-astra"])
