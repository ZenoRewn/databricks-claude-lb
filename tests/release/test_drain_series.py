"""The drain gate must survive the app adding an api_type. Author: Zeno Ren.

2026-12-01: release lb-h2drain-7a9572a stopped at preflight with
`incomplete_drain_observability`. The gate demanded exactly three
`lb_requests_active{...}` series, but 2aace34 (released 2026-11-26) added
`decision` to `request_telemetry.APIS`, so every pod since exposes four. The
check guarded completeness, and broke on growth.
"""
import unittest

from operations.release.backend import drain_series

APIS = ('messages', 'responses', 'chat', 'decision')


def metrics(active=APIS, started=APIS, value=0):
    out = {f'lb_requests_active{{api_type="{a}"}}': value for a in active}
    out.update({f'lb_requests_started_total{{api_type="{a}"}}': 5 for a in started})
    return out


class DrainSeriesTests(unittest.TestCase):
    def test_a_fourth_api_type_is_complete(self):
        self.assertIsNotNone(drain_series(metrics()))

    def test_the_original_three_are_complete(self):
        self.assertIsNotNone(drain_series(metrics(APIS[:3], APIS[:3])))

    def test_a_missing_core_api_type_is_incomplete(self):
        self.assertIsNone(drain_series(metrics(('messages', 'responses'), ('messages', 'responses'))))

    def test_active_and_started_must_describe_the_same_api_types(self):
        self.assertIsNone(drain_series(metrics(APIS, APIS[:3])))

    def test_values_are_returned_for_the_quiet_check(self):
        active, started = drain_series(metrics(value=2))
        self.assertEqual((sum(active), sum(started)), (8, 20))


if __name__ == '__main__':
    unittest.main()
