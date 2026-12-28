"""Weekly price refresh contracts. Author: Zeno Ren."""
import asyncio
from datetime import date, datetime, timedelta, timezone
import json
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

import copilot_pricing as p

HTML = (Path(__file__).parent / 'fixtures/copilot-pricing-20261001.html').read_text()
LIVE = (Path(__file__).parent / 'fixtures/copilot-pricing-20261118.html').read_text()
DEC12 = (Path(__file__).parent / 'fixtures/copilot-pricing-20261212.html').read_text()
DEC22 = (Path(__file__).parent / 'fixtures/copilot-pricing-20261222.html').read_text()
PREVIOUS = (Path(__file__).parent / 'fixtures/copilot-pricing-20261019.html').read_text()
OCT26 = (Path(__file__).parent / 'fixtures/copilot-pricing-20261026.html').read_text()
# Worker scenarios run on the **current** snapshot: a fetched page older than
# the bundled baseline is refused by design, so feeding the 2026-10-01 excerpt
# to a worker would exercise the rejection path, not the schedule.
PAGE = DEC22
# 跟着 LIVE 快照走。缓存的 fetched_at 早于 CHECKED_ON 会被 load_cache 按
# provenance 拒绝，所以轮换快照必须一起挪这个基准时间。
NOW = datetime(2026, 12, 22, 9, tzinfo=timezone.utc)


def async_test(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))
    return run


@pytest.fixture(autouse=True)
def isolate_catalog():
    with patch.object(p, '_active', None, create=True), patch.object(p, '_refresh', None, create=True):
        yield


def test_the_bundled_baseline_is_a_parsed_snapshot_not_a_hand_list():
    # The baseline must stay exactly what the parser reads off the page it was
    # cut from — that is what keeps it from drifting into hand-typed numbers.
    catalog = p.parse_pricing_html(DEC22, '2026-12-22')
    assert catalog['models'] == p.MODELS
    assert catalog['long_context'] == p.LONG_CONTEXT
    assert catalog['promotion_end'] == p.PROMOTION_END
    assert p.CHECKED_ON == '2026-12-22'


def test_the_2026_12_22_rotation_adds_claude_5_6():
    """12-12 → 12-22, measured. GHCP 上线 Opus/Sonnet 5.6，价格与 5.5 相同；
    同期下架 6 个型号，新增 gemini-helium 与 kimi-k3.1-pro。"""
    before = p.parse_pricing_html(DEC12, '2026-12-12')
    after = p.parse_pricing_html(DEC22, '2026-12-22')
    assert set(after['models']) - set(before['models']) == {
        'claude-opus-5.6', 'claude-sonnet-5.6', 'gemini-helium', 'kimi-k3.1-pro'}
    assert set(before['models']) - set(after['models']) == {
        'claude-fable-5', 'gemini-3.8-flash', 'gemini-4-argon', 'grok-4.6', 'kimi-k3', 'mai-code-1.1-flash'}
    assert after['models']['claude-opus-5.6'] == after['models']['claude-opus-5.5']
    assert after['models']['claude-sonnet-5.6'] == after['models']['claude-sonnet-5.5']


def test_the_2026_12_12_page_has_no_aria_labelledby_and_still_parses():
    """2026-12 GitHub moved table labels onto a wrapping region div; every
    weekly refresh since failed with «Missing or duplicate provider» and kept
    the 11-18 prices. Provider now falls back to the preceding heading id."""
    assert '<table aria-labelledby="openai"' not in DEC12
    catalog = p.parse_pricing_html(DEC12, '2026-12-12')
    assert catalog['models']['gpt-6.3-astra'] == catalog['models']['gpt-6.2-astra']
    assert catalog['long_context']['gpt-6.3-astra'] == catalog['long_context']['gpt-6.2-astra']


def test_the_2026_12_12_rotation_adds_gpt_6_3_astra_and_gemini_4_neon():
    """11-18 → 12-12, measured. Gemini 4 Argon/Carbon promotions ended and
    the page now lists their post-promotion rate; claude-opus-4.8-fast retired."""
    before = p.parse_pricing_html(LIVE, '2026-11-18')
    after = p.parse_pricing_html(DEC12, '2026-12-12')
    assert set(after['models']) - set(before['models']) == {'gpt-6.3-astra', 'gemini-4-neon'}
    assert set(before['models']) - set(after['models']) == {'claude-opus-4.8-fast'}
    changed = {n for n in set(after['models']) & set(before['models'])
               if after['models'][n] != before['models'][n]}
    assert changed == {'gemini-4-argon', 'gemini-4-carbon'}
    assert after['models']['gemini-4-argon']['input'] == 4
    assert 'gemini-4-argon' not in after['promotion_end']


def test_the_rotated_baseline_adds_terra_and_retires_five_rates():
    """What the 2026-10-19 → 2026-10-26 rotation actually changed, measured.

    The rotation was not optional: `gpt-6.1-terra` is advertised in
    `/models` now, and that catalogue guarantees every entry is priceable by
    some table even with no refresh — so the offline floor had to learn it.

    It also *removes* five models GitHub stopped publishing. That cost is real
    and bounded: `gpt-5.4`, `gpt-5-mini`, `gpt-5.5` and `gpt-5.4-mini` keep
    public list prices in `main.MODEL_PRICING`, which is the right table for
    `gpt-5.4` anyway (Azure serves it, not Copilot). Only `gemini-3.7-flash`
    loses its last rate, and its promotional period had already expired.
    Production is unaffected either way: a successful weekly refresh replaces
    this table wholesale, so it only ever applies to a pod that cannot reach
    the page at all.
    """
    before = p.parse_pricing_html(PREVIOUS, '2026-10-19')
    after = p.parse_pricing_html(OCT26, '2026-10-26')
    assert set(after['models']) - set(before['models']) == {'gpt-6.1-terra'}
    assert set(before['models']) - set(after['models']) == {
        'gemini-3.7-flash', 'gpt-5-mini', 'gpt-5.4', 'gpt-5.4-mini', 'gpt-5.5'}
    # No silent re-pricing of anything that survived the rotation.
    for name in set(after['models']) & set(before['models']):
        assert after['models'][name] == before['models'][name], name
    assert after['models']['gpt-6.1-terra'] == {
        'input': 1, 'output': 5, 'cache_read': 0.05, 'cache_write': 1.25}
    assert after['long_context']['gpt-6.1-terra'] == (
        272000, {'input': 2, 'output': 7.5, 'cache_read': 0.1, 'cache_write': 2.5})


def test_the_2026_11_18_rotation_adds_gpt_6_2_and_retires_two_rates():
    """10-26 → 11-18, measured. Seven models added (gpt-6.2-astra/sol among
    them), two no longer published: `claude-opus-5` and `gpt-5.6-terra` go
    back to «unknown» on the offline floor. Nothing that survived is re-priced."""
    before = p.parse_pricing_html(OCT26, '2026-10-26')
    after = p.parse_pricing_html(LIVE, '2026-11-18')
    assert set(after['models']) - set(before['models']) == {
        'claude-fable-5.2', 'gemini-4-carbon', 'gemini-4-hydrogen', 'gpt-6.2-astra',
        'gpt-6.2-sol', 'mai-code-2', 'mai-code-2-flash'}
    assert set(before['models']) - set(after['models']) == {'claude-opus-5', 'gpt-5.6-terra'}
    for name in set(after['models']) & set(before['models']):
        assert after['models'][name] == before['models'][name], name


def test_the_previous_snapshot_still_parses_and_differs_as_measured():
    catalog = p.parse_pricing_html(HTML, '2026-10-01')
    assert len(catalog['models']) == 35
    assert len(catalog['long_context']) == 12
    p.install_catalog(catalog)
    for name in ('gpt-6-luna', 'gpt-6-sol', 'gpt-6.1-sol', 'claude-opus-5.5', 'claude-sonnet-5.5', 'grok-4.7'):
        assert p.get_pricing(name)
    assert p.get_pricing('gpt-6.1-sol', 272000)['cache_read'] == .1
    assert p.get_pricing('GPT-6-1-SOL', 272001)['cache_read'] == .2
    assert p.get_pricing('grok-4.7', 200001)['input'] == 4
    assert p.get_pricing('claude-opus-4.8-fast')['input'] == 10
    assert p.get_pricing('gemini-3.8-flash', at=date(2027, 1, 1)) is None
    assert p.get_pricing('gpt-6.1-sol-pro') is None


@pytest.mark.parametrize('old,new', [
    ('$0.125', '$NaN'), ('$0.125', '$-1'), ('$0.125', 'TBD'),
    ('per 1 million tokens', 'per 1 thousand tokens'),
    ('1 AI credit = $0.01 USD', '1 AI credit = $1 USD'),
    ('&gt; 272K', '&gt; 300K'), ('Long context', 'Special tier'),
    ('December 31, 2026', 'until further notice'),
    ('#user-content-fn-gemini-flash-promo', '#user-content-fn-new-rule'),
    ('<td>GPT-6 Luna</td>', '<td>GPT-6 Sol</td>'),
    ('Cache write', 'New billing dimension'),
    ('data-footnote-ref=""', 'data-changed-ref=""'),
    ('All prices are', 'Some prices are'),
])
def test_ambiguous_pages_are_rejected(old, new):
    assert old in HTML
    with pytest.raises(ValueError):
        p.parse_pricing_html(HTML.replace(old, new), '2026-10-01')


def test_missing_table_and_truncated_page_are_rejected():
    import re
    partial = re.sub(r'<table aria-labelledby="xai".*?</table>', '', HTML, flags=re.S)
    for text in (partial, HTML[:HTML.index('</table>')], '<html>Service unavailable</html>'):
        with pytest.raises(ValueError):
            p.parse_pricing_html(text, '2026-10-01')


def test_price_updates_do_not_revalue_existing_estimates():
    stats = {'requests': 1}
    p.record_estimate(stats, 'gpt-5-mini', 1000000, 0, 0, 0)
    before = p.cost_view(stats)
    p.install_catalog(p.parse_pricing_html(HTML.replace('$0.25', '$0.30'), '2026-10-01'))
    assert p.cost_view(stats) == before
    assert p.estimate_request('gpt-5-mini', 1000000, 0)['estimated_cost_usd'] == .30


@async_test
async def test_refresh_persists_and_new_instance_waits_until_seven_days(tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        assert str(request.url) == p.SOURCE_URL
        assert 'authorization' not in request.headers
        return httpx.Response(200, text=PAGE, headers={'content-type': 'text/html'})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        worker = p.PricingRefresh(tmp_path / 'prices.json', clock=lambda: NOW)
        assert await worker.refresh_once(client)
        assert len(calls) == 1
        assert worker.next_due == NOW + timedelta(days=7)
        cached = json.loads(worker.cache_path.read_text())
        assert cached['source_url'] == p.SOURCE_URL
        again = p.PricingRefresh(worker.cache_path, clock=lambda: NOW + timedelta(days=1))
        await again.load_cache()
        assert again.next_due == NOW + timedelta(days=7)
        assert p.get_metadata()['checked_on'] == '2026-12-22'
        assert p.get_metadata()['refresh']['last_success_at'] == NOW.isoformat()
        assert p.get_metadata()['refresh']['stale'] is False


@async_test
@pytest.mark.parametrize('failure', ['http', 'html', 'disk', 'oversize', 'redirect'])
async def test_refresh_failure_retains_memory_and_cache(tmp_path, failure):
    worker = p.PricingRefresh(tmp_path / 'prices.json', clock=lambda: NOW)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=PAGE))) as client:
        assert await worker.refresh_once(client)
    old = worker.cache_path.read_bytes()
    old_price = p.get_pricing('gpt-6.1-sol')
    response = {
        'http': httpx.Response(503), 'html': httpx.Response(200, text='broken'),
        'disk': httpx.Response(200, text=PAGE.replace('$0.125', '$0.130')),
        'oversize': httpx.Response(200, content=b'x' * (p.MAX_PRICING_BYTES + 1)),
        'redirect': httpx.Response(302, headers={'location': 'https://example.invalid'}),
    }[failure]
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: response)) as client:
        if failure == 'disk':
            with patch.object(p, '_save_cache', side_effect=OSError('sensitive local path')):
                assert await worker.refresh_once(client) is False
        else:
            assert await worker.refresh_once(client) is False
    assert p.get_pricing('gpt-6.1-sol') == old_price
    assert worker.cache_path.read_bytes() == old
    assert worker.next_due == NOW + timedelta(hours=1)
    assert worker.status()['last_error']
    assert 'sensitive' not in json.dumps(worker.status())


@async_test
@pytest.mark.parametrize('bad', ['broken', 'future', 'source', 'hash'])
async def test_invalid_cache_is_not_installed(tmp_path, bad):
    worker = p.PricingRefresh(tmp_path / 'prices.json', clock=lambda: NOW)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=PAGE))) as client:
        await worker.refresh_once(client)
    value = json.loads(worker.cache_path.read_text())
    if bad == 'future': value['fetched_at'] = (NOW + timedelta(days=1)).isoformat()
    if bad == 'source': value['source_url'] = 'https://example.invalid'
    if bad == 'hash': value['html'] = value['html'].replace('$0.125', '$9.125')
    worker.cache_path.write_text('broken' if bad == 'broken' else json.dumps(value))
    p._active = None
    fresh = p.PricingRefresh(worker.cache_path, clock=lambda: NOW)
    await fresh.load_cache()
    assert p._active is None
    assert fresh.next_due == NOW
    assert fresh.status()['last_error']


@async_test
async def test_cancelled_fetch_leaves_previous_catalog_and_cache(tmp_path):
    started = asyncio.Event()
    async def wait(request):
        started.set()
        await asyncio.Event().wait()
    worker = p.PricingRefresh(tmp_path / 'prices.json', clock=lambda: NOW)
    async with httpx.AsyncClient(transport=httpx.MockTransport(wait)) as client:
        task = asyncio.create_task(worker.refresh_once(client))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
    assert p._active is None
    assert not worker.cache_path.exists()


@async_test
async def test_disabled_worker_does_not_fetch(tmp_path):
    worker = p.PricingRefresh(tmp_path / 'prices.json', enabled=False, clock=lambda: NOW)
    with patch.object(p, 'httpx') as network:
        await worker.run()
        network.AsyncClient.assert_not_called()
    assert worker.status()['enabled'] is False


@async_test
async def test_run_waits_for_weekly_schedule_and_recovers_after_failure(tmp_path):
    now = NOW
    worker = p.PricingRefresh(tmp_path / 'prices.json', clock=lambda: now)
    calls, sleeps = [], []
    def response(request):
        calls.append(request)
        return httpx.Response(503) if len(calls) == 2 else httpx.Response(200, text=PAGE)
    async def sleep(seconds):
        nonlocal now
        sleeps.append(seconds)
        if len(sleeps) == 4:
            raise asyncio.CancelledError()
        now += timedelta(seconds=seconds)
    client = httpx.AsyncClient(transport=httpx.MockTransport(response))
    with patch.object(p.httpx, 'AsyncClient', return_value=client), patch.object(p.asyncio, 'sleep', side_effect=sleep):
        with pytest.raises(asyncio.CancelledError): await worker.run()
    assert sleeps == [0, 7 * 86400, 3600, 7 * 86400]
    assert len(calls) == 3
    assert worker.status()['last_error'] is None


@async_test
async def test_stale_cache_is_used_while_refresh_is_due(tmp_path):
    worker = p.PricingRefresh(tmp_path / 'prices.json', clock=lambda: NOW)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=PAGE))) as client:
        await worker.refresh_once(client)
    old = p.PricingRefresh(worker.cache_path, clock=lambda: NOW + timedelta(days=8))
    await old.load_cache()
    assert old.status()['stale'] is True
    assert old.next_due < old.clock()
    assert p.get_pricing('gpt-6.1-sol')['input'] == 2


@async_test
async def test_runtime_owns_and_cancels_pricing_worker(tmp_path):
    import main
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    started, stopped = asyncio.Event(), asyncio.Event()
    async def run():
        started.set()
        try: await asyncio.Event().wait()
        finally: stopped.set()
    base = SimpleNamespace(load_balancer=SimpleNamespace(endpoints=[]), close=AsyncMock())
    cp = SimpleNamespace(load_balancer=SimpleNamespace(endpoints=[]), close=AsyncMock(),
                         warmup=AsyncMock(), background_refresh_loop=AsyncMock(), connection_monitor_loop=AsyncMock())
    store = SimpleNamespace(start=AsyncMock(), stop=AsyncMock(), get_today_data=lambda: {})
    with patch.object(main, 'load_config', return_value=(base, None, cp, {'type': 'json', 'path': str(tmp_path)})), \
            patch.object(main, 'create_usage_store', return_value=store), patch('otel_setup.setup_tracing'), \
            patch.object(main, 'PricingRefresh') as factory, patch.object(main, 'proxy', None), \
            patch.object(main, 'azure_proxy', None), patch.object(main, 'copilot_proxy', None), patch.object(main, 'usage_store', None), \
            patch.dict('os.environ', {'COPILOT_PRICING_AUTO_REFRESH': 'true', 'COPILOT_PRICING_CACHE_PATH': str(tmp_path / 'prices.json')}):
        factory.return_value.run.side_effect = run
        async with main.lifespan(main.app):
            await asyncio.wait_for(started.wait(), 1)
            assert not stopped.is_set()
            factory.assert_called_once_with(str(tmp_path / 'prices.json'), enabled=True)
        assert stopped.is_set()
        cp.close.assert_awaited_once()

# ---- the 2026-10-19 page: a one-word footnote change blocked every refresh ----
#
# Production had `last_success_at: null` since the feature shipped — the weekly
# refresh never once succeeded, so the catalog sat on the bundled 2026-10-01
# baseline and every model published after it was priced «unknown». The cause
# was a single word: a new promotion footnote reads «... **until** December 1,
# 2026» where the parser only accepted «through <date>». Failing closed on an
# unfamiliar billing rule is correct; staying closed for three weeks without
# anyone noticing is what `stale: true` is for, and it was true.
#
# «until» and «through» are **not** synonyms here. `promotion_end` is the last
# day the promotional rate applies (`get_pricing` drops the promotion when
# `at > promotion_end`, and the field is published as `valid_through`), so
# «until December 1» ends on **November 30**. Reading it as December 1 would
# quote the promotional rate on exactly one day it no longer applies.

def test_the_live_page_parses_and_brings_in_the_newer_models():
    catalog = p.parse_pricing_html(LIVE, '2026-10-19')
    # Exact published rates, not «some number appeared». claude-haiku-5.5 is the
    # one that mattered: it is in every business account's capability and was
    # priced «unknown» for as long as the refresh was blocked.
    assert catalog['models']['claude-haiku-5.5'] == {
        'input': 0.1, 'output': 0.5, 'cache_read': 0.01, 'cache_write': 0.125}
    assert catalog['models']['gemini-4-argon'] == {
        'input': 2.0, 'output': 10.0, 'cache_read': 0.1, 'cache_write': 0.0}


def test_a_refresh_retires_models_the_page_no_longer_lists():
    # A refresh is **not** append-only — an assumption worth stating because it
    # is tempting and wrong. GitHub retires models from the table, and keeping a
    # rate the vendor stopped publishing would be inventing one. The cost is
    # real: recorded usage for a retired model goes back to «unknown», which is
    # the honest answer rather than a stale quote.
    previous = p.parse_pricing_html(HTML, '2026-10-01')['models']
    catalog = p.parse_pricing_html(LIVE, '2026-10-19')
    for retired in ('claude-opus-4.7', 'gemini-3.5-flash', 'gemini-3.6-flash', 'kimi-k2.7-code'):
        assert retired in previous, 'the 2026-10-01 page listed it'
        assert retired not in catalog['models'], f'{retired} is no longer published'


def test_models_the_page_does_not_list_stay_unpriced():
    # Present in GHCP capability, absent from the pricing page: `gpt-5.6-sol-fast`
    # and `mai-code-1-flash-4th` are served but carry no published per-token rate.
    # Unknown is the only defensible answer — a guessed rate reads as a fact.
    catalog = p.parse_pricing_html(LIVE, '2026-10-19')
    p.install_catalog(catalog)
    for served_but_unpriced in ('gpt-5.6-sol-fast', 'mai-code-1-flash-4th'):
        assert served_but_unpriced not in catalog['models']
        assert p.get_pricing(served_but_unpriced) is None


def test_until_ends_the_day_before_while_through_includes_it():
    catalog = p.parse_pricing_html(LIVE, '2026-10-19')
    ends = catalog['promotion_end']
    assert ends['gemini-4-argon'] == date(2026, 11, 30), \
        '«until December 1» must not quote the promotion on December 1'
    assert ends['gemini-3.8-flash'] == date(2026, 12, 31), \
        '«through December 31» stays inclusive'


def test_the_promotional_rate_stops_applying_after_the_until_date():
    catalog = p.parse_pricing_html(LIVE, '2026-10-19')
    p.install_catalog(catalog)
    assert p.get_pricing('gemini-4-argon', at=date(2026, 11, 30)) is not None
    assert p.get_pricing('gemini-4-argon', at=date(2026, 12, 1)) is None


@pytest.mark.parametrize('note', [
    'Gemini 4 Argon is available at the promotional pricing of $2.00 per 1M input tokens, '
    '$0.10 per 1M cached input tokens, and $10.00 per 1M output tokens starting December 1, 2026.',
    'Gemini 4 Argon is available at the promotional pricing of $2.00 per 1M input tokens, '
    '$0.10 per 1M cached input tokens, and $10.00 per 1M output tokens for a limited time.',
])
def test_an_unfamiliar_footnote_still_rejects_the_whole_snapshot(note):
    # Fail-closed is the point: a billing rule nobody taught the parser must not
    # be guessed at. Only «through»/«until» + an explicit date are understood.
    broken = LIVE.replace('until December 1, 2026.', 'xx')
    assert 'until December 1, 2026.' not in broken
    with pytest.raises(ValueError):
        p.parse_pricing_html(broken, '2026-10-19')


# 2026-11-18: the page appended the post-promotion rate to an «until» footnote
# («… until December 1, 2026. Starting December 1, 2026, pricing is …»). The
# whole snapshot was refused for it — so every model published since, gpt-6.2
# included, stayed «unknown» in production. The trailing sentence is accepted
# only when it restates the same boundary; the post-promotion rate is *not*
# adopted (that is a second billing rule the table row does not carry), so the
# model is unknown after the end date exactly as with a bare «until».
NOV18 = (Path(__file__).parent / 'fixtures/copilot-pricing-20261118.html').read_text()
_TAIL = ('Gemini 4 Carbon is available at the promotional pricing of $2.00 per 1M input tokens, '
         '$0.10 per 1M cached input tokens, and $10.00 per 1M output tokens until December 1, 2026. ')


def test_the_2026_11_18_page_parses_and_prices_gpt_6_2():
    catalog = p.parse_pricing_html(NOV18, '2026-11-18')
    assert catalog['models']['gpt-6.2-astra'] == {
        'input': 8.0, 'output': 40.0, 'cache_read': 0.4, 'cache_write': 10.0}
    assert catalog['long_context']['gpt-6.2-sol'] == (272000, {
        'input': 4.0, 'output': 15.0, 'cache_read': 0.2, 'cache_write': 5.0})
    assert catalog['promotion_end']['gemini-4-carbon'] == date(2026, 11, 30)


def test_a_post_promotion_sentence_with_another_date_is_rejected():
    note = 'Starting December 1, 2026, pricing is $4.00 per 1M input tokens'
    assert note in NOV18
    broken = NOV18.replace(note, note.replace('December 1', 'December 2'))
    with pytest.raises(ValueError):
        p.parse_pricing_html(broken, '2026-11-18')


def test_the_image_model_table_is_parsed_separately():
    # An image-model table with its own columns, recognized by its exact column
    # set, not by «anything unfamiliar is fine». Its three tariffs do not fit the
    # input/output table, so they live beside it.
    catalog = p.parse_pricing_html(NOV18, '2026-11-18')
    assert 'gpt-image-2.5-flare' not in catalog['models']
    assert p.parse_pricing_html(DEC22, '2026-12-22')['image_models'] == p.IMAGE_MODELS
    renamed = NOV18.replace('>Image output<', '>Video output<')
    assert renamed != NOV18
    with pytest.raises(ValueError):
        p.parse_pricing_html(renamed, '2026-11-18')
