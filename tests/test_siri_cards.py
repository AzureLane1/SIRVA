"""Tests for Siri-style native in-overlay cards, utilities, and Local Instant Mode routing."""

from pathlib import Path

import pytest

from tuffy.ai.local_router import LocalIntentRouter
from tuffy.tools import siri_cards
from tuffy.tools.registry import ToolExecutionContext, TuffyToolset
from tuffy.tools.sticky_notes_store import StickyNoteStore
from tuffy.tools.timers import TimerManager


def _make_router(tmp_path: Path) -> tuple[LocalIntentRouter, ToolExecutionContext]:
    store = StickyNoteStore(storage_path=tmp_path / "notes.json")
    timers = TimerManager()
    ctx = ToolExecutionContext(sticky_store=store, timers=timers)
    toolset = TuffyToolset(ctx)
    return LocalIntentRouter(toolset), ctx


def test_calculate_math_and_percentages():
    r1 = siri_cards.calculate_math("245 * 18")
    assert r1["ok"] is True
    assert r1["result"] == 4410.0
    assert r1["rich_card"]["kind"] == "metric"
    assert r1["rich_card"]["value"] == "4,410"

    r2 = siri_cards.calculate_math("15% of 840")
    assert r2["ok"] is True
    assert r2["result"] == pytest.approx(126.0)

    r3 = siri_cards.calculate_math("sqrt(144) + 8")
    assert r3["ok"] is True
    assert r3["result"] == pytest.approx(20.0)

    # Unsafe expressions must be rejected safely
    bad = siri_cards.calculate_math("__import__('os').system('echo hi')")
    assert bad["ok"] is False


def test_convert_units_and_mocked_currency(monkeypatch):
    t = siri_cards.convert_currency_or_units(100, "C", "F")
    assert t["ok"] is True
    assert t["result"] == pytest.approx(212.0)
    assert t["rich_card"]["kind"] == "metric"

    d = siri_cards.convert_currency_or_units(10, "km", "miles")
    assert d["ok"] is True
    assert d["result"] == pytest.approx(6.2137, rel=1e-3)

    w = siri_cards.convert_currency_or_units(2048, "MB", "GB")
    assert w["ok"] is True
    assert w["result"] == pytest.approx(2.0)

    monkeypatch.setattr(
        siri_cards,
        "_http_get_json",
        lambda url, timeout=7.0: {"rates": {"PHP": 58.25, "EUR": 0.92}},
    )
    c = siri_cards.convert_currency_or_units(100, "dollars", "pesos")
    assert c["ok"] is True
    assert c["result"] == pytest.approx(5825.0)
    assert c["rich_card"]["category"] == "Currency Exchange"
    assert "5,825.00 PHP" in c["rich_card"]["value"]


def test_get_news_parses_google_rss_into_news_card(monkeypatch):
    sample_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>AI Assistants Launch Native Desktop Cards - TechNews</title>
        <link>https://example.com/a1</link>
        <pubDate>Tue, 01 Dec 2026 10:00:00 GMT</pubDate>
        <source>TechNews</source>
      </item>
      <item>
        <title>New Windows Update Improves Audio - PCWorld</title>
        <link>https://example.com/a2</link>
        <pubDate>Tue, 01 Dec 2026 09:00:00 GMT</pubDate>
        <source>PCWorld</source>
      </item>
    </channel></rss>"""
    monkeypatch.setattr(siri_cards, "_http_get_text", lambda url, timeout=8.0: sample_rss)

    res = siri_cards.get_news("technology", limit=5)
    assert res["ok"] is True
    assert res["count"] == 2
    assert res["rich_card"]["kind"] == "news"
    assert res["rich_card"]["items"][0]["title"] == "AI Assistants Launch Native Desktop Cards"
    assert res["rich_card"]["items"][0]["source"] == "TechNews"


def test_get_weather_parses_open_meteo_into_weather_card(monkeypatch):
    def fake_json(url: str, timeout: float = 8.0):
        if "geocoding-api.open-meteo.com" in url:
            return {"results": [{"name": "Manila", "country": "Philippines", "latitude": 14.5995, "longitude": 120.9842}]}
        return {
            "current": {
                "temperature_2m": 31.2,
                "relative_humidity_2m": 74,
                "apparent_temperature": 35.4,
                "weather_code": 2,
                "wind_speed_10m": 13.5,
            },
            "daily": {
                "time": ["2026-12-01", "2026-12-02", "2026-12-03"],
                "weather_code": [2, 61, 0],
                "temperature_2m_max": [33.0, 31.0, 34.0],
                "temperature_2m_min": [26.0, 25.0, 26.0],
            },
        }

    monkeypatch.setattr(siri_cards, "_http_get_json", fake_json)
    res = siri_cards.get_weather("Manila")
    assert res["ok"] is True
    assert res["rich_card"]["kind"] == "weather"
    assert res["rich_card"]["location"] == "Manila, Philippines"
    assert res["rich_card"]["temp_c"] == 31
    assert len(res["rich_card"]["forecast"]) == 3


def test_web_lookup_and_dictionary_cards(monkeypatch):
    def fake_json(url: str, timeout: float = 7.0):
        if "action=opensearch" in url:
            return ["einstein", ["Albert Einstein"]]
        if "page/summary/" in url:
            return {
                "title": "Albert Einstein",
                "description": "German-born theoretical physicist",
                "extract": "Albert Einstein was a German-born theoretical physicist who developed relativity.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Albert_Einstein"}},
            }
        if "dictionaryapi.dev" in url:
            return [
                {
                    "word": "ephemeral",
                    "phonetic": "/ɪˈfɛm.ə.ɹəl/",
                    "meanings": [
                        {
                            "partOfSpeech": "adjective",
                            "definitions": [{"definition": "Lasting for a very short time.", "example": "Fame is ephemeral."}],
                        }
                    ],
                }
            ]
        return {}

    monkeypatch.setattr(siri_cards, "_http_get_json", fake_json)

    k = siri_cards.web_lookup("Albert Einstein")
    assert k["ok"] is True
    assert k["rich_card"]["kind"] == "knowledge"
    assert k["rich_card"]["title"] == "Albert Einstein"

    d = siri_cards.define_word("ephemeral")
    assert d["ok"] is True
    assert d["rich_card"]["kind"] == "dictionary"
    assert d["rich_card"]["word"] == "ephemeral"


def test_world_clock_coin_dice_joke_and_alarm():
    wc = siri_cards.get_world_clock("Tokyo")
    assert wc["ok"] is True
    assert wc["rich_card"]["kind"] == "metric"
    assert "Tokyo" in wc["city"]

    coin = siri_cards.flip_coin_or_roll_dice("coin")
    assert coin["ok"] is True
    assert coin["result"] in ("Heads", "Tails")
    assert coin["rich_card"]["kind"] == "metric"

    dice = siri_cards.flip_coin_or_roll_dice("dice", sides=20)
    assert dice["ok"] is True
    assert 1 <= dice["result"] <= 20

    joke = siri_cards.tell_joke()
    assert joke["ok"] is True and joke["joke"]

    secs, label = siri_cards.parse_alarm_seconds("7:30 AM")
    assert secs >= 1
    assert "7:30 AM" == label


def test_local_router_siri_in_overlay_intents(tmp_path: Path, monkeypatch):
    router, ctx = _make_router(tmp_path)

    # Mock news so no live internet call is needed
    monkeypatch.setattr(
        siri_cards,
        "get_news",
        lambda topic="", limit=5: {
            "ok": True,
            "rich_card": {"kind": "news", "title": f"News — {topic or 'Top'}", "items": [{"title": "Headline 1", "source": "Reuters", "time": "", "url": ""}]},
            "badge": "News",
            "message": "Here are the top headlines: Headline 1.",
        },
    )
    res_news = router.handle("show me tech news")
    assert res_news.handled is True
    assert res_news.rich_card is not None
    assert res_news.rich_card["kind"] == "news"
    assert res_news.executed_tools[0]["name"] == "get_news"

    # Math
    router2, _ = _make_router(tmp_path)
    res_math = router2.handle("what is 15% of 840?")
    assert res_math.handled is True
    assert res_math.rich_card is not None
    assert res_math.rich_card["value"] == "126"

    # Unit conversion
    router3, _ = _make_router(tmp_path)
    res_conv = router3.handle("convert 100 C to F")
    assert res_conv.handled is True
    assert res_conv.rich_card is not None
    assert "212.0°F" in res_conv.rich_card["value"]

    # World clock
    router4, _ = _make_router(tmp_path)
    res_wc = router4.handle("what time is it in Tokyo?")
    assert res_wc.handled is True
    assert res_wc.executed_tools[0]["name"] == "get_world_clock"
    assert res_wc.rich_card is not None

    # Alarm
    router5, ctx5 = _make_router(tmp_path)
    res_alarm = router5.handle("set an alarm for 7:30 AM")
    assert res_alarm.handled is True
    assert res_alarm.rich_card is not None
    assert "7:30 AM" in res_alarm.rich_card["value"]
    ctx5.timers.cancel_all()

    # Knowledge lookup ("who is ...") must NOT open a browser tab — renders Knowledge Card!
    monkeypatch.setattr(
        siri_cards,
        "web_lookup",
        lambda query: {
            "ok": True,
            "rich_card": {"kind": "knowledge", "title": "Nikola Tesla", "subtitle": "Inventor", "summary": "Serbian-American inventor.", "url": "", "source": "Wikipedia"},
            "badge": "Lookup: Nikola Tesla",
            "message": "Serbian-American inventor.",
        },
    )
    router6, _ = _make_router(tmp_path)
    res_know = router6.handle("who is Nikola Tesla?")
    assert res_know.handled is True
    assert res_know.executed_tools[0]["name"] == "web_lookup"
    assert res_know.rich_card["kind"] == "knowledge"
