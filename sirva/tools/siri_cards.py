"""Siri-style native live cards & utilities rendered directly inside Sirva's floating pop-up.

Includes:
- Live News (Google News RSS — no browser tab opened!)
- Live Weather & 3-day Forecast (Open-Meteo — zero API key!)
- Live Web Knowledge Lookup (Wikipedia + DuckDuckGo Instant Answer)
- Dictionary Definitions (Free Dictionary API)
- Live Currency & Unit Converter (Frankfurter / Open ER + offline units)
- Safe Math & Tip Calculator (AST evaluator)
- World Clock (Python zoneinfo)
- Windows Media Playback Controls (Play/Pause, Next, Previous, Stop)
- Coin Flip, Dice Roll, Random Number, and Clock Alarms
"""

from __future__ import annotations

import ast
import json
import math
import operator
import platform
import random
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo


USER_AGENT = "SirvaDesktopAI/2.2 (+https://github.com/AzureLane1/SIRVA)"


def _http_get_text(url: str, timeout: float = 5.0) -> str:
    from sirva.voice.offline_stt import is_internet_available, mark_offline, mark_online

    if not is_internet_available():
        raise ConnectionError("You're currently offline — connect to the internet for live web cards.")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
            mark_online()
            return text
    except OSError:
        mark_offline()
        raise


def _http_get_json(url: str, timeout: float = 5.0) -> Any:
    return json.loads(_http_get_text(url, timeout=timeout))


# ---------------------------------------------------------------------------
# 1. LIVE NEWS (Google News RSS — rendered inside Sirva's own News Card!)
# ---------------------------------------------------------------------------
def get_news(topic: str = "", limit: int = 5) -> dict[str, Any]:
    """Fetch live news headlines and display them directly inside Sirva's floating News Card."""
    clean_topic = topic.strip()
    max_items = max(1, min(8, int(limit)))

    if clean_topic and clean_topic.lower() not in ("top", "latest", "today", "headlines", "general", "news"):
        q = urllib.parse.quote_plus(clean_topic)
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        card_title = f"News — {clean_topic.title()}"
    else:
        url = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
        card_title = "Top Headlines"

    try:
        xml_text = _http_get_text(url, timeout=8.0)
        root = ET.fromstring(xml_text)
        articles: list[dict[str, str]] = []
        for item in root.findall("./channel/item")[:max_items]:
            raw_title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            source_el = item.find("source")
            source = (source_el.text or "").strip() if source_el is not None else ""

            # Google News titles often end with " - Publisher"
            if source and raw_title.endswith(f" - {source}"):
                headline = raw_title[: -(len(source) + 3)].strip()
            elif " - " in raw_title and not source:
                headline, source = raw_title.rsplit(" - ", 1)
            else:
                headline = raw_title

            short_time = pub_date[:16] if pub_date else ""
            if headline:
                articles.append(
                    {
                        "title": headline,
                        "source": source or "News",
                        "time": short_time,
                        "url": link,
                    }
                )

        if not articles:
            return {"ok": False, "error": f"No recent news articles found for '{clean_topic or 'top stories'}'."}

        card = {
            "kind": "news",
            "title": card_title,
            "items": articles,
        }
        spoken_summary = "Here are the top headlines: " + "; ".join(a["title"] for a in articles[:3]) + "."
        return {
            "ok": True,
            "topic": clean_topic or "top",
            "count": len(articles),
            "articles": articles,
            "rich_card": card,
            "badge": f"News: {clean_topic.title() if clean_topic else 'Top'}",
            "message": spoken_summary,
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not fetch live news right now: {exc}"}


# ---------------------------------------------------------------------------
# 2. LIVE WEATHER & 3-DAY FORECAST (Open-Meteo — zero API key!)
# ---------------------------------------------------------------------------
WMO_WEATHER: dict[int, tuple[str, str]] = {
    0: ("Clear sky", "☀️"),
    1: ("Mainly clear", "🌤️"),
    2: ("Partly cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Foggy", "🌫️"),
    48: ("Rime fog", "🌫️"),
    51: ("Light drizzle", "🌦️"),
    53: ("Drizzle", "🌦️"),
    55: ("Heavy drizzle", "🌧️"),
    61: ("Light rain", "🌦️"),
    63: ("Rain", "🌧️"),
    65: ("Heavy rain", "🌧️"),
    71: ("Light snow", "🌨️"),
    73: ("Snow", "❄️"),
    75: ("Heavy snow", "❄️"),
    80: ("Rain showers", "🌦️"),
    81: ("Heavy showers", "🌧️"),
    82: ("Violent showers", "⛈️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm & hail", "⛈️"),
    99: ("Severe thunderstorm", "⛈️"),
}


def _detect_location_by_ip() -> tuple[str, float, float] | None:
    try:
        data = _http_get_json("https://ipwho.is/", timeout=5.0)
        if data.get("success") and data.get("latitude") is not None:
            city = str(data.get("city") or data.get("region") or "Your Location")
            country = str(data.get("country") or "")
            label = f"{city}, {country}" if country else city
            return (label, float(data["latitude"]), float(data["longitude"]))
    except Exception:
        pass
    return None


def get_weather(city: str = "") -> dict[str, Any]:
    """Fetch live current weather and 3-day forecast and display inside Sirva's Weather Card."""
    clean_city = city.strip()
    lat: float
    lon: float
    location_label: str

    try:
        if clean_city:
            q = urllib.parse.quote_plus(clean_city)
            geo = _http_get_json(
                f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=1&language=en&format=json",
                timeout=7.0,
            )
            results = geo.get("results") or []
            if not results:
                return {"ok": False, "error": f"I couldn't find a city named '{clean_city}'."}
            top = results[0]
            lat = float(top["latitude"])
            lon = float(top["longitude"])
            name = str(top.get("name", clean_city))
            country = str(top.get("country", ""))
            location_label = f"{name}, {country}" if country else name
        else:
            detected = _detect_location_by_ip()
            if detected is None:
                return {"ok": False, "error": "Please tell me which city you'd like the weather for."}
            location_label, lat, lon = detected

        wx_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            f"&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m"
            f"&daily=weather_code,temperature_2m_max,temperature_2m_min"
            f"&timezone=auto&forecast_days=4"
        )
        wx = _http_get_json(wx_url, timeout=8.0)
        cur = wx.get("current") or {}
        daily = wx.get("daily") or {}

        temp_c = round(float(cur.get("temperature_2m", 0)))
        temp_f = round(temp_c * 9 / 5 + 32)
        feels_c = round(float(cur.get("apparent_temperature", temp_c)))
        humidity = int(round(float(cur.get("relative_humidity_2m", 0))))
        wind_kph = round(float(cur.get("wind_speed_10m", 0)))
        code = int(cur.get("weather_code", 0))
        condition, icon = WMO_WEATHER.get(code, ("Clear", "🌤️"))

        forecast: list[dict[str, Any]] = []
        dates = daily.get("time") or []
        maxs = daily.get("temperature_2m_max") or []
        mins = daily.get("temperature_2m_min") or []
        codes = daily.get("weather_code") or []
        for i in range(min(3, len(dates))):
            try:
                day_label = "Today" if i == 0 else datetime.strptime(dates[i], "%Y-%m-%d").strftime("%a")
            except Exception:
                day_label = dates[i]
            d_cond, d_icon = WMO_WEATHER.get(int(codes[i]) if i < len(codes) else 0, ("Clear", "🌤️"))
            forecast.append(
                {
                    "day": day_label,
                    "icon": d_icon,
                    "condition": d_cond,
                    "high_c": round(float(maxs[i])) if i < len(maxs) else temp_c,
                    "low_c": round(float(mins[i])) if i < len(mins) else temp_c,
                }
            )

        card = {
            "kind": "weather",
            "location": location_label,
            "icon": icon,
            "temp_c": temp_c,
            "temp_f": temp_f,
            "feels_c": feels_c,
            "condition": condition,
            "humidity": humidity,
            "wind_kph": wind_kph,
            "forecast": forecast,
        }
        return {
            "ok": True,
            "location": location_label,
            "temp_c": temp_c,
            "temp_f": temp_f,
            "condition": condition,
            "rich_card": card,
            "badge": f"{icon} {temp_c}°C {location_label.split(',')[0]}",
            "message": f"It's currently {temp_c}°C ({temp_f}°F) and {condition.lower()} in {location_label}, feeling like {feels_c}°C with {humidity}% humidity.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not fetch weather right now: {exc}"}


# ---------------------------------------------------------------------------
# 3. LIVE IN-OVERLAY WEB KNOWLEDGE LOOKUP (Wikipedia + DuckDuckGo Instant Answer)
# ---------------------------------------------------------------------------
def web_lookup(query: str) -> dict[str, Any]:
    """Look up live facts/answers directly inside Sirva's own Siri Knowledge Card (no browser tab!)."""
    q = query.strip()
    if not q:
        return {"ok": False, "error": "Lookup query cannot be empty."}

    # 1. Try Wikipedia Search + Summary REST API (ultra clean, accurate, structured)
    try:
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=opensearch"
            f"&search={urllib.parse.quote_plus(q)}&limit=1&namespace=0&format=json"
        )
        os_res = _http_get_json(search_url, timeout=6.0)
        if isinstance(os_res, list) and len(os_res) >= 2 and os_res[1]:
            page_title = str(os_res[1][0])
            sum_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(page_title.replace(' ', '_'))}"
            summary = _http_get_json(sum_url, timeout=6.0)
            extract = str(summary.get("extract") or "").strip()
            if extract:
                page_url = str(((summary.get("content_urls") or {}).get("desktop") or {}).get("page") or "")
                desc = str(summary.get("description") or "").strip()
                card = {
                    "kind": "knowledge",
                    "title": str(summary.get("title") or page_title),
                    "subtitle": desc or "Wikipedia",
                    "summary": extract[:480],
                    "url": page_url,
                    "source": "Wikipedia",
                }
                return {
                    "ok": True,
                    "title": card["title"],
                    "summary": extract,
                    "url": page_url,
                    "rich_card": card,
                    "badge": f"Lookup: {card['title'][:24]}",
                    "message": extract[:340],
                }
    except Exception:
        pass

    # 2. Fallback: DuckDuckGo Instant Answer JSON API
    try:
        ddg = _http_get_json(
            f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(q)}&format=json&no_html=1&skip_disambig=1",
            timeout=6.0,
        )
        abstract = str(ddg.get("AbstractText") or ddg.get("Answer") or "").strip()
        heading = str(ddg.get("Heading") or q).strip()
        url = str(ddg.get("AbstractURL") or "").strip()
        if abstract:
            card = {
                "kind": "knowledge",
                "title": heading,
                "subtitle": str(ddg.get("AbstractSource") or "Instant Answer"),
                "summary": abstract[:480],
                "url": url,
                "source": str(ddg.get("AbstractSource") or "Web"),
            }
            return {
                "ok": True,
                "title": heading,
                "summary": abstract,
                "url": url,
                "rich_card": card,
                "badge": f"Answer: {heading[:24]}",
                "message": abstract[:340],
            }
    except Exception:
        pass

    return {
        "ok": False,
        "error": f"No instant knowledge summary found for '{q}'.",
    }


# ---------------------------------------------------------------------------
# 4. LIVE DICTIONARY CARD
# ---------------------------------------------------------------------------
def define_word(word: str) -> dict[str, Any]:
    """Look up the dictionary definition, pronunciation, and example sentence inside Sirva."""
    w = re.sub(r"[^a-zA-Z\- ]", "", word).strip().lower()
    if not w:
        return {"ok": False, "error": "Please specify a word to define."}
    try:
        data = _http_get_json(f"https://api.dictionaryapi.dev/api/v2/entries/en/{urllib.parse.quote(w)}", timeout=7.0)
        if not isinstance(data, list) or not data:
            return {"ok": False, "error": f"No definition found for '{w}'."}
        entry = data[0]
        phonetic = str(entry.get("phonetic") or "")
        if not phonetic:
            for ph in entry.get("phonetics") or []:
                if ph.get("text"):
                    phonetic = str(ph["text"])
                    break
        meanings_out: list[dict[str, str]] = []
        for m in (entry.get("meanings") or [])[:3]:
            pos = str(m.get("partOfSpeech") or "")
            defs = m.get("definitions") or []
            if defs:
                d0 = defs[0]
                meanings_out.append(
                    {
                        "pos": pos,
                        "definition": str(d0.get("definition") or ""),
                        "example": str(d0.get("example") or ""),
                    }
                )
        if not meanings_out:
            return {"ok": False, "error": f"No definitions found for '{w}'."}

        card = {
            "kind": "dictionary",
            "word": str(entry.get("word") or w),
            "phonetic": phonetic,
            "meanings": meanings_out,
        }
        first = meanings_out[0]
        return {
            "ok": True,
            "word": card["word"],
            "phonetic": phonetic,
            "meanings": meanings_out,
            "rich_card": card,
            "badge": f"Define: {card['word']}",
            "message": f"{card['word']} ({first['pos']}): {first['definition']}",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not look up '{w}': {exc}"}


# ---------------------------------------------------------------------------
# 5. SAFE MATH & TIP CALCULATOR CARD
# ---------------------------------------------------------------------------
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": lambda x: math.sin(math.radians(x)),
    "cos": lambda x: math.cos(math.radians(x)),
    "tan": lambda x: math.tan(math.radians(x)),
    "log": math.log10,
    "ln": math.log,
    "pow": pow,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id.lower() in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id.lower()]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_safe_eval_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id.lower())
        if fn is None:
            raise ValueError(f"Unsupported function '{node.func.id}'.")
        args = [_safe_eval_node(a) for a in node.args]
        return float(fn(*args))
    raise ValueError("Unsupported math expression.")


def calculate_math(expression: str) -> dict[str, Any]:
    """Safely evaluate math, percentages, or tip calculations and display a Siri Calculator Card."""
    raw = expression.strip()
    if not raw:
        return {"ok": False, "error": "Math expression cannot be empty."}

    expr = raw.lower()
    # Handle "15% of 840" or "20 percent of 500"
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", r"((\1/100)*\2)", expr)
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"\btimes\b", "*", expr)
    expr = re.sub(r"\bdivided by\b", "/", expr)
    expr = re.sub(r"\bplus\b", "+", expr)
    expr = re.sub(r"\bminus\b", "-", expr)

    try:
        tree = ast.parse(expr, mode="eval")
        val = _safe_eval_node(tree)
        formatted = f"{int(val):,}" if abs(val - round(val)) < 1e-9 else f"{val:,.6g}"
        card = {
            "kind": "metric",
            "category": "Calculator",
            "expression": raw,
            "value": formatted,
            "detail": "",
        }
        return {
            "ok": True,
            "expression": raw,
            "result": val,
            "formatted": formatted,
            "rich_card": card,
            "badge": f"= {formatted}",
            "message": f"{raw} equals {formatted}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not calculate '{raw}': {exc}"}


# ---------------------------------------------------------------------------
# 6. LIVE CURRENCY & UNIT CONVERTER CARD
# ---------------------------------------------------------------------------
_UNIT_FACTORS: dict[tuple[str, str], float] = {
    # Length -> meters
    ("length", "m"): 1.0, ("length", "meter"): 1.0, ("length", "meters"): 1.0,
    ("length", "km"): 1000.0, ("length", "kilometer"): 1000.0, ("length", "kilometers"): 1000.0,
    ("length", "cm"): 0.01, ("length", "mm"): 0.001,
    ("length", "mi"): 1609.344, ("length", "mile"): 1609.344, ("length", "miles"): 1609.344,
    ("length", "ft"): 0.3048, ("length", "foot"): 0.3048, ("length", "feet"): 0.3048,
    ("length", "in"): 0.0254, ("length", "inch"): 0.0254, ("length", "inches"): 0.0254,
    ("length", "yd"): 0.9144, ("length", "yard"): 0.9144, ("length", "yards"): 0.9144,
    # Weight -> kg
    ("weight", "kg"): 1.0, ("weight", "kilogram"): 1.0, ("weight", "kilograms"): 1.0,
    ("weight", "g"): 0.001, ("weight", "gram"): 0.001, ("weight", "grams"): 0.001,
    ("weight", "lb"): 0.45359237, ("weight", "lbs"): 0.45359237, ("weight", "pound"): 0.45359237, ("weight", "pounds"): 0.45359237,
    ("weight", "oz"): 0.0283495, ("weight", "ounce"): 0.0283495, ("weight", "ounces"): 0.0283495,
    # Volume -> liters
    ("volume", "l"): 1.0, ("volume", "liter"): 1.0, ("volume", "liters"): 1.0,
    ("volume", "ml"): 0.001, ("volume", "cup"): 0.236588, ("volume", "cups"): 0.236588,
    ("volume", "gal"): 3.78541, ("volume", "gallon"): 3.78541, ("volume", "gallons"): 3.78541,
    # Data -> MB
    ("data", "kb"): 1 / 1024.0, ("data", "mb"): 1.0, ("data", "gb"): 1024.0, ("data", "tb"): 1024.0 * 1024.0,
}

_CURRENCY_ALIASES: dict[str, str] = {
    "dollar": "USD", "dollars": "USD", "usd": "USD", "$": "USD",
    "peso": "PHP", "pesos": "PHP", "php": "PHP", "₱": "PHP",
    "euro": "EUR", "euros": "EUR", "eur": "EUR", "€": "EUR",
    "pound": "GBP", "gbp": "GBP", "£": "GBP",
    "yen": "JPY", "jpy": "JPY", "¥": "JPY",
    "won": "KRW", "krw": "KRW",
    "cad": "CAD", "aud": "AUD", "sgd": "SGD", "inr": "INR", "cny": "CNY", "gbp": "GBP", "hkd": "HKD",
}


def convert_currency_or_units(amount: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    """Convert currencies (live exchange rates) or units (temp, length, weight, volume, data)."""
    val = float(amount)
    u_from = from_unit.strip().lower().lstrip("°")
    u_to = to_unit.strip().lower().lstrip("°")

    # 1. Temperature
    temp_map = {"c": "C", "celsius": "C", "f": "F", "fahrenheit": "F", "k": "K", "kelvin": "K"}
    if u_from in temp_map and u_to in temp_map:
        src, dst = temp_map[u_from], temp_map[u_to]
        c_val = val if src == "C" else ((val - 32) * 5 / 9 if src == "F" else val - 273.15)
        out = c_val if dst == "C" else (c_val * 9 / 5 + 32 if dst == "F" else c_val + 273.15)
        fmt = f"{out:.1f}°{dst}"
        card = {"kind": "metric", "category": "Unit Converter", "expression": f"{val:g}°{src} → °{dst}", "value": fmt, "detail": ""}
        return {"ok": True, "result": out, "rich_card": card, "badge": fmt, "message": f"{val:g}°{src} is {fmt}."}

    # 2. Offline physical units
    for dim in ("length", "weight", "volume", "data"):
        if (dim, u_from) in _UNIT_FACTORS and (dim, u_to) in _UNIT_FACTORS:
            out = val * _UNIT_FACTORS[(dim, u_from)] / _UNIT_FACTORS[(dim, u_to)]
            fmt = f"{out:,.4g} {to_unit.strip()}"
            card = {
                "kind": "metric",
                "category": "Unit Converter",
                "expression": f"{val:g} {from_unit.strip()} → {to_unit.strip()}",
                "value": fmt,
                "detail": "",
            }
            return {"ok": True, "result": out, "rich_card": card, "badge": fmt, "message": f"{val:g} {from_unit.strip()} is {fmt}."}

    # 3. Live Currency Exchange Rates (open.er-api.com — free, zero API key!)
    c_from = _CURRENCY_ALIASES.get(u_from, from_unit.strip().upper())
    c_to = _CURRENCY_ALIASES.get(u_to, to_unit.strip().upper())
    if len(c_from) == 3 and len(c_to) == 3 and c_from.isalpha() and c_to.isalpha():
        try:
            data = _http_get_json(f"https://open.er-api.com/v6/latest/{c_from}", timeout=7.0)
            rates = data.get("rates") or {}
            if c_to not in rates:
                return {"ok": False, "error": f"Currency '{c_to}' is not supported."}
            rate = float(rates[c_to])
            out = val * rate
            fmt = f"{out:,.2f} {c_to}"
            card = {
                "kind": "metric",
                "category": "Currency Exchange",
                "expression": f"{val:,.2f} {c_from}",
                "value": fmt,
                "detail": f"Live rate: 1 {c_from} = {rate:,.4f} {c_to}",
            }
            return {
                "ok": True,
                "result": out,
                "rate": rate,
                "rich_card": card,
                "badge": fmt,
                "message": f"{val:,.2f} {c_from} is currently {fmt}.",
            }
        except Exception as exc:
            return {"ok": False, "error": f"Could not fetch live exchange rate: {exc}"}

    return {"ok": False, "error": f"I don't know how to convert '{from_unit}' to '{to_unit}'."}


# ---------------------------------------------------------------------------
# 7. WORLD CLOCK CARD
# ---------------------------------------------------------------------------
CITY_TIMEZONES: dict[str, tuple[str, str]] = {
    "manila": ("Manila, Philippines", "Asia/Manila"),
    "philippines": ("Manila, Philippines", "Asia/Manila"),
    "cebu": ("Cebu, Philippines", "Asia/Manila"),
    "tokyo": ("Tokyo, Japan", "Asia/Tokyo"),
    "japan": ("Tokyo, Japan", "Asia/Tokyo"),
    "seoul": ("Seoul, South Korea", "Asia/Seoul"),
    "korea": ("Seoul, South Korea", "Asia/Seoul"),
    "singapore": ("Singapore", "Asia/Singapore"),
    "hong kong": ("Hong Kong", "Asia/Hong_Kong"),
    "bangkok": ("Bangkok, Thailand", "Asia/Bangkok"),
    "dubai": ("Dubai, UAE", "Asia/Dubai"),
    "london": ("London, UK", "Europe/London"),
    "uk": ("London, UK", "Europe/London"),
    "paris": ("Paris, France", "Europe/Paris"),
    "berlin": ("Berlin, Germany", "Europe/Berlin"),
    "new york": ("New York, USA", "America/New_York"),
    "nyc": ("New York, USA", "America/New_York"),
    "los angeles": ("Los Angeles, USA", "America/Los_Angeles"),
    "la": ("Los Angeles, USA", "America/Los_Angeles"),
    "california": ("Los Angeles, USA", "America/Los_Angeles"),
    "chicago": ("Chicago, USA", "America/Chicago"),
    "toronto": ("Toronto, Canada", "America/Toronto"),
    "sydney": ("Sydney, Australia", "Australia/Sydney"),
    "melbourne": ("Melbourne, Australia", "Australia/Melbourne"),
    "india": ("New Delhi, India", "Asia/Kolkata"),
    "mumbai": ("Mumbai, India", "Asia/Kolkata"),
    "utc": ("UTC", "UTC"),
}


def get_world_clock(city: str) -> dict[str, Any]:
    """Get the current live local time in any major city worldwide and render a Siri World Clock Card."""
    key = city.strip().lower()
    if not key:
        return {"ok": False, "error": "Please provide a city name."}

    tz_entry = CITY_TIMEZONES.get(key)
    if tz_entry is None:
        for k, v in CITY_TIMEZONES.items():
            if k in key or key in k:
                tz_entry = v
                break
    if tz_entry is None:
        # Allow direct IANA timezone strings like "Asia/Tokyo"
        tz_entry = (city.strip(), city.strip())

    label, tz_name = tz_entry
    try:
        now_there = datetime.now(ZoneInfo(tz_name))
        time_str = now_there.strftime("%I:%M %p").lstrip("0")
        date_str = now_there.strftime("%A, %B %d, %Y")
        card = {
            "kind": "metric",
            "category": f"World Clock — {label}",
            "expression": date_str,
            "value": time_str,
            "detail": tz_name,
        }
        return {
            "ok": True,
            "city": label,
            "time": time_str,
            "date": date_str,
            "rich_card": card,
            "badge": f"🕒 {label.split(',')[0]} {time_str}",
            "message": f"It's {time_str} on {date_str} in {label}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Couldn't find timezone for '{city}': {exc}"}


# ---------------------------------------------------------------------------
# 8. WINDOWS MEDIA PLAYBACK CONTROLS (Play/Pause, Next, Previous, Stop)
# ---------------------------------------------------------------------------
def control_media(action: str) -> dict[str, Any]:
    """Control music & video playback on Windows (play, pause, next, previous, stop)."""
    act = action.strip().lower()
    vk_map = {
        "play": (0xB3, "Play / Pause"),
        "pause": (0xB3, "Play / Pause"),
        "toggle": (0xB3, "Play / Pause"),
        "resume": (0xB3, "Play / Pause"),
        "next": (0xB0, "Next Track"),
        "skip": (0xB0, "Next Track"),
        "previous": (0xB1, "Previous Track"),
        "prev": (0xB1, "Previous Track"),
        "back": (0xB1, "Previous Track"),
        "stop": (0xB2, "Stop Media"),
    }
    entry = vk_map.get(act)
    if entry is None:
        return {"ok": False, "error": f"Unknown media action '{action}'. Use play, pause, next, previous, or stop."}

    vk_code, label = entry
    if platform.system() != "Windows":
        return {"ok": False, "error": "Media playback keys are configured for Windows."}
    try:
        import ctypes

        user32 = ctypes.windll.user32
        KEYEVENTF_KEYUP = 0x0002
        user32.keybd_event(vk_code, 0, 0, 0)
        user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)
        return {
            "ok": True,
            "action": label,
            "badge": f"Media: {label}",
            "message": f"Done — {label.lower()}.",
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not send media control: {exc}"}


# ---------------------------------------------------------------------------
# 9. SIRI CLASSICS: COIN FLIP, DICE ROLL, RANDOM NUMBER, JOKES, CLOCK ALARMS
# ---------------------------------------------------------------------------
JOKES: tuple[str, ...] = (
    "Why do programmers prefer dark mode? Because light attracts bugs!",
    "Why did the PowerPoint presentation cross the road? To get to the other slide!",
    "I told my laptop I needed a break, and now it won't stop sending me Kit-Kat ads.",
    "Why was the math book sad? Because it had too many problems.",
    "How do you comfort a JavaScript bug? You console it!",
)


def flip_coin_or_roll_dice(mode: str = "coin", sides: int = 6, max_num: int = 100) -> dict[str, Any]:
    """Flip a coin, roll dice, or pick a random number with a Siri visual card."""
    m = mode.strip().lower()
    if m == "coin":
        outcome = random.choice(["Heads", "Tails"])
        icon = "🪙"
        card = {"kind": "metric", "category": "Coin Flip", "expression": "Flipped a coin", "value": f"{icon} {outcome}", "detail": ""}
        return {"ok": True, "result": outcome, "rich_card": card, "badge": f"Coin: {outcome}", "message": f"It landed on {outcome}!"}
    if m == "dice":
        s = max(2, min(1000, int(sides)))
        roll = random.randint(1, s)
        card = {"kind": "metric", "category": f"d{s} Dice Roll", "expression": f"Rolled 1–{s}", "value": f"🎲 {roll}", "detail": ""}
        return {"ok": True, "result": roll, "rich_card": card, "badge": f"Rolled {roll}", "message": f"You rolled a {roll}!"}
    hi = max(2, int(max_num))
    pick = random.randint(1, hi)
    card = {"kind": "metric", "category": "Random Number", "expression": f"Between 1 and {hi}", "value": str(pick), "detail": ""}
    return {"ok": True, "result": pick, "rich_card": card, "badge": f"Random: {pick}", "message": f"Your random number is {pick}."}


def tell_joke() -> dict[str, Any]:
    """Return a clean, fun Siri-style joke."""
    joke = random.choice(JOKES)
    return {"ok": True, "joke": joke, "message": joke}


def parse_alarm_seconds(time_str: str) -> tuple[int, str]:
    """Parse clock strings like '7:30 AM', '18:00', or '6 pm' into seconds from now."""
    raw = time_str.strip().lower()
    m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", raw)
    if not m:
        raise ValueError(f"Could not understand alarm time '{time_str}'. Try something like '7:30 AM' or '6 PM'.")
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = m.group(3)
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid clock time '{time_str}'.")

    now = datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    secs = max(1, int((target - now).total_seconds()))
    return secs, target.strftime("%I:%M %p").lstrip("0")
