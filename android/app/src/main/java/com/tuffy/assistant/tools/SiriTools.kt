package com.tuffy.assistant.tools

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.time.ZoneId
import java.time.ZonedDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlin.random.Random

data class RichCardData(
    val kind: String, // "news" | "weather" | "knowledge" | "metric" | "terminal"
    val title: String,
    val subtitle: String = "",
    val value: String = "",
    val body: String = "",
    val items: List<Pair<String, String>> = emptyList()
)

data class ToolOutcome(
    val ok: Boolean,
    val text: String,
    val badges: List<String> = emptyList(),
    val card: RichCardData? = null
)

/**
 * Native Siri-style in-app utilities for Tuffy Android (News RSS, Open-Meteo Weather,
 * Wikipedia Knowledge, Dictionary, Math Calculator, Currency/Unit Converter, World Clock, Fun).
 * Zero browser tabs opened!
 */
object SiriTools {

    private fun httpGet(urlStr: String, timeoutMs: Int = 5500): String? {
        return try {
            val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                setRequestProperty("User-Agent", "TuffyAndroid/1.0")
            }
            if (conn.responseCode in 200..299) {
                BufferedReader(InputStreamReader(conn.inputStream)).use { it.readText() }
            } else null
        } catch (_: Exception) {
            null
        }
    }

    fun getNews(topic: String = ""): ToolOutcome {
        val url = if (topic.isBlank()) {
            "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
        } else {
            val q = URLEncoder.encode(topic, "UTF-8")
            "https://news.google.com/rss/search?q=$q&hl=en-US&gl=US&ceid=US:en"
        }
        val xml = httpGet(url) ?: return ToolOutcome(false, "Couldn't reach live news right now — check your internet connection.")
        val items = ArrayList<Pair<String, String>>()
        val itemRegex = Regex("<item>.*?<title>(.*?)</title>.*?</item>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE))
        for (m in itemRegex.findAll(xml)) {
            val raw = m.groupValues[1]
                .replace("<![CDATA[", "").replace("]]>", "")
                .replace("&amp;", "&").replace("&quot;", "\"").replace("&#39;", "'").trim()
            if (raw.isNotEmpty()) {
                val parts = raw.split(" - ")
                val headline = if (parts.size > 1) parts.dropLast(1).joinToString(" - ") else raw
                val source = if (parts.size > 1) parts.last() else "Top News"
                items.add(headline to source)
                if (items.size >= 5) break
            }
        }
        val title = if (topic.isBlank()) "Top Headlines" else "${topic.replaceFirstChar { it.uppercase() }} News"
        return ToolOutcome(
            ok = true,
            text = "Here are the latest ${if (topic.isBlank()) "top" else topic} headlines.",
            badges = listOf("📰 News"),
            card = RichCardData("news", title, "Live Google News", items = items)
        )
    }

    fun getWeather(city: String = ""): ToolOutcome {
        var lat = 14.5995
        var lon = 120.9842
        var place = "Manila"

        if (city.isNotBlank()) {
            val geoJson = httpGet("https://geocoding-api.open-meteo.com/v1/search?name=${URLEncoder.encode(city, "UTF-8")}&count=1")
            if (geoJson != null) {
                val res = JSONObject(geoJson).optJSONArray("results")
                if (res != null && res.length() > 0) {
                    val g = res.getJSONObject(0)
                    lat = g.getDouble("latitude")
                    lon = g.getDouble("longitude")
                    place = listOfNotNull(g.optString("name"), g.optString("country")).filter { it.isNotBlank() }.joinToString(", ")
                }
            }
        } else {
            val ipJson = httpGet("http://ip-api.com/json/?fields=city,country,lat,lon", 3000)
            if (ipJson != null) {
                val j = JSONObject(ipJson)
                if (j.has("lat") && j.has("lon")) {
                    lat = j.getDouble("lat")
                    lon = j.getDouble("lon")
                    place = listOfNotNull(j.optString("city"), j.optString("country")).filter { it.isNotBlank() }.joinToString(", ")
                }
            }
        }

        val wJson = httpGet("https://api.open-meteo.com/v1/forecast?latitude=$lat&longitude=$lon&current=temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code&daily=temperature_2m_max,temperature_2m_min&timezone=auto")
            ?: return ToolOutcome(false, "Couldn't fetch live weather right now.")
        val root = JSONObject(wJson)
        val cur = root.getJSONObject("current")
        val temp = cur.optDouble("temperature_2m").roundToInt()
        val hum = cur.optInt("relative_humidity_2m")
        val wind = cur.optDouble("wind_speed_10m").roundToInt()
        val daily = root.optJSONObject("daily")
        val forecast = ArrayList<Pair<String, String>>()
        if (daily != null) {
            val times = daily.optJSONArray("time")
            val highs = daily.optJSONArray("temperature_2m_max")
            val lows = daily.optJSONArray("temperature_2m_min")
            if (times != null && highs != null && lows != null) {
                for (i in 0 until minOf(3, times.length())) {
                    forecast.add(times.getString(i) to "${lows.getDouble(i).roundToInt()}° / ${highs.getDouble(i).roundToInt()}°C")
                }
            }
        }
        return ToolOutcome(
            ok = true,
            text = "It's currently ${temp}°C in $place with $hum% humidity and ${wind} km/h wind.",
            badges = listOf("🌤️ ${temp}°C"),
            card = RichCardData("weather", place, "Humidity $hum% • Wind $wind km/h", "${temp}°C", items = forecast)
        )
    }

    fun webLookup(query: String): ToolOutcome {
        val slug = URLEncoder.encode(query.trim().replace(" ", "_"), "UTF-8")
        val wiki = httpGet("https://en.wikipedia.org/api/rest_v1/page/summary/$slug")
        if (wiki != null) {
            val j = JSONObject(wiki)
            val extract = j.optString("extract").trim()
            if (extract.isNotEmpty()) {
                val title = j.optString("title", query)
                return ToolOutcome(
                    ok = true,
                    text = extract.take(260),
                    badges = listOf("🔎 Knowledge"),
                    card = RichCardData("knowledge", title, "Wikipedia Summary", body = extract.take(420))
                )
            }
        }
        return ToolOutcome(false, "No instant summary found for '$query'.")
    }

    fun defineWord(word: String): ToolOutcome {
        val w = word.trim().lowercase()
        val json = httpGet("https://api.dictionaryapi.dev/api/v2/entries/en/${URLEncoder.encode(w, "UTF-8")}")
            ?: return ToolOutcome(false, "Couldn't find a definition for '$w'.")
        return try {
            val arr = JSONArray(json)
            val entry = arr.getJSONObject(0)
            val meaning = entry.getJSONArray("meanings").getJSONObject(0)
            val pos = meaning.optString("partOfSpeech", "")
            val def = meaning.getJSONArray("definitions").getJSONObject(0).optString("definition", "")
            ToolOutcome(
                ok = true,
                text = "$w ($pos): $def",
                badges = listOf("📖 Dictionary"),
                card = RichCardData("knowledge", w.replaceFirstChar { it.uppercase() }, pos, body = def)
            )
        } catch (_: Exception) {
            ToolOutcome(false, "Couldn't parse definition for '$w'.")
        }
    }

    fun calculateMath(expr: String): ToolOutcome {
        val clean = expr.lowercase()
            .replace("times", "*").replace("×", "*")
            .replace("divided by", "/").replace("÷", "/")
            .replace("plus", "+").replace("minus", "-")
            .replace(" ", "")

        // Handle "X% of Y"
        val pctMatch = Regex("^(\\d+(?:\\.\\d+)?)%of(\\d+(?:\\.\\d+)?)$").find(clean)
        val result: Double = if (pctMatch != null) {
            pctMatch.groupValues[1].toDouble() / 100.0 * pctMatch.groupValues[2].toDouble()
        } else {
            evalSimpleExpr(clean) ?: return ToolOutcome(false, "Couldn't calculate '$expr'.")
        }

        val pretty = if (result == result.toLong().toDouble()) result.toLong().toString() else String.format(Locale.US, "%.4f", result).trimEnd('0').trimEnd('.')
        return ToolOutcome(
            ok = true,
            text = "$expr = $pretty",
            badges = listOf("🧮 Math"),
            card = RichCardData("metric", "Calculator", expr, pretty)
        )
    }

    private fun evalSimpleExpr(s: String): Double? {
        return try {
            var idx = 0
            fun parseExpr(): Double {
                var v = parseTerm()
                while (idx < s.length && (s[idx] == '+' || s[idx] == '-')) {
                    val op = s[idx++]
                    val r = parseTerm()
                    v = if (op == '+') v + r else v - r
                }
                return v
            }
            fun parseTerm(): Double {
                var v = parsePower()
                while (idx < s.length && (s[idx] == '*' || s[idx] == '/')) {
                    val op = s[idx++]
                    val r = parsePower()
                    v = if (op == '*') v * r else v / r
                }
                return v
            }
            fun parsePower(): Double {
                var v = parseAtom()
                if (idx < s.length && s[idx] == '^') {
                    idx++
                    v = v.pow(parsePower())
                }
                return v
            }
            fun parseAtom(): Double {
                if (idx < s.length && s[idx] == '(') {
                    idx++
                    val v = parseExpr()
                    if (idx < s.length && s[idx] == ')') idx++
                    return v
                }
                if (s.startsWith("sqrt(", idx)) {
                    idx += 5
                    val v = sqrt(parseExpr())
                    if (idx < s.length && s[idx] == ')') idx++
                    return v
                }
                val start = idx
                if (idx < s.length && (s[idx] == '-' || s[idx] == '+')) idx++
                while (idx < s.length && (s[idx].isDigit() || s[idx] == '.')) idx++
                return s.substring(start, idx).toDouble()
            }
            val ans = parseExpr()
            if (idx == s.length) ans else null
        } catch (_: Exception) {
            null
        }
    }

    fun convertUnits(amount: Double, fromRaw: String, toRaw: String): ToolOutcome {
        val f = fromRaw.lowercase().trim()
        val t = toRaw.lowercase().trim()
        // Temperature
        if (f in setOf("c", "celsius") && t in setOf("f", "fahrenheit")) {
            val v = amount * 9.0 / 5.0 + 32.0
            val out = String.format(Locale.US, "%.1f °F", v)
            return ToolOutcome(true, "$amount °C is $out.", listOf("🔄 Convert"), RichCardData("metric", "Unit Converter", "$amount °C → °F", out))
        }
        if (f in setOf("f", "fahrenheit") && t in setOf("c", "celsius")) {
            val v = (amount - 32.0) * 5.0 / 9.0
            val out = String.format(Locale.US, "%.1f °C", v)
            return ToolOutcome(true, "$amount °F is $out.", listOf("🔄 Convert"), RichCardData("metric", "Unit Converter", "$amount °F → °C", out))
        }
        // Length & Weight
        val lengthToMeters = mapOf("m" to 1.0, "km" to 1000.0, "cm" to 0.01, "mm" to 0.001, "mi" to 1609.344, "miles" to 1609.344, "ft" to 0.3048, "feet" to 0.3048, "in" to 0.0254, "inches" to 0.0254)
        if (f in lengthToMeters && t in lengthToMeters) {
            val v = amount * lengthToMeters[f]!! / lengthToMeters[t]!!
            val out = String.format(Locale.US, "%.2f %s", v, toRaw)
            return ToolOutcome(true, "$amount $fromRaw is $out.", listOf("🔄 Convert"), RichCardData("metric", "Unit Converter", "$amount $fromRaw → $toRaw", out))
        }
        val weightToKg = mapOf("kg" to 1.0, "g" to 0.001, "lb" to 0.453592, "lbs" to 0.453592, "oz" to 0.0283495)
        if (f in weightToKg && t in weightToKg) {
            val v = amount * weightToKg[f]!! / weightToKg[t]!!
            val out = String.format(Locale.US, "%.2f %s", v, toRaw)
            return ToolOutcome(true, "$amount $fromRaw is $out.", listOf("🔄 Convert"), RichCardData("metric", "Unit Converter", "$amount $fromRaw → $toRaw", out))
        }
        // Live Currency (Frankfurter / open.er-api)
        val fromCur = f.uppercase(); val toCur = t.uppercase()
        if (fromCur.length == 3 && toCur.length == 3) {
            val cJson = httpGet("https://open.er-api.com/v6/latest/$fromCur")
            if (cJson != null) {
                val rates = JSONObject(cJson).optJSONObject("rates")
                if (rates != null && rates.has(toCur)) {
                    val v = amount * rates.getDouble(toCur)
                    val out = String.format(Locale.US, "%.2f %s", v, toCur)
                    return ToolOutcome(true, "$amount $fromCur is $out.", listOf("💱 Currency"), RichCardData("metric", "Currency Converter", "$amount $fromCur → $toCur", out))
                }
            }
        }
        return ToolOutcome(false, "Couldn't convert $amount $fromRaw to $toRaw.")
    }

    fun getWorldClock(city: String): ToolOutcome {
        val map = mapOf(
            "manila" to "Asia/Manila", "philippines" to "Asia/Manila", "tokyo" to "Asia/Tokyo", "japan" to "Asia/Tokyo",
            "new york" to "America/New_York", "london" to "Europe/London", "paris" to "Europe/Paris",
            "los angeles" to "America/Los_Angeles", "singapore" to "Asia/Singapore", "seoul" to "Asia/Seoul",
            "sydney" to "Australia/Sydney", "dubai" to "Asia/Dubai", "india" to "Asia/Kolkata"
        )
        val zid = map[city.lowercase().trim()] ?: return ToolOutcome(false, "I don't have a timezone shortcut for '$city' yet.")
        val now = ZonedDateTime.now(ZoneId.of(zid))
        val timeStr = now.format(DateTimeFormatter.ofPattern("h:mm a"))
        val dateStr = now.format(DateTimeFormatter.ofPattern("EEE, MMM d"))
        return ToolOutcome(
            ok = true,
            text = "It's $timeStr in ${city.replaceFirstChar { it.uppercase() }} ($dateStr).",
            badges = listOf("🌍 $timeStr"),
            card = RichCardData("metric", "World Clock • ${city.replaceFirstChar { it.uppercase() }}", "$dateStr ($zid)", timeStr)
        )
    }

    fun flipCoinOrDice(mode: String, sides: Int = 6): ToolOutcome {
        return when (mode) {
            "coin" -> {
                val r = if (Random.nextBoolean()) "Heads" else "Tails"
                ToolOutcome(true, "It landed on $r!", listOf("🪙 $r"), RichCardData("metric", "Coin Flip", "50/50 toss", r))
            }
            "dice" -> {
                val r = Random.nextInt(1, maxOf(2, sides) + 1)
                ToolOutcome(true, "You rolled a $r!", listOf("🎲 $r"), RichCardData("metric", "D$sides Roll", "1 to $sides", r.toString()))
            }
            else -> {
                val r = Random.nextInt(1, 101)
                ToolOutcome(true, "Your random number is $r.", listOf("🎯 $r"), RichCardData("metric", "Random Number", "1 to 100", r.toString()))
            }
        }
    }

    fun tellJoke(): ToolOutcome {
        val jokes = listOf(
            "Why do programmers prefer dark mode? Because light attracts bugs!",
            "Why did the neural network go to therapy? Too many deep layers of unresolved issues.",
            "What's a computer's favorite snack? Microchips!",
            "Why was the smartphone wearing glasses? It lost its contacts!"
        )
        val j = jokes[Random.nextInt(jokes.size)]
        return ToolOutcome(true, j, listOf("😄 Joke"))
    }
}
