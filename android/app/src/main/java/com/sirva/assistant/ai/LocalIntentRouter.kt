package com.sirva.assistant.ai

import com.sirva.assistant.config.SirvaConfig
import com.sirva.assistant.memory.AdaptiveMemory
import com.sirva.assistant.memory.CloudSyncManager
import com.sirva.assistant.tools.AndroidDeviceTools
import com.sirva.assistant.tools.RichCardData
import com.sirva.assistant.tools.SiriTools
import com.sirva.assistant.tools.ToolOutcome
import com.sirva.assistant.voice.AccentNormalizer

data class RouteResult(
    val handled: Boolean,
    val text: String,
    val badges: List<String> = emptyList(),
    val card: RichCardData? = null
)

/**
 * Ultra-fast (<25ms) Local + Offline Intent Router for Sirva Android.
 * Mirrors Windows sirva/ai/local_router.py with full Siri cards, Smart Modes ON/OFF,
 * Android hardware controls, Sticky Notes, Online ML intent classifier, and Google Drive sync!
 */
class LocalIntentRouter(
    private val device: AndroidDeviceTools,
    private val memory: AdaptiveMemory,
    private val cloudSync: CloudSyncManager,
    private val config: SirvaConfig
) {
    private fun wrap(o: ToolOutcome) = RouteResult(true, o.text, o.badges, o.card)

    fun handle(rawInput: String, fastPath: Boolean = true): RouteResult {
        val norm = AccentNormalizer.normalize(rawInput, includeWake = false).normalized
        if (norm.isBlank()) return RouteResult(false, "")

        val cleaned = norm.lowercase()
            .replace(Regex("^(?:please|can you|could you|hey sirva|sirva|serva|silva|sirba)\\s*,?\\s*"), "")
            .trim()
        val noQ = cleaned.trimEnd('?', '!', '.', ' ')

        // In fastPath mode (online), never hijack multi-step / comma-chained / creative writing prompts!
        if (fastPath) {
            if (Regex("\\b(?:and\\s+then|then|also)\\b").containsMatchIn(noQ)) {
                return RouteResult(false, "")
            }
            if (Regex("[;,]\\s*(?:and\\s+)?(?:please\\s+)?(?:open|close|set|turn|dim|mute|unmute|pause|play|write|type|draft|compose|humanize|rewrite|summarize|explain|create|add|make|search|find)\\b").containsMatchIn(noQ)) {
                return RouteResult(false, "")
            }
            if (Regex("\\b(essay|paragraphs?|articles?|poems?|story|stories|humanize|rewrite|rephrase|paraphrase|summarize|brainstorm|compare|analyze|explain\\s+how|explain\\s+why|write\\s+(?:me\\s+)?(?:a|an|the|\\d+))\\b").containsMatchIn(noQ)) {
                return RouteResult(false, "")
            }
        }

        // 1. Creator & greetings (let Gemini converse naturally when online!)
        if (Regex("\\b(who created you|who made you|who built you|your creator|who designed you)\\b").containsMatchIn(cleaned)) {
            return RouteResult(true, "I was created by ${SirvaConfig.CREATOR_NAME}!")
        }
        if (!fastPath && Regex("^(hi|hello|hey|good morning|good afternoon|good evening|good night|what'?s up|how are you)\\b").containsMatchIn(cleaned) && cleaned.split(" ").size <= 5) {
            val reply = when {
                cleaned.startsWith("good night") -> "Good night! Hope you get some solid rest."
                cleaned.startsWith("how are you") -> "I'm doing great right here! How's your day going?"
                else -> "Hey there! Good to hear from you — what's on your mind?"
            }
            return RouteResult(true, reply)
        }
        if (!fastPath && Regex("\\b(thank you|thanks|thx)\\b").containsMatchIn(cleaned) && cleaned.split(" ").size <= 5) {
            return RouteResult(true, "Anytime! Glad I could help — let me know if anything else comes up.")
        }
        if (Regex("\\b(are\\s+you\\s+online|are\\s+you\\s+offline|online\\s+or\\s+offline|offline\\s+or\\s+online)\\b").containsMatchIn(cleaned)) {
            return wrap(device.getNetworkInfo())
        }

        // 2. Siri Fun Utilities
        if (Regex("\\b(flip a coin|toss a coin|heads or tails)\\b").containsMatchIn(cleaned)) {
            return wrap(SiriTools.flipCoinOrDice("coin"))
        }
        Regex("\\broll\\s+(?:a\\s+)?(?:d(\\d+)|di(?:ce|e))\\b").find(cleaned)?.let { m ->
            val sides = m.groupValues[1].toIntOrNull() ?: 6
            return wrap(SiriTools.flipCoinOrDice("dice", sides))
        }
        if (Regex("\\b(random number|pick a number)\\b").containsMatchIn(cleaned)) {
            return wrap(SiriTools.flipCoinOrDice("random"))
        }
        if (Regex("\\b(tell me a joke|tell a joke|make me laugh)\\b").containsMatchIn(cleaned)) {
            return wrap(SiriTools.tellJoke())
        }

        // 3. Flashlight (Android superpower!)
        if (Regex("\\b(flashlight|torch)\\b").containsMatchIn(cleaned)) {
            val off = AdaptiveMemory.isModeDeactivation(cleaned)
            return wrap(device.setFlashlight(!off))
        }

        // 4. Media controls
        if (Regex("\\b(pause|resume|play|stop|next|skip|previous|prev)\\s+(?:the\\s+)?(music|song|track|video|media|spotify)\\b").containsMatchIn(cleaned) ||
            noQ in setOf("pause", "resume", "pause music", "play music", "next song", "skip song", "previous song")
        ) {
            val act = when {
                "next" in cleaned || "skip" in cleaned -> "next"
                "prev" in cleaned || "back" in cleaned -> "previous"
                "stop" in cleaned -> "stop"
                else -> "play"
            }
            return wrap(device.controlMedia(act))
        }

        // 5. News & Weather (native in-app cards!)
        if (Regex("\\b(news|headlines)\\b").containsMatchIn(cleaned) && !Regex("\\b(open|browser|chrome)\\b").containsMatchIn(cleaned)) {
            val topic = noQ.replace(Regex("\\b(show me|give me|get|check|what'?s|the|latest|today'?s|top|news|headlines|about|on|for)\\b"), " ")
                .replace(Regex("\\s+"), " ").trim()
            return wrap(SiriTools.getNews(topic))
        }
        if (Regex("\\b(weather|forecast|temperature|is it raining|will it rain)\\b").containsMatchIn(cleaned)) {
            val mCity = Regex("\\b(?:in|for|at)\\s+([a-zA-Z\\s-]{2,32})$").find(noQ)
            val city = mCity?.groupValues?.get(1)?.replace(Regex("\\b(today|tomorrow|now|outside)\\b"), "")?.trim().orEmpty()
            return wrap(SiriTools.getWeather(city))
        }

        // 6. Dictionary, Converter, Calculator, World Clock
        Regex("^(?:define|definition\\s+of|meaning\\s+of)\\s+([a-zA-Z-]+)$").find(noQ)?.let { m ->
            return wrap(SiriTools.defineWord(m.groupValues[1]))
        }
        Regex("(?:convert\\s+|how\\s+(?:much|many)\\s+(?:is|are)\\s+)?(\\d+(?:\\.\\d+)?)\\s*([a-zA-Z]+)\\s+(?:to|in|into)\\s+([a-zA-Z]+)\\b").find(noQ)?.let { m ->
            if ("brightness" !in cleaned && "volume" !in cleaned && "timer" !in cleaned) {
                val res = SiriTools.convertUnits(m.groupValues[1].toDouble(), m.groupValues[2], m.groupValues[3])
                if (res.ok) return wrap(res)
            }
        }
        val mMath = Regex("^(?:calculate|compute|solve|what'?s|what\\s+is)\\s+([\\d\\s+\\-*/%().^×÷a-z]+)$").find(noQ)
        val mathCand = mMath?.groupValues?.get(1)?.trim() ?: if (Regex("^[\\d.()\\s]+[+\\-*/^×÷%][\\d.()\\s+\\-*/^×÷%a-z]+$").matches(noQ)) noQ else ""
        if (mathCand.isNotEmpty() && Regex("\\d").containsMatchIn(mathCand) && Regex("[+\\-*/^×÷%]|\\b(times|plus|minus|divided by|percent of|sqrt)\\b").containsMatchIn(mathCand)) {
            val res = SiriTools.calculateMath(mathCand)
            if (res.ok) return wrap(res)
        }
        Regex("\\b(?:what(?:'s| is)?\\s+the\\s+time|what\\s+time\\s+is\\s+it|time)\\s+in\\s+([a-zA-Z\\s-]{2,32})$").find(noQ)?.let { m ->
            val res = SiriTools.getWorldClock(m.groupValues[1])
            if (res.ok) return wrap(res)
        }

        // 7. Brightness, Volume, Mute
        if ("brightness" in cleaned) {
            val num = Regex("(\\d{1,3})").find(cleaned)?.groupValues?.get(1)?.toIntOrNull()
            val target = num ?: when {
                "max" in cleaned || "high" in cleaned || "up" in cleaned -> 90
                "low" in cleaned || "dim" in cleaned || "down" in cleaned -> 25
                else -> 60
            }
            return wrap(device.setBrightness(target))
        }
        if (Regex("\\bunmute\\b").containsMatchIn(cleaned)) return wrap(device.setMute(false))
        if (Regex("\\bmute\\b").containsMatchIn(cleaned)) return wrap(device.setMute(true))
        if ("volume" in cleaned) {
            val num = Regex("(\\d{1,3})").find(cleaned)?.groupValues?.get(1)?.toIntOrNull()
            return when {
                num != null -> wrap(device.setVolume(num))
                "up" in cleaned || "high" in cleaned || "max" in cleaned -> wrap(device.adjustVolume(15))
                "down" in cleaned || "low" in cleaned -> wrap(device.adjustVolume(-15))
                else -> wrap(device.setVolume(55))
            }
        }

        // 8. Timers & Alarms
        if ("timer" in cleaned) {
            if (AdaptiveMemory.isModeDeactivation(cleaned)) return wrap(device.cancelTimer())
            Regex("(\\d+(?:\\.\\d+)?)\\s*(minute|min|minutes|mins|second|sec|seconds|hour|hours|hr)").find(cleaned)?.let { m ->
                val v = m.groupValues[1].toDouble()
                val u = m.groupValues[2]
                val mins = when {
                    u.startsWith("h") -> v * 60.0
                    u.startsWith("s") -> v / 60.0
                    else -> v
                }
                return wrap(device.setTimer(mins, "Timer"))
            }
        }
        Regex("\\b(?:set\\s+(?:an?\\s+)?alarm|wake\\s+me\\s+up)\\s+(?:for|at)\\s+(\\d{1,2})(?::(\\d{2}))?\\s*(am|pm)?\\b").find(cleaned)?.let { m ->
            var h = m.groupValues[1].toInt()
            val min = m.groupValues[2].toIntOrNull() ?: 0
            val ap = m.groupValues[3]
            if (ap == "pm" && h < 12) h += 12
            if (ap == "am" && h == 12) h = 0
            return wrap(device.setAlarm(h, min))
        }

        // 9. Smart Mode Presets (BOTH ON and OFF — including "off study mode"!)
        if (Regex("\\b(?:back\\s+to\\s+normal(?:\\s+mode)?|normal\\s+mode|default\\s+mode|(?:turn\\s+off|stop|exit|disable|off)\\s+(?:the\\s+|this\\s+)?mode)\\b").containsMatchIn(noQ)) {
            memory.addTrainingSample(rawInput, "preset_off:")
            return wrap(device.stopPresetMode(""))
        }
        val presets = listOf("study mode", "focus mode", "night mode", "battery saver", "morning routine")
        for (pk in presets) {
            if (pk in noQ) {
                return if (AdaptiveMemory.isModeDeactivation(noQ)) {
                    memory.addTrainingSample(rawInput, "preset_off:$pk")
                    wrap(device.stopPresetMode(pk))
                } else if (Regex("\\btoggle\\b").containsMatchIn(noQ)) {
                    if (device.getActivePreset() == pk) wrap(device.stopPresetMode(pk)) else wrap(device.runPresetMode(pk))
                } else {
                    memory.addTrainingSample(rawInput, "preset:$pk")
                    wrap(device.runPresetMode(pk))
                }
            }
        }
        Regex("^(?:off|turn\\s+off|stop|exit|done(?:\\s+with)?)\\s+(?:the\\s+)?(study|studying|focus|focusing)$").find(noQ)?.let { m ->
            val pk = if (m.groupValues[1].startsWith("stud")) "study mode" else "focus mode"
            return wrap(device.stopPresetMode(pk))
        }

        // 10. Hardware Diagnostics & Google Drive Two-Way Sync
        if (Regex("\\b(battery\\s+health|battery\\s+report|battery|charge|charging)\\b").containsMatchIn(cleaned) && noQ.split(" ").size <= 8) {
            return wrap(device.checkBatteryHealth())
        }
        if (Regex("\\b(system\\s+status|system\\s+info|phone\\s+status|ram\\s+usage|storage\\s+space|check\\s+ram)\\b").containsMatchIn(cleaned)) {
            return wrap(device.getSystemStatus())
        }
        if (Regex("\\b(my\\s+ip|ip\\s+address|wifi\\s+status|network\\s+info|network\\s+status)\\b").containsMatchIn(cleaned)) {
            return wrap(device.getNetworkInfo())
        }
        if (Regex("\\b(google\\s+drive|cloud\\s+sync|sync\\s+(?:my\\s+)?(?:data|memory|sirva|drive|vercel)|backup)\\b").containsMatchIn(cleaned)) {
            val r = cloudSync.syncAll(config.cloudSyncUri, config.backendUrl)
            return RouteResult(true, r.message, listOf(r.badge), RichCardData("metric", "Cloud Sync", if (r.ok) "Vercel Cloud / Drive" else "Setup Needed", if (r.ok) "Synced" else "Setup Needed"))
        }

        // 11. Open ANY Android App (only crisp single app names, never multi-clause commands!)
        Regex("^(?:open|launch|start)\\s+(.+)$").find(noQ)?.let { m ->
            val target = m.groupValues[1].trim()
            if ("," !in target && ";" !in target && target.split(" ").size <= 4) {
                val res = device.openApp(target)
                if (res.ok || !fastPath) return wrap(res)
                return RouteResult(false, "")
            }
        }

        // 12. Time & Sticky Notes & Preferences
        if (Regex("\\b(what time|current time|time is it|what'?s the date|today'?s date)\\b").containsMatchIn(cleaned)) {
            return wrap(device.getCurrentTimeAndDate())
        }
        if ("sticky note" in cleaned || (!fastPath && "note" in cleaned)) {
            if (Regex("\\b(list|show|read)\\b").containsMatchIn(cleaned) && !Regex("\\b(create|add|new|make|place)\\b").containsMatchIn(cleaned)) {
                val notes = memory.listStickyNotes()
                if (notes.isEmpty()) return RouteResult(true, "You don't have any sticky notes yet.")
                val summary = notes.take(6).joinToString("\n") { "• ${it.title}: ${it.content}" }
                return RouteResult(true, "Here are your sticky notes:\n$summary", listOf("📝 ${notes.size} Notes"))
            }
            if (Regex("\\b(create|add|new|make|place|save)\\b").containsMatchIn(cleaned)) {
                val body = if (":" in rawInput) rawInput.substringAfter(":").trim() else rawInput.replace(Regex("^.*?(?:saying|that says|note)\\s*", RegexOption.IGNORE_CASE), "").trim()
                val n = memory.addStickyNote("Sticky Note", body.ifBlank { "To-do item" })
                return RouteResult(true, "Saved sticky note: ${n.content}", listOf("📝 Note Saved"))
            }
        }
        Regex("^remember\\s+(?:that\\s+)?(.+?)\\s+is\\s+(.+)$").find(noQ)?.let { m ->
            memory.savePreference(m.groupValues[1], m.groupValues[2])
            return RouteResult(true, "Got it — I'll remember that ${m.groupValues[1]} is ${m.groupValues[2]}.", listOf("🧠 Remembered"))
        }

        // 13. On-Device Online Intent Classifier (continuously learns!)
        if (!fastPath || (noQ.split(" ").size <= 8 && "," !in noQ)) {
            val (predLabel, _) = memory.predictIntent(noQ, if (fastPath) 0.65 else 0.48)
            if (predLabel != null) {
                when {
                    predLabel.startsWith("preset_off:") -> return wrap(device.stopPresetMode(predLabel.substringAfter(':')))
                    predLabel.startsWith("preset:") -> {
                        val pk = predLabel.substringAfter(':')
                        return if (AdaptiveMemory.isModeDeactivation(noQ)) wrap(device.stopPresetMode(pk)) else wrap(device.runPresetMode(pk))
                    }
                    predLabel == "check_battery_health" -> return wrap(device.checkBatteryHealth())
                    predLabel == "get_system_status" -> return wrap(device.getSystemStatus())
                    predLabel == "get_network_info" -> return wrap(device.getNetworkInfo())
                    predLabel == "get_news" -> return wrap(SiriTools.getNews())
                    predLabel == "get_weather" -> return wrap(SiriTools.getWeather())
                    predLabel == "coin_flip" -> return wrap(SiriTools.flipCoinOrDice("coin"))
                    predLabel == "roll_dice" -> return wrap(SiriTools.flipCoinOrDice("dice"))
                    predLabel == "tell_joke" -> return wrap(SiriTools.tellJoke())
                    predLabel == "get_time" -> return wrap(device.getCurrentTimeAndDate())
                    predLabel == "flashlight_on" -> return wrap(device.setFlashlight(true))
                    predLabel == "flashlight_off" -> return wrap(device.setFlashlight(false))
                }
            }
        }

        if (fastPath) return RouteResult(false, "")

        // 14. Offline Knowledge Lookup fallback
        Regex("^(?:who\\s+is|what\\s+is|tell\\s+me\\s+about|look\\s+up|explain)\\s+(?:a\\s+|an\\s+|the\\s+)?(.+)$").find(noQ)?.let { m ->
            val res = SiriTools.webLookup(m.groupValues[1])
            if (res.ok) return wrap(res)
        }

        return RouteResult(
            false,
            "I'm currently offline — I can still open any app, control brightness, volume, flashlight, media, timers, alarms, Smart Modes, sticky notes, math, and check battery or system status!"
        )
    }
}
