package com.sirva.assistant.voice

/**
 * Multi-accent & Taglish phonetic normalizer mirroring Windows sirva/voice/accent.py.
 */
data class AccentResult(
    val original: String,
    val normalized: String,
    val accentHint: String = ""
)

object AccentNormalizer {
    private val wakePatterns = listOf(
        Regex("\\b(?:hey|hay|hi|ok|okay)\\s+(?:serva|silva|sirba|cerva|surva|sirvah|servah|zirva|zurva|selva|salva|sirfa|serfa|sir\\s+va|sir\\s+ba|siri\\s+va)\\b", RegexOption.IGNORE_CASE) to "hey sirva",
        Regex("\\b(?:serva|silva|sirba|cerva|surva|sirvah|servah|zirva|zurva|selva|salva|sirfa|serfa|sir\\s+va|sir\\s+ba|siri\\s+va)\\b", RegexOption.IGNORE_CASE) to "sirva"
    )

    private val confusedWakeTokens = setOf(
        "sarah", "sara", "sera", "sira", "sierra", "servo", "server", "silver",
        "shiva", "surfer", "syria", "cira"
    )
    private val commandStarters = setOf(
        "open", "close", "check", "run", "show", "tell", "what", "what's", "who",
        "when", "where", "how", "set", "turn", "dim", "mute", "volume", "brightness",
        "battery", "weather", "news", "time", "date", "system", "diagnostics", "play",
        "pause", "search", "find", "scan", "sync", "help", "toggle", "activate", "off",
        "buksan", "isara", "patayin", "anong", "kamusta", "lakasan", "hinaan"
    )

    private val commandPatterns = listOf(
        // Common ASR mishearings of everyday open/app/site commands
        Regex("^oh\\s+(?:you\\s+choose|you\\s+tube|your\\s+tube|youtube)\\b", RegexOption.IGNORE_CASE) to "open youtube",
        Regex("^(?:open|hope\\s+and|up\\s+and|o\\s+pen)\\s+(?:you\\s+choose|you\\s+tube|your\\s+tube|you\\s+to|you\\s+too|youtube)\\b", RegexOption.IGNORE_CASE) to "open youtube",
        Regex("^(?:hope\\s+and|up\\s+and|o\\s+pen)\\s+", RegexOption.IGNORE_CASE) to "open ",
        Regex("\\byou\\s+tube\\b", RegexOption.IGNORE_CASE) to "youtube",
        Regex("\\bspot\\s+if\\s+i\\b", RegexOption.IGNORE_CASE) to "spotify",
        Regex("\\bpower\\s+point\\b", RegexOption.IGNORE_CASE) to "powerpoint",
        Regex("\\bnote\\s+pad\\b", RegexOption.IGNORE_CASE) to "notepad",
        Regex("\\bthis\\s+cord\\b", RegexOption.IGNORE_CASE) to "discord",
        Regex("\\brow\\s+blocks\\b", RegexOption.IGNORE_CASE) to "roblox",
        Regex("\\bwhat'?s\\s+app\\b", RegexOption.IGNORE_CASE) to "whatsapp",
        Regex("\\bgoogle\\s+comb\\b", RegexOption.IGNORE_CASE) to "google chrome",
        Regex("\\b(?:michael\\s+greens?|my\\s+core\\s+group|my\\s+core\\s+greens?|micro\\s+greens?)\\b", RegexOption.IGNORE_CASE) to "microgreens",
        Regex("\\ba\\s+i\\b", RegexOption.IGNORE_CASE) to "AI",
        Regex("\\bjournal\\s+cloud\\s+or\\b", RegexOption.IGNORE_CASE) to "journal platform",
        Regex("\\b(?:turn\\s+op|switch\\s+op)\\b", RegexOption.IGNORE_CASE) to "turn off",
        Regex("^op\\s+(study|focus|night|presentation|battery)\\s+mode\\b", RegexOption.IGNORE_CASE) to "off $1 mode",
        Regex("\\bstady\\s+mode\\b", RegexOption.IGNORE_CASE) to "study mode",
        Regex("\\bfokos\\s+mode\\b", RegexOption.IGNORE_CASE) to "focus mode",
        Regex("\\bbatery\\b", RegexOption.IGNORE_CASE) to "battery",
        Regex("\\bbritness\\b", RegexOption.IGNORE_CASE) to "brightness",
        Regex("\\bvolyum\\b", RegexOption.IGNORE_CASE) to "volume",
        Regex("\\bweder\\b", RegexOption.IGNORE_CASE) to "weather",
        Regex("^(?:buksan|paki[\\s-]?buksan)\\s+(?:ang\\s+|yung\\s+)?", RegexOption.IGNORE_CASE) to "open ",
        Regex("^(?:patayin|paki[\\s-]?patay)\\s+(?:ang\\s+|yung\\s+)?", RegexOption.IGNORE_CASE) to "turn off ",
        Regex("\\b(?:anong\\s+oras\\s+na|ano\\s+oras\\s+na)\\b", RegexOption.IGNORE_CASE) to "what time is it",
        Regex("\\b(?:kamusta|kumusta)\\s+(?:ang\\s+|yung\\s+)?battery\\b", RegexOption.IGNORE_CASE) to "check battery health",
        Regex("\\b(?:lakasan)\\s+(?:ang\\s+|yung\\s+)?volume\\b", RegexOption.IGNORE_CASE) to "volume up",
        Regex("\\b(?:hinaan)\\s+(?:ang\\s+|yung\\s+)?volume\\b", RegexOption.IGNORE_CASE) to "volume down",
        Regex("\\b(?:hinaan|babaan)\\s+(?:ang\\s+|yung\\s+)?brightness\\b", RegexOption.IGNORE_CASE) to "brightness down",
        Regex("\\b(?:taasan|lakasan)\\s+(?:ang\\s+|yung\\s+)?brightness\\b", RegexOption.IGNORE_CASE) to "brightness up",
        Regex("\\b(?:torch)\\b", RegexOption.IGNORE_CASE) to "flashlight",
        Regex("\\b(?:whats|wat's|wats)\\b", RegexOption.IGNORE_CASE) to "what's"
    )

    private val accentHints = listOf(
        Regex("\\b(?:po|naman|lang|buksan|patayin|kamusta|kumusta|anong|yung|paki)\\b", RegexOption.IGNORE_CASE) to "Filipino / Taglish English",
        Regex("\\b(?:cheers|mate|colour|maximise|minimise|fortnight)\\b", RegexOption.IGNORE_CASE) to "British / Australian English",
        Regex("\\b(?:kindly|prepone|do the needful|yaar|bhai)\\b", RegexOption.IGNORE_CASE) to "Indian English"
    )

    fun normalize(text: String, includeWake: Boolean = true): AccentResult {
        val raw = text.trim()
        if (raw.isEmpty()) return AccentResult("", "", "")

        var hint = ""
        for ((pat, label) in accentHints) {
            if (pat.containsMatchIn(raw)) {
                hint = label
                break
            }
        }

        var out = raw
        if (includeWake) {
            for ((pat, repl) in wakePatterns) {
                out = pat.replace(out, repl)
            }
        }
        for ((pat, repl) in commandPatterns) {
            out = pat.replace(out, repl)
        }
        out = out.replace(Regex("\\s+"), " ").trim()
        return AccentResult(raw, out, hint)
    }

    fun isWakePhrase(text: String): Pair<Boolean, String> {
        val norm = normalize(text, includeWake = true).normalized
        val m = Regex("^(?:hey|hi|hello|ok|okay|yo)?\\s*(?:sirva)\\b[,\\s]*(.*)$", RegexOption.IGNORE_CASE).find(norm)
        if (m != null) {
            return Pair(true, m.groupValues[1].trim())
        }
        // Context-aware check for common ASR misrecognitions when calling SIRVA (e.g. "sarah", "hey sara", "sierra open chrome")
        val cm = Regex("^(hey|hi|hello|ok|okay|yo)?[,\\s]*([a-z]+)\\b[,\\s]*(.*)$", RegexOption.IGNORE_CASE).find(norm.trim())
        if (cm != null) {
            val hasPrefix = cm.groupValues[1].isNotBlank()
            val tok = cm.groupValues[2].lowercase()
            val rest = cm.groupValues[3].trim()
            if (tok in confusedWakeTokens) {
                val nextWord = rest.split(Regex("\\s+")).firstOrNull()?.lowercase()?.trim(',', '.', '!', '?').orEmpty()
                if (rest.isEmpty() || hasPrefix || nextWord in commandStarters) {
                    return Pair(true, rest)
                }
            }
        }
        return Pair(false, "")
    }
}
