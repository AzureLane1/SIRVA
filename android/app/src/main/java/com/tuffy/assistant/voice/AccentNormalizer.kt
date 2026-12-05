package com.tuffy.assistant.voice

/**
 * Multi-accent & Taglish phonetic normalizer mirroring Windows tuffy/voice/accent.py.
 */
data class AccentResult(
    val original: String,
    val normalized: String,
    val accentHint: String = ""
)

object AccentNormalizer {
    private val wakePatterns = listOf(
        Regex("\\b(?:hey|hay|hi|ok|okay)\\s+(?:serva|silva|sirba|cerva|surva|sirvah|sir\\s+va)\\b", RegexOption.IGNORE_CASE) to "hey sirva",
        Regex("\\b(?:serva|silva|sirba|cerva|surva|sirvah)\\b", RegexOption.IGNORE_CASE) to "sirva",
        Regex("\\b(?:hey|hay|hi|ok|okay)\\s+(?:taffy|toffee|toughie|teffy|taffi|tufi|tofi|tophi|daffy|duffy|puffy)\\b", RegexOption.IGNORE_CASE) to "hey tuffy",
        Regex("\\b(?:taffy|toffee|toughie|teffy|taffi|tufi|tofi|tophi)\\b", RegexOption.IGNORE_CASE) to "tuffy"
    )

    private val commandPatterns = listOf(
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
        val m = Regex("^(?:hey|hi|hello|ok|okay)?\\s*(?:sirva|tuffy)\\b[,\\s]*(.*)$", RegexOption.IGNORE_CASE).find(norm)
        return if (m != null) {
            Pair(true, m.groupValues[1].trim())
        } else {
            Pair(false, "")
        }
    }
}
