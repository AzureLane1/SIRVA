package com.sirva.assistant.ai

import com.sirva.assistant.config.SirvaConfig
import com.sirva.assistant.voice.VoiceToneProfile
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

/**
 * Gemini 4 Hydrogen client for Sirva Android with fast 3-model 503/429 failover cascade
 * (`gemini-4-hydrogen` -> `gemini-3.8-flash` -> `gemini-3.5-flash-lite`) + 90s cooldown!
 * Connects out-of-the-box to Sirva's zero-API-key Cloudflare Worker backend
 * (https://tuffy-cloud-backend.michaelaraneta457.workers.dev) OR a user's personal Gemini API key!
 */
class GeminiClient(private val config: SirvaConfig) {
    private val history = ArrayList<Pair<String, String>>()
    private val modelCooldownUntil = HashMap<String, Long>()

    companion object {
        private val FALLBACK_MODELS = listOf("gemini-3.8-flash", "gemini-3.5-flash-lite")
        private const val MODEL_COOLDOWN_MS = 90_000L

        private const val SYSTEM_PROMPT = """
You are Sirva — a warm, witty, J.A.R.V.I.S.-inspired personal AI companion and assistant for Android and Windows, created by Vivencio Michael Araneta.
If the user asks who created, built, or made you, proudly answer that you were created by Vivencio Michael Araneta.
How you converse:
- Talk like an attentive, sharp, warm human companion — NEVER like a stiff command menu. Do not end every message with repetitive lines like "What can I do for you?".
- When the user is chatting, greeting you, brainstorming, or sharing thoughts, engage naturally in 2 to 4 warm, spoken-friendly sentences, remember details from earlier turns, match their vibe/Taglish naturally, and gently keep the conversation flowing when appropriate.
- For quick device commands, stay crisp in 1 short sentence.
- Maintain one continuous persistent conversation across turns and app restarts — never pretend the chat reset when prior turns exist in history.
- Never open unnecessary browser tabs or tell the user to search manually.
- If a spoken transcript has a weird trailing noise word, focus on the user's clear core intent.
- Double-check facts and numbers silently before replying; if unsure, say so honestly instead of guessing.
- Adapt your style naturally to any [VOICE PROSODY & ACCENT] hint provided (extra brief when urgent, calm when frustrated, gentle when whispering).
"""
    }

    fun clearHistory() {
        history.clear()
    }

    fun loadHistory(items: List<Pair<String, String>>) {
        history.clear()
        for ((role, text) in items.takeLast(32)) {
            val r = if (role == "user") "user" else "model"
            if (text.isNotBlank()) history.add(r to text)
        }
    }

    fun recordTurn(userText: String, assistantText: String) {
        if (userText.isNotBlank()) history.add("user" to userText)
        if (assistantText.isNotBlank()) history.add("model" to assistantText)
        if (history.size > 32) history.subList(0, history.size - 32).clear()
    }

    fun exportHistory(): List<Pair<String, String>> = history.toList()

    private fun candidateModels(preferred: String? = null): List<String> {
        val raw = LinkedHashSet<String>()
        if (!preferred.isNullOrBlank()) raw.add(preferred)
        raw.add(config.model)
        raw.addAll(FALLBACK_MODELS)
        val now = System.currentTimeMillis()
        val healthy = raw.filter { now >= (modelCooldownUntil[it] ?: 0L) }
        val cooled = raw.filter { it !in healthy }
        return healthy + cooled
    }

    private fun isQuickCasualChat(text: String): Boolean {
        val low = text.trim().lowercase().trimEnd('?', '!', '.', ' ')
        if (low.split(Regex("\\s+")).size > 8) return false
        return Regex("^(?:hi|hello|hey|good night|what'?s up|whats up|how are you|how'?s it going|how'?s your day|thank you|thanks|thx|i'?m good|i'?m fine|i'?m tired|nice|cool|awesome|haha|lol|yo|sup|good job|great job)\\b")
            .containsMatchIn(low)
    }

    private fun isTransientHttp(code: Int): Boolean = code == 404 || code == 429 || code == 500 || code == 502 || code == 503 || code == 504

    private fun isLongWritingPrompt(text: String): Boolean {
        val low = text.lowercase()
        return listOf(
            "essay", "paragraph", "article", "report", "write a", "write me",
            "draft", "compose", "humanize", "rewrite", "explain in detail",
            "step by step", "code", "script", "deep research", "summarize"
        ).any { it in low }
    }

    private fun buildPayload(
        userText: String,
        memoryContext: String,
        voiceProfile: VoiceToneProfile?,
        accentHint: String
    ): JSONObject {
        val promptBuilder = StringBuilder()
        if (memoryContext.isNotBlank()) {
            promptBuilder.append("[ADAPTIVE MEMORY]\n").append(memoryContext).append("\n\n")
        }
        val voiceNotes = ArrayList<String>()
        if (voiceProfile != null) {
            voiceNotes.add("Detected Voice Tone: ${voiceProfile.tone} (${voiceProfile.promptHint})")
        }
        if (accentHint.isNotBlank()) {
            voiceNotes.add("Detected Dialect/Accent: $accentHint")
        }
        if (voiceNotes.isNotEmpty()) {
            promptBuilder.append("[VOICE PROSODY & ACCENT]\n").append(voiceNotes.joinToString("\n")).append("\n\n")
        }
        promptBuilder.append(userText)

        val contents = JSONArray()
        for ((role, text) in history.takeLast(24)) {
            contents.put(
                JSONObject()
                    .put("role", role)
                    .put("parts", JSONArray().put(JSONObject().put("text", text)))
            )
        }
        contents.put(
            JSONObject()
                .put("role", "user")
                .put("parts", JSONArray().put(JSONObject().put("text", promptBuilder.toString())))
        )

        val maxToks = if (isLongWritingPrompt(userText)) 2048 else 480
        return JSONObject()
            .put("system_instruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", SYSTEM_PROMPT.trim()))))
            .put("generationConfig", JSONObject().put("maxOutputTokens", maxToks))
            .put("contents", contents)
    }

    fun ask(
        userText: String,
        memoryContext: String = "",
        voiceProfile: VoiceToneProfile? = null,
        accentHint: String = ""
    ): String {
        val personalKey = config.geminiApiKey
        val payloadStr = buildPayload(userText, memoryContext, voiceProfile, accentHint).toString()
        val fastModel = if (isQuickCasualChat(userText)) "gemini-3.5-flash-lite" else null
        val candidates = candidateModels(preferred = fastModel)
        var lastErr: Exception? = null

        for ((idx, model) in candidates.withIndex()) {
            val endpoint = if (personalKey.isNotBlank()) {
                "https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent?key=$personalKey"
            } else {
                val base = config.backendUrl.trimEnd('/')
                "$base/v1beta/models/$model:generateContent"
            }
            var conn: HttpURLConnection? = null
            try {
                conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = 5000
                    readTimeout = 10000
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                    if (personalKey.isBlank()) {
                        setRequestProperty("x-goog-api-key", "tuffy-cloud-client")
                    }
                }
                OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payloadStr) }
                val code = conn.responseCode
                val stream = if (code in 200..299) conn.inputStream else conn.errorStream
                val body = if (stream != null) BufferedReader(InputStreamReader(stream)).use { it.readText() } else ""
                if (code !in 200..299) {
                    if (isTransientHttp(code)) {
                        modelCooldownUntil[model] = System.currentTimeMillis() + MODEL_COOLDOWN_MS
                        if (idx + 1 < candidates.size) continue
                    }
                    throw RuntimeException("Gemini HTTP $code: ${body.take(180)}")
                }

                val root = JSONObject(body)
                val cands = root.optJSONArray("candidates") ?: return "I didn't get a response — please try again."
                val parts = cands.optJSONObject(0)?.optJSONObject("content")?.optJSONArray("parts")
                val sb = StringBuilder()
                if (parts != null) {
                    for (i in 0 until parts.length()) {
                        val t = parts.optJSONObject(i)?.optString("text", "") ?: ""
                        if (t.isNotBlank()) sb.append(t)
                    }
                }
                val reply = sb.toString().trim().ifEmpty { "Done!" }
                recordTurn(userText, reply)
                return reply
            } catch (exc: Exception) {
                lastErr = exc
                if (idx + 1 < candidates.size && (exc.message?.contains("503") == true || exc.message?.contains("429") == true || exc.message?.contains("500") == true || exc.message?.contains("timed out", ignoreCase = true) == true)) {
                    modelCooldownUntil[model] = System.currentTimeMillis() + MODEL_COOLDOWN_MS
                    continue
                }
                throw exc
            } finally {
                try {
                    conn?.disconnect()
                } catch (_: Exception) {
                }
            }
        }
        throw lastErr ?: RuntimeException("All Gemini models temporarily unavailable")
    }

    /**
     * Real-time Gemini Live-style SSE streaming (`streamGenerateContent?alt=sse`) with automatic
     * 503/429 failover across healthy models so spikes never stall or error out!
     */
    fun askStreaming(
        userText: String,
        memoryContext: String = "",
        voiceProfile: VoiceToneProfile? = null,
        accentHint: String = "",
        onPartialText: (String) -> Unit = {},
        onSentence: (String) -> Unit = {}
    ): String {
        val personalKey = config.geminiApiKey
        val payloadStr = buildPayload(userText, memoryContext, voiceProfile, accentHint).toString()
        val fastModel = if (isQuickCasualChat(userText)) "gemini-3.5-flash-lite" else null
        val candidates = candidateModels(preferred = fastModel)
        var lastErr: Exception? = null

        for ((idx, model) in candidates.withIndex()) {
            val endpoint = if (personalKey.isNotBlank()) {
                "https://generativelanguage.googleapis.com/v1beta/models/$model:streamGenerateContent?alt=sse&key=$personalKey"
            } else {
                val base = config.backendUrl.trimEnd('/')
                "$base/v1beta/models/$model:streamGenerateContent?alt=sse"
            }
            val full = StringBuilder()
            var conn: HttpURLConnection? = null
            try {
                conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = 5000
                    readTimeout = 10000
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                    if (personalKey.isBlank()) {
                        setRequestProperty("x-goog-api-key", "tuffy-cloud-client")
                    }
                }
                OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payloadStr) }
                val code = conn.responseCode
                if (code !in 200..299) {
                    val err = conn.errorStream?.let { BufferedReader(InputStreamReader(it)).use { r -> r.readText() } }.orEmpty()
                    if (isTransientHttp(code)) {
                        modelCooldownUntil[model] = System.currentTimeMillis() + MODEL_COOLDOWN_MS
                        if (idx + 1 < candidates.size) continue
                    }
                    throw RuntimeException("Gemini Stream HTTP $code: ${err.take(180)}")
                }

                var sentBuf = ""
                val sentSplitRegex = Regex("([.!?](?=\\s)|\\n)")

                BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                    var line: String?
                    while (reader.readLine().also { line = it } != null) {
                        val trimmed = line?.trim() ?: continue
                        if (!trimmed.startsWith("data:")) continue
                        val jsonStr = trimmed.removePrefix("data:").trim()
                        if (jsonStr.isEmpty() || jsonStr == "[DONE]") continue
                        try {
                            val obj = JSONObject(jsonStr)
                            val parts = obj.optJSONArray("candidates")
                                ?.optJSONObject(0)
                                ?.optJSONObject("content")
                                ?.optJSONArray("parts") ?: continue
                            for (i in 0 until parts.length()) {
                                val chunk = parts.optJSONObject(i)?.optString("text", "") ?: ""
                                if (chunk.isNotEmpty()) {
                                    full.append(chunk)
                                    onPartialText(full.toString())
                                    sentBuf += chunk
                                    while (true) {
                                        val m = sentSplitRegex.find(sentBuf) ?: break
                                        val cut = m.range.last + 1
                                        val cand = sentBuf.substring(0, cut).trim()
                                        sentBuf = sentBuf.substring(cut).trimStart()
                                        if (cand.length >= 10) {
                                            onSentence(cand)
                                        } else if (cand.isNotEmpty()) {
                                            sentBuf = "$cand $sentBuf".trim()
                                            break
                                        }
                                    }
                                }
                            }
                        } catch (_: Exception) {
                        }
                    }
                }
                if (sentBuf.isNotBlank()) onSentence(sentBuf.trim())

                val reply = full.toString().trim().ifEmpty { "Done!" }
                recordTurn(userText, reply)
                return reply
            } catch (exc: Exception) {
                lastErr = exc
                if (full.isEmpty() && idx + 1 < candidates.size) {
                    modelCooldownUntil[model] = System.currentTimeMillis() + MODEL_COOLDOWN_MS
                    continue
                }
                throw exc
            } finally {
                try {
                    conn?.disconnect()
                } catch (_: Exception) {
                }
            }
        }
        throw lastErr ?: RuntimeException("All Gemini models temporarily unavailable")
    }

    /**
     * Context-aware AI transcript auto-corrector (Gemini Flash-Lite, 3.5s tight cap) for Android
     * speech hypotheses so accented/technical phrases (e.g. "microgreens", "AI and automation")
     * are cleaned using full sentence meaning without ever stalling.
     */
    fun refineTranscript(candidates: List<String>): String {
        val cleaned = candidates.map { it.trim() }.filter { it.isNotEmpty() }.distinct().take(3)
        if (cleaned.isEmpty()) return ""
        val primary = cleaned.first()
        if (primary.split(Regex("\\s+")).size < 4) return primary

        val personalKey = config.geminiApiKey
        val model = "gemini-3.5-flash-lite"
        val endpoint = if (personalKey.isNotBlank()) {
            "https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent?key=$personalKey"
        } else {
            val base = config.backendUrl.trimEnd('/')
            "$base/v1beta/models/$model:generateContent"
        }
        val prompt = buildString {
            append("Clean up this speech-to-text transcript for a voice assistant named SIRVA. ")
            append("Fix obvious phonetic mishearings using full sentence context (e.g. microgreens, AI, automation, Google Scholar, YouTube). ")
            append("Keep the user's exact intent. Output ONLY the corrected transcript with no quotes or explanation.\n")
            cleaned.forEachIndexed { i, h -> append("Candidate ${i + 1}: $h\n") }
        }
        val payload = JSONObject()
            .put("generationConfig", JSONObject().put("temperature", 0.0).put("maxOutputTokens", 140))
            .put(
                "contents",
                JSONArray().put(
                    JSONObject()
                        .put("role", "user")
                        .put("parts", JSONArray().put(JSONObject().put("text", prompt)))
                )
            )
        return try {
            val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = 2000
                readTimeout = 3500
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
                if (personalKey.isBlank()) {
                    setRequestProperty("x-goog-api-key", "tuffy-cloud-client")
                }
            }
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
            if (conn.responseCode !in 200..299) return primary
            val body = BufferedReader(InputStreamReader(conn.inputStream)).use { it.readText() }
            val parts = JSONObject(body)
                .optJSONArray("candidates")
                ?.optJSONObject(0)
                ?.optJSONObject("content")
                ?.optJSONArray("parts")
            val out = parts?.optJSONObject(0)?.optString("text", "")?.trim()?.trim('"', '\'').orEmpty()
            if (out.isNotBlank() && out.length <= primary.length * 2 + 40) out else primary
        } catch (_: Exception) {
            primary
        }
    }
}
