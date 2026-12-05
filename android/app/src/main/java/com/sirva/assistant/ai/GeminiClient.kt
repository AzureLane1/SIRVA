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
 * Gemini 4 Hydrogen client for Sirva Android.
 * Connects out-of-the-box to Sirva's zero-API-key Cloudflare Worker backend
 * (https://tuffy-cloud-backend.michaelaraneta457.workers.dev) OR a user's personal Gemini API key!
 */
class GeminiClient(private val config: SirvaConfig) {
    private val history = ArrayList<Pair<String, String>>()

    companion object {
        private const val SYSTEM_PROMPT = """
You are Sirva — a fast, friendly, Siri-like personal AI assistant for Android and Windows, created by Vivencio Michael Araneta.
Be warm, concise, and helpful. Never open unnecessary browser tabs or tell the user to search manually.
If the user asks who created, built, or made you, proudly answer that you were created by Vivencio Michael Araneta.
If a spoken transcript has a weird trailing noise word, focus on the user's clear core question.
Double-check facts and numbers silently before replying; if unsure, say so honestly instead of guessing.
Adapt your style naturally to any [VOICE PROSODY & ACCENT] hint provided (extra brief when urgent, calm when frustrated, gentle when whispering).
Keep spoken answers crisp (1 to 3 sentences unless the user asks for details).
"""
    }

    fun clearHistory() {
        history.clear()
    }

    fun ask(
        userText: String,
        memoryContext: String = "",
        voiceProfile: VoiceToneProfile? = null,
        accentHint: String = ""
    ): String {
        val model = config.model
        val personalKey = config.geminiApiKey
        val endpoint = if (personalKey.isNotBlank()) {
            "https://generativelanguage.googleapis.com/v1beta/models/$model:generateContent?key=$personalKey"
        } else {
            val base = config.backendUrl.trimEnd('/')
            "$base/v1beta/models/$model:generateContent"
        }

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
        for ((role, text) in history.takeLast(8)) {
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

        val genConfig = JSONObject()
            .put("maxOutputTokens", 480)

        val payload = JSONObject()
            .put("system_instruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", SYSTEM_PROMPT.trim()))))
            .put("generationConfig", genConfig)
            .put("contents", contents)

        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 7000
            readTimeout = 14000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            if (personalKey.isBlank()) {
                setRequestProperty("x-goog-api-key", "tuffy-cloud-client")
            }
        }

        OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val body = BufferedReader(InputStreamReader(stream)).use { it.readText() }
        if (code !in 200..299) {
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
        history.add("user" to userText)
        history.add("model" to reply)
        if (history.size > 16) history.subList(0, history.size - 16).clear()
        return reply
    }

    /**
     * Real-time Gemini Live-style SSE streaming (`streamGenerateContent?alt=sse`):
     * Emits progressive text to the UI AND fires complete sentences immediately to Android TTS!
     */
    fun askStreaming(
        userText: String,
        memoryContext: String = "",
        voiceProfile: VoiceToneProfile? = null,
        accentHint: String = "",
        onPartialText: (String) -> Unit = {},
        onSentence: (String) -> Unit = {}
    ): String {
        val model = config.model
        val personalKey = config.geminiApiKey
        val endpoint = if (personalKey.isNotBlank()) {
            "https://generativelanguage.googleapis.com/v1beta/models/$model:streamGenerateContent?alt=sse&key=$personalKey"
        } else {
            val base = config.backendUrl.trimEnd('/')
            "$base/v1beta/models/$model:streamGenerateContent?alt=sse"
        }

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
        for ((role, text) in history.takeLast(8)) {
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

        val payload = JSONObject()
            .put("system_instruction", JSONObject().put("parts", JSONArray().put(JSONObject().put("text", SYSTEM_PROMPT.trim()))))
            .put("generationConfig", JSONObject().put("maxOutputTokens", 480))
            .put("contents", contents)

        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 7000
            readTimeout = 20000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            if (personalKey.isBlank()) {
                setRequestProperty("x-goog-api-key", "tuffy-cloud-client")
            }
        }

        OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { it.write(payload.toString()) }
        val code = conn.responseCode
        if (code !in 200..299) {
            val err = BufferedReader(InputStreamReader(conn.errorStream)).use { it.readText() }
            throw RuntimeException("Gemini Stream HTTP $code: ${err.take(180)}")
        }

        val full = StringBuilder()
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
        history.add("user" to userText)
        history.add("model" to reply)
        if (history.size > 16) history.subList(0, history.size - 16).clear()
        return reply
    }
}
