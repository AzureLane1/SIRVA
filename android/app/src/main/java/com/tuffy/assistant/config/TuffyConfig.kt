package com.tuffy.assistant.config

import android.content.Context

/**
 * Persistent settings for Tuffy Android — mirrors Windows config.py.
 * Pre-configured with Tuffy's zero-API-key Cloudflare Worker backend for Gemini 4 Hydrogen!
 */
class TuffyConfig(context: Context) {
    private val prefs = context.getSharedPreferences("tuffy_prefs", Context.MODE_PRIVATE)

    companion object {
        const val DEFAULT_BACKEND_URL = "https://tuffy-cloud-backend.michaelaraneta457.workers.dev"
        const val DEFAULT_MODEL = "gemini-4-hydrogen"
        const val CREATOR_NAME = "Vivencio Michael Araneta"
    }

    var backendUrl: String
        get() = prefs.getString("backend_url", DEFAULT_BACKEND_URL)?.trim().orEmpty().ifEmpty { DEFAULT_BACKEND_URL }
        set(value) = prefs.edit().putString("backend_url", value.trim()).apply()

    var geminiApiKey: String
        get() = prefs.getString("gemini_api_key", "")?.trim().orEmpty()
        set(value) = prefs.edit().putString("gemini_api_key", value.trim()).apply()

    var model: String
        get() {
            val saved = prefs.getString("model", DEFAULT_MODEL)?.trim().orEmpty()
            return if (saved.isEmpty() || saved.startsWith("gemini-2.")) DEFAULT_MODEL else saved
        }
        set(value) = prefs.edit().putString("model", value.trim()).apply()

    var wakeWord: String
        get() = prefs.getString("wake_word", "hey sirva")?.trim()?.lowercase().orEmpty().ifEmpty { "hey sirva" }
        set(value) = prefs.edit().putString("wake_word", value.trim().lowercase()).apply()

    var wakeWordEnabled: Boolean
        get() = prefs.getBoolean("wake_word_enabled", true)
        set(value) = prefs.edit().putBoolean("wake_word_enabled", value).apply()

    var ttsEnabled: Boolean
        get() = prefs.getBoolean("tts_enabled", true)
        set(value) = prefs.edit().putBoolean("tts_enabled", value).apply()

    var cloudSyncUri: String
        get() = prefs.getString("cloud_sync_uri", "")?.trim().orEmpty()
        set(value) = prefs.edit().putString("cloud_sync_uri", value.trim()).apply()
}
