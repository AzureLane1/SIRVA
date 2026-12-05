package com.sirva.assistant.memory

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONArray
import org.json.JSONObject
import java.time.Instant
import kotlin.math.ln
import kotlin.math.min
import kotlin.math.sqrt

data class StickyNoteItem(
    val id: String,
    val title: String,
    val content: String,
    val dueLabel: String = "",
    val color: String = "yellow",
    val updatedAt: String = Instant.now().toString()
)

/**
 * On-device SQLite AdaptiveMemory + OnlineIntentClassifier mirroring Windows sirva/memory/learning.py.
 * Supports continuous self-training AND 1-to-1 JSON sync with Windows Sirva via Google Drive!
 */
class AdaptiveMemory(context: Context) : SQLiteOpenHelper(context, "sirva_memory.db", null, 1) {

    companion object {
        val MODE_OFF_REGEX = Regex(
            "\\b(?:off|turn\\s+off|switch\\s+off|shut\\s+off|stop|end|exit|quit|close|disable|deactivate|cancel|leave|finish|done)\\b",
            RegexOption.IGNORE_CASE
        )

        val PRETRAINED_INTENTS: List<Pair<String, String>> = listOf(
            "check battery health" to "check_battery_health",
            "how healthy is my battery" to "check_battery_health",
            "check system status" to "get_system_status",
            "how is my phone doing" to "get_system_status",
            "check ram and storage" to "get_system_status",
            "check my ip address" to "get_network_info",
            "wifi status" to "get_network_info",
            "start study mode" to "preset:study mode",
            "i need to study now" to "preset:study mode",
            "off study mode" to "preset_off:study mode",
            "turn off study mode" to "preset_off:study mode",
            "stop study mode" to "preset_off:study mode",
            "done studying" to "preset_off:study mode",
            "turn on focus mode" to "preset:focus mode",
            "turn off focus mode" to "preset_off:focus mode",
            "turn on night mode" to "preset:night mode",
            "turn off night mode" to "preset_off:night mode",
            "turn on battery saver" to "preset:battery saver",
            "turn off battery saver" to "preset_off:battery saver",
            "run morning routine" to "preset:morning routine",
            "back to normal mode" to "preset_off:",
            "show me latest headlines" to "get_news",
            "whats the weather outside" to "get_weather",
            "flip a coin" to "coin_flip",
            "roll a dice" to "roll_dice",
            "tell me a joke" to "tell_joke",
            "what time is it" to "get_time",
            "turn on flashlight" to "flashlight_on",
            "turn off flashlight" to "flashlight_off"
        )

        private val stopWords = setOf(
            "a", "an", "the", "is", "are", "am", "was", "to", "for", "of", "in", "on", "me", "my",
            "you", "your", "please", "can", "sirva", "hey", "right", "now", "today", "just", "yeah", "probably", "or", "and"
        )

        fun isModeDeactivation(text: String): Boolean = MODE_OFF_REGEX.containsMatchIn(text)

        fun tokenize(text: String): List<String> {
            val words = Regex("[a-z0-9]+").findAll(text.lowercase()).map { it.value }.filter { it.length > 1 && it !in stopWords }.toList()
            val out = ArrayList<String>(words.size * 2)
            out.addAll(words)
            for (i in 0 until words.size - 1) out.add("${words[i]}_${words[i + 1]}")
            return out
        }
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL("CREATE TABLE IF NOT EXISTS preferences (pref_key TEXT PRIMARY KEY, pref_value TEXT NOT NULL, updated_at TEXT NOT NULL)")
        db.execSQL("CREATE TABLE IF NOT EXISTS routines (trigger_phrase TEXT PRIMARY KEY, steps_description TEXT NOT NULL, use_count INTEGER DEFAULT 0, updated_at TEXT NOT NULL)")
        db.execSQL("CREATE TABLE IF NOT EXISTS training_samples (id INTEGER PRIMARY KEY AUTOINCREMENT, phrase TEXT NOT NULL, intent_label TEXT NOT NULL, weight REAL DEFAULT 1.35, updated_at TEXT NOT NULL)")
        db.execSQL("CREATE TABLE IF NOT EXISTS sticky_notes (id TEXT PRIMARY KEY, title TEXT NOT NULL, content TEXT NOT NULL, due_label TEXT DEFAULT '', color TEXT DEFAULT 'yellow', updated_at TEXT NOT NULL)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) = onCreate(db)

    fun savePreference(key: String, value: String) {
        val cv = ContentValues().apply {
            put("pref_key", key.trim().lowercase())
            put("pref_value", value.trim())
            put("updated_at", Instant.now().toString())
        }
        writableDatabase.insertWithOnConflict("preferences", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    fun listPreferences(): Map<String, String> {
        val out = LinkedHashMap<String, String>()
        readableDatabase.rawQuery("SELECT pref_key, pref_value FROM preferences ORDER BY updated_at DESC", null).use { c ->
            while (c.moveToNext()) out[c.getString(0)] = c.getString(1)
        }
        return out
    }

    fun saveRoutine(trigger: String, steps: String) {
        val cv = ContentValues().apply {
            put("trigger_phrase", trigger.trim().lowercase())
            put("steps_description", steps.trim())
            put("use_count", 1)
            put("updated_at", Instant.now().toString())
        }
        writableDatabase.insertWithOnConflict("routines", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    fun listRoutines(): Map<String, String> {
        val out = LinkedHashMap<String, String>()
        readableDatabase.rawQuery("SELECT trigger_phrase, steps_description FROM routines ORDER BY updated_at DESC", null).use { c ->
            while (c.moveToNext()) out[c.getString(0)] = c.getString(1)
        }
        return out
    }

    fun addTrainingSample(phrase: String, label: String, weight: Double = 1.40) {
        val clean = phrase.trim()
        if (clean.isEmpty() || label.isBlank()) return
        if (label.startsWith("preset:") && isModeDeactivation(clean)) return
        val cv = ContentValues().apply {
            put("phrase", clean)
            put("intent_label", label)
            put("weight", weight)
            put("updated_at", Instant.now().toString())
        }
        writableDatabase.insert("training_samples", null, cv)
    }

    fun listTrainingSamples(limit: Int = 300): List<Triple<String, String, Double>> {
        val out = ArrayList<Triple<String, String, Double>>()
        readableDatabase.rawQuery("SELECT phrase, intent_label, weight FROM training_samples ORDER BY id DESC LIMIT ?", arrayOf(limit.toString())).use { c ->
            while (c.moveToNext()) out.add(Triple(c.getString(0), c.getString(1), c.getDouble(2)))
        }
        return out
    }

    fun predictIntent(userText: String, minConfidence: Double = 0.50): Pair<String?, Double> {
        val qTokens = tokenize(userText)
        if (qTokens.isEmpty()) return Pair(null, 0.0)

        val samples = ArrayList<Triple<List<String>, String, Double>>()
        for ((p, l) in PRETRAINED_INTENTS) {
            val toks = tokenize(p)
            if (toks.isNotEmpty()) samples.add(Triple(toks, l, 1.0))
        }
        for ((p, l, w) in listTrainingSamples(250)) {
            if (l.startsWith("preset:") && isModeDeactivation(p)) continue
            val toks = tokenize(p)
            if (toks.isNotEmpty()) samples.add(Triple(toks, l, w))
        }

        val df = HashMap<String, Int>()
        for ((toks, _, _) in samples) {
            for (t in toks.toSet()) df[t] = (df[t] ?: 0) + 1
        }
        val nDocs = samples.size.toDouble()
        fun idf(tok: String) = ln((nDocs + 1.0) / ((df[tok] ?: 0) + 1.0)) + 1.0

        val qCounts = qTokens.groupingBy { it }.eachCount()
        val qVec = qCounts.mapValues { (t, c) -> (c.toDouble() / qTokens.size) * idf(t) }
        val qNorm = sqrt(qVec.values.sumOf { it * it }).takeIf { it > 0 } ?: 1.0

        val bestPerLabel = HashMap<String, Double>()
        for ((dToks, label, weight) in samples) {
            val dCounts = dToks.groupingBy { it }.eachCount()
            var dot = 0.0
            var dSq = 0.0
            for ((t, c) in dCounts) {
                val w = (c.toDouble() / dToks.size) * idf(t)
                dSq += w * w
                val qv = qVec[t]
                if (qv != null) dot += w * qv
            }
            val sim = dot / (qNorm * (sqrt(dSq).takeIf { it > 0 } ?: 1.0))
            val score = min(1.0, sim * min(1.25, weight))
            if (score > (bestPerLabel[label] ?: 0.0)) bestPerLabel[label] = score
        }

        val top = bestPerLabel.maxByOrNull { it.value } ?: return Pair(null, 0.0)
        if (top.value < minConfidence) return Pair(null, top.value)
        if (top.key.startsWith("preset:") && isModeDeactivation(userText)) {
            return Pair("preset_off:${top.key.substringAfter(':')}", top.value)
        }
        return Pair(top.key, top.value)
    }

    fun addStickyNote(title: String, content: String, dueLabel: String = ""): StickyNoteItem {
        val id = java.util.UUID.randomUUID().toString().take(8)
        val item = StickyNoteItem(id, title, content, dueLabel)
        val cv = ContentValues().apply {
            put("id", item.id)
            put("title", item.title)
            put("content", item.content)
            put("due_label", item.dueLabel)
            put("color", item.color)
            put("updated_at", item.updatedAt)
        }
        writableDatabase.insertWithOnConflict("sticky_notes", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
        return item
    }

    fun listStickyNotes(): List<StickyNoteItem> {
        val out = ArrayList<StickyNoteItem>()
        readableDatabase.rawQuery("SELECT id, title, content, due_label, color, updated_at FROM sticky_notes ORDER BY updated_at DESC", null).use { c ->
            while (c.moveToNext()) {
                out.add(StickyNoteItem(c.getString(0), c.getString(1), c.getString(2), c.getString(3), c.getString(4), c.getString(5)))
            }
        }
        return out
    }

    fun buildPromptContext(): String {
        val prefs = listPreferences()
        val routines = listRoutines()
        val sb = StringBuilder()
        if (prefs.isNotEmpty()) {
            sb.append("User Preferences: ").append(prefs.entries.take(8).joinToString("; ") { "${it.key}=${it.value}" }).append("\n")
        }
        if (routines.isNotEmpty()) {
            sb.append("User Routines: ").append(routines.entries.take(5).joinToString("; ") { "${it.key} -> ${it.value}" }).append("\n")
        }
        return sb.toString().trim()
    }

    /** Export 1-to-1 compatible JSON payload shared with Windows Sirva (`sirva_cloud_sync.json`)! */
    fun exportSyncJson(): JSONObject {
        val root = JSONObject()
        root.put("schema_version", 1)
        root.put("synced_at", Instant.now().toString())
        root.put("device", android.os.Build.MODEL ?: "Android")

        val mem = JSONObject()
        val prefsArr = JSONArray()
        readableDatabase.rawQuery("SELECT pref_key, pref_value, updated_at FROM preferences", null).use { c ->
            while (c.moveToNext()) {
                prefsArr.put(JSONObject().put("pref_key", c.getString(0)).put("pref_value", c.getString(1)).put("updated_at", c.getString(2)))
            }
        }
        mem.put("preferences", prefsArr)

        val routArr = JSONArray()
        readableDatabase.rawQuery("SELECT trigger_phrase, steps_description, use_count, updated_at FROM routines", null).use { c ->
            while (c.moveToNext()) {
                routArr.put(JSONObject().put("trigger_phrase", c.getString(0)).put("steps_description", c.getString(1)).put("use_count", c.getInt(2)).put("updated_at", c.getString(3)))
            }
        }
        mem.put("routines", routArr)

        val sampArr = JSONArray()
        readableDatabase.rawQuery("SELECT phrase, intent_label, weight, updated_at FROM training_samples ORDER BY id DESC LIMIT 300", null).use { c ->
            while (c.moveToNext()) {
                sampArr.put(JSONObject().put("phrase", c.getString(0)).put("intent_label", c.getString(1)).put("weight", c.getDouble(2)).put("updated_at", c.getString(3)))
            }
        }
        mem.put("training_samples", sampArr)
        mem.put("habit_signals", JSONArray())
        root.put("memory", mem)

        val notesArr = JSONArray()
        for (n in listStickyNotes()) {
            notesArr.put(JSONObject().put("id", n.id).put("title", n.title).put("content", n.content).put("due_label", n.dueLabel).put("color", n.color).put("updated_at", n.updatedAt))
        }
        root.put("sticky_notes", notesArr)
        return root
    }

    /** Lossless merge import of Windows or Android `sirva_cloud_sync.json`. */
    fun importSyncJson(root: JSONObject): Int {
        var merged = 0
        val mem = root.optJSONObject("memory")
        if (mem != null) {
            val prefs = mem.optJSONArray("preferences")
            if (prefs != null) {
                for (i in 0 until prefs.length()) {
                    val p = prefs.optJSONObject(i) ?: continue
                    val k = p.optString("pref_key"); val v = p.optString("pref_value")
                    if (k.isNotBlank() && v.isNotBlank()) { savePreference(k, v); merged++ }
                }
            }
            val routs = mem.optJSONArray("routines")
            if (routs != null) {
                for (i in 0 until routs.length()) {
                    val r = routs.optJSONObject(i) ?: continue
                    val trig = r.optString("trigger_phrase"); val desc = r.optString("steps_description")
                    if (trig.isNotBlank()) { saveRoutine(trig, desc); merged++ }
                }
            }
            val samps = mem.optJSONArray("training_samples")
            if (samps != null) {
                val existing = listTrainingSamples(400).map { it.first.lowercase() to it.second }.toHashSet()
                for (i in 0 until samps.length()) {
                    val s = samps.optJSONObject(i) ?: continue
                    val ph = s.optString("phrase"); val lbl = s.optString("intent_label")
                    if (ph.isNotBlank() && lbl.isNotBlank() && (ph.lowercase() to lbl) !in existing) {
                        addTrainingSample(ph, lbl, s.optDouble("weight", 1.35))
                        existing.add(ph.lowercase() to lbl)
                        merged++
                    }
                }
            }
        }
        val notes = root.optJSONArray("sticky_notes")
        if (notes != null) {
            val existingIds = listStickyNotes().map { it.id }.toHashSet()
            for (i in 0 until notes.length()) {
                val n = notes.optJSONObject(i) ?: continue
                val id = n.optString("id")
                if (id.isNotBlank() && id !in existingIds) {
                    val cv = ContentValues().apply {
                        put("id", id)
                        put("title", n.optString("title", "Sticky Note"))
                        put("content", n.optString("content", ""))
                        put("due_label", n.optString("due_label", ""))
                        put("color", n.optString("color", "yellow"))
                        put("updated_at", n.optString("updated_at", Instant.now().toString()))
                    }
                    writableDatabase.insertWithOnConflict("sticky_notes", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
                    merged++
                }
            }
        }
        return merged
    }
}
