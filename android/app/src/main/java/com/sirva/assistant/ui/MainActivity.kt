package com.sirva.assistant.ui

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.view.Gravity
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.sirva.assistant.ai.GeminiClient
import com.sirva.assistant.ai.LocalIntentRouter
import com.sirva.assistant.config.SirvaConfig
import com.sirva.assistant.memory.AdaptiveMemory
import com.sirva.assistant.memory.CloudSyncManager
import com.sirva.assistant.tools.AndroidDeviceTools
import com.sirva.assistant.tools.RichCardData
import com.sirva.assistant.voice.AccentNormalizer
import com.sirva.assistant.voice.SirvaVoiceService
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    companion object {
        private const val CONV_PREFS_NAME = "sirva_active_conversation"
        private const val CONV_KEY_MESSAGES = "messages"
        private const val CONV_MAX_MESSAGES = 40
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val savedConversation = ArrayList<Pair<String, String>>()

    private lateinit var config: SirvaConfig
    private lateinit var memory: AdaptiveMemory
    private lateinit var cloudSync: CloudSyncManager
    private lateinit var deviceTools: AndroidDeviceTools
    private lateinit var localRouter: LocalIntentRouter
    private lateinit var gemini: GeminiClient

    private var tts: TextToSpeech? = null
    private var speechRecognizer: SpeechRecognizer? = null

    private lateinit var rootLayout: LinearLayout
    private lateinit var headerTitle: TextView
    private lateinit var badgesRow: LinearLayout
    private lateinit var chatScroll: ScrollView
    private lateinit var chatColumn: LinearLayout
    private lateinit var cardSlot: LinearLayout
    private lateinit var jarvisCore: JarvisCoreView
    private lateinit var soundWave: SoundWaveView
    private lateinit var statusLabel: TextView
    private lateinit var inputBox: EditText
    private var jarvisModeActive: Boolean = true

    private val driveFolderPicker = registerForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            try {
                contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                )
            } catch (_: Exception) {}
            config.cloudSyncUri = uri.toString()
            Toast.makeText(this, "Google Drive folder connected! Syncing now...", Toast.LENGTH_SHORT).show()
            submitCommand("sync to google drive")
        }
    }

    private val voiceReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                SirvaVoiceService.ACTION_AUDIO_TELEMETRY -> {
                    val lvl = intent.getFloatExtra(SirvaVoiceService.EXTRA_LEVEL, 0f)
                    if (soundWave.waveState == WaveState.IDLE) {
                        soundWave.audioLevel = lvl
                        jarvisCore.audioLevel = lvl
                    }
                }
                SirvaVoiceService.ACTION_WAKE_TRIGGERED -> {
                    val phrase = intent.getStringExtra(SirvaVoiceService.EXTRA_WAKE_PHRASE) ?: "Hey Sirva"
                    val conf = intent.getFloatExtra(SirvaVoiceService.EXTRA_NEURAL_CONF, 0f)
                    statusLabel.text = "Heard \"$phrase\" (${(conf * 100).toInt()}%) — Listening..."
                    startVoiceCapture()
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        config = SirvaConfig(this)
        memory = AdaptiveMemory(this)
        cloudSync = CloudSyncManager(this, memory)
        deviceTools = AndroidDeviceTools(this) { timerLabel ->
            runOnUiThread {
                val msg = "Time's up! Your $timerLabel timer just finished."
                appendMessage("Sirva", msg, isUser = false)
                speakText(msg)
            }
        }
        localRouter = LocalIntentRouter(deviceTools, memory, cloudSync, config)
        gemini = GeminiClient(config)
        tts = TextToSpeech(this, this)

        setContentView(buildRootLayout())
        // Archive any previous conversation into long-term memory and start a clean fresh chat!
        archivePreviousConversationToMemory()
        appendMessage(
            "Sirva",
            "Hey! I'm Sirva for Android (created by ${SirvaConfig.CREATOR_NAME}). New chat ready — previous conversations are saved in memory!",
            isUser = false,
            persist = false
        )

        requestRuntimePermissions()
        registerVoiceReceiver()
        if (config.wakeWordEnabled && hasMicPermission()) {
            startBackgroundWakeService()
        }
        // Non-blocking background sync with Vercel Cloud KV (/api/sync) if configured
        Thread {
            try {
                cloudSync.syncWithBackend(config.backendUrl)
            } catch (_: Exception) {
            }
        }.start()
    }

    override fun onStop() {
        archivePreviousConversationToMemory()
        Thread {
            try {
                cloudSync.syncWithBackend(config.backendUrl)
            } catch (_: Exception) {
            }
        }.start()
        super.onStop()
    }

    override fun onDestroy() {
        archivePreviousConversationToMemory()
        try { unregisterReceiver(voiceReceiver) } catch (_: Exception) {}
        speechRecognizer?.destroy()
        tts?.stop()
        tts?.shutdown()
        scope.cancel()
        super.onDestroy()
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            tts?.language = Locale.US
            selectFemaleAndroidVoice(tts)
            tts?.setPitch(1.04f)
            tts?.setSpeechRate(1.04f)
        }
    }

    private fun selectFemaleAndroidVoice(engine: TextToSpeech?) {
        val voices = try { engine?.voices } catch (_: Exception) { null } ?: return
        val maleMarkers = listOf(
            "male", "iom", "iog", "iol-network-male", "tpd", "tpc", "sfb", "sfd",
            "david", "mark", "guy", "ryan", "james", "daniel", "alex", "andrew", "george"
        )
        val femalePriority = listOf(
            "en-us-x-sfg", "en-us-x-tpf", "en-us-x-iob", "en-us-x-iol",
            "en-us-x-iog-female", "en-us-x-sfh", "female", "aria", "jenny", "samantha", "zira"
        )
        val best = voices
            .filter { v ->
                val lang = v.locale?.language?.lowercase().orEmpty()
                val name = v.name.lowercase()
                val isMale = ("male" in name && "female" !in name) ||
                    maleMarkers.any { m -> m != "male" && (name.contains("-$m") || name.contains("_$m") || name.contains("#$m")) }
                lang == "en" && !isMale
            }
            .minByOrNull { v ->
                val name = v.name.lowercase()
                val countryBonus = if (v.locale?.country.equals("US", ignoreCase = true)) -50 else 0
                val localBonus = if (!v.isNetworkConnectionRequired) -10 else 0
                val prio = femalePriority.indexOfFirst { name.contains(it) }.let { if (it >= 0) it else 100 }
                prio + countryBonus + localBonus
            }
        if (best != null) {
            try { engine?.voice = best } catch (_: Exception) {}
        }
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun pillDrawable(fillHex: String, strokeHex: String, radiusDp: Int = 18): GradientDrawable {
        return GradientDrawable().apply {
            cornerRadius = radiusDp * resources.displayMetrics.density
            setColor(Color.parseColor(fillHex))
            setStroke(dp(1), Color.parseColor(strokeHex))
        }
    }

    private fun buildRootLayout(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#0A0702"))
            setPadding(dp(14), dp(16), dp(14), dp(14))
        }
        rootLayout = root

        // Top 3D SIRVA OS HUD Header Bar
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val title = TextView(this).apply {
            text = "◈ SIRVA // 3D OS"
            setTextColor(Color.parseColor("#FFB81C"))
            textSize = 16f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        headerTitle = title
        val hudBtn = makeSmallButton("⚡ 3D") { toggleJarvisHud() }
        val memBtn = makeSmallButton("Mem") { openMemoryDialog() }
        val newBtn = makeSmallButton("New") { resetConversation() }
        val setBtn = makeSmallButton("⚙") { openSettingsDialog() }
        header.addView(title)
        header.addView(hudBtn)
        header.addView(memBtn)
        header.addView(newBtn)
        header.addView(setBtn)
        root.addView(header)

        // Action badges strip
        badgesRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(6), 0, dp(4))
        }
        val badgesScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            addView(badgesRow)
        }
        root.addView(badgesScroll)

        // Conversation feed + Rich Card slot
        chatColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(4), dp(4), dp(4), dp(8))
        }
        cardSlot = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val scrollInner = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(chatColumn)
            addView(cardSlot)
        }
        chatScroll = ScrollView(this).apply {
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
            addView(scrollInner)
        }
        root.addView(chatScroll)

        // 1-Click Golden Tactical Quick-Action Chips
        val chipsRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, dp(6), 0, dp(6))
        }
        val chips = listOf(
            "⚡ DIAG" to "check system status",
            "🔋 POWER" to "check battery health",
            "📰 INTEL" to "show me top news",
            "🌤️ ATMO" to "what's the weather",
            "📚 FOCUS" to "toggle study mode",
            "🔦 BEAM" to "turn on flashlight",
            "☁️ SYNC" to "sync to google drive"
        )
        for ((label, cmd) in chips) {
            val chip = Button(this).apply {
                text = label
                isAllCaps = false
                textSize = 11f
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                setTextColor(Color.parseColor("#FFE066"))
                background = pillDrawable("#181104", "#FFB81C", 8)
                minHeight = 0
                minimumHeight = 0
                setPadding(dp(10), dp(6), dp(10), dp(6))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { rightMargin = dp(6) }
                setOnClickListener { submitCommand(cmd) }
            }
            chipsRow.addView(chip)
        }
        val chipsScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            addView(chipsRow)
        }
        root.addView(chipsScroll)

        // Centerpiece Interactive 3D Golden SIRVA Matrix Sphere (drag to rotate 3D, tap to speak!)
        jarvisCore = JarvisCoreView(this).apply {
            visibility = if (jarvisModeActive) View.VISIBLE else View.GONE
            layoutParams = LinearLayout.LayoutParams(dp(208), dp(208)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                topMargin = dp(4)
                bottomMargin = dp(4)
            }
            setOnClickListener { startVoiceCapture() }
        }
        root.addView(jarvisCore)

        // 60 FPS Holographic Sound Wave (alternate compact view when 3D toggled off)
        soundWave = SoundWaveView(this).apply {
            visibility = if (jarvisModeActive) View.GONE else View.VISIBLE
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(64))
        }
        root.addView(soundWave)

        statusLabel = TextView(this).apply {
            text = "DRAG TO ROTATE 3D SIRVA • TAP OR SAY \"SIRVA\""
            setTextColor(Color.parseColor("#FFE066"))
            textSize = 10.5f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            gravity = Gravity.CENTER
            setPadding(0, dp(2), 0, dp(8))
        }
        root.addView(statusLabel)

        // Golden Tactical Command Bar + Mic button
        val inputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        inputBox = EditText(this).apply {
            hint = "Issue command to SIRVA..."
            setHintTextColor(Color.parseColor("#D97706"))
            setTextColor(Color.parseColor("#FFFBEB"))
            textSize = 13.5f
            typeface = Typeface.MONOSPACE
            background = pillDrawable("#140E04", "#FFB81C", 10)
            setPadding(dp(14), dp(10), dp(14), dp(10))
            imeOptions = EditorInfo.IME_ACTION_SEND
            setSingleLine(true)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                rightMargin = dp(8)
            }
            setOnEditorActionListener { _, actionId, _ ->
                if (actionId == EditorInfo.IME_ACTION_SEND) {
                    val t = text.toString().trim()
                    if (t.isNotEmpty()) {
                        setText("")
                        submitCommand(t)
                    }
                    true
                } else false
            }
        }
        val sendBtn = Button(this).apply {
            text = "EXEC"
            isAllCaps = false
            textSize = 12f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(Color.parseColor("#020814"))
            background = pillDrawable("#00F0FF", "#7DD3FC", 10)
            minHeight = 0
            minimumHeight = 0
            setPadding(dp(14), dp(10), dp(14), dp(10))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { rightMargin = dp(6) }
            setOnClickListener {
                val t = inputBox.text.toString().trim()
                if (t.isNotEmpty()) {
                    inputBox.setText("")
                    submitCommand(t)
                }
            }
        }
        val micBtn = Button(this).apply {
            text = "🎙️"
            textSize = 16f
            setTextColor(Color.WHITE)
            background = pillDrawable("#082642", "#FFB020", 12)
            minHeight = 0
            minimumHeight = 0
            setPadding(dp(14), dp(8), dp(14), dp(8))
            setOnClickListener { startVoiceCapture() }
        }
        inputRow.addView(inputBox)
        inputRow.addView(sendBtn)
        inputRow.addView(micBtn)
        root.addView(inputRow)

        return root
    }

    private fun makeSmallButton(label: String, onClick: () -> Unit): Button {
        val isHud = label.contains("HUD")
        return Button(this).apply {
            text = label
            isAllCaps = false
            textSize = 11f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            setTextColor(Color.parseColor(if (isHud) "#FDE68A" else "#BAE6FD"))
            background = pillDrawable(if (isHud) "#2A1F06" else "#061A30", if (isHud) "#FFB020" else "#00F0FF", 8)
            minHeight = 0
            minimumHeight = 0
            minWidth = 0
            minimumWidth = 0
            setPadding(dp(9), dp(6), dp(9), dp(6))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { leftMargin = dp(5) }
            setOnClickListener { onClick() }
        }
    }

    private fun archivePreviousConversationToMemory() {
        val prefs = getSharedPreferences(CONV_PREFS_NAME, Context.MODE_PRIVATE)
        val rawActive = prefs.getString(CONV_KEY_MESSAGES, null)
        val items = ArrayList<Pair<String, String>>()
        if (savedConversation.isNotEmpty()) {
            items.addAll(savedConversation)
        } else if (!rawActive.isNullOrBlank()) {
            try {
                val arr = JSONArray(rawActive)
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    val role = obj.optString("role", "")
                    val text = obj.optString("text", "").trim()
                    if (text.isNotBlank()) items.add(role to text)
                }
            } catch (_: Exception) {
            }
        }
        if (items.isNotEmpty()) {
            try {
                val existingArr = try {
                    JSONArray(prefs.getString("archived_conversations", "[]") ?: "[]")
                } catch (_: Exception) {
                    JSONArray()
                }
                val summary = items.takeLast(8).joinToString(" | ") { (role, txt) ->
                    val who = if (role == "user") "User" else "SIRVA"
                    "$who: ${txt.replace(Regex("\\s+"), " ").take(120)}"
                }
                val entry = JSONObject()
                    .put("archived_at", System.currentTimeMillis())
                    .put("summary", summary)
                val updated = JSONArray()
                val startIdx = (existingArr.length() - 24).coerceAtLeast(0)
                for (i in startIdx until existingArr.length()) {
                    updated.put(existingArr.get(i))
                }
                updated.put(entry)
                prefs.edit()
                    .putString("archived_conversations", updated.toString())
                    .putString(CONV_KEY_MESSAGES, "[]")
                    .apply()
            } catch (_: Exception) {
            }
        } else {
            prefs.edit().putString(CONV_KEY_MESSAGES, "[]").apply()
        }
        savedConversation.clear()
        gemini.clearHistory()
    }

    private fun buildArchivedConversationsMemory(): String {
        val prefs = getSharedPreferences(CONV_PREFS_NAME, Context.MODE_PRIVATE)
        val raw = prefs.getString("archived_conversations", null) ?: return ""
        return try {
            val arr = JSONArray(raw)
            if (arr.length() == 0) return ""
            val lines = ArrayList<String>()
            val start = (arr.length() - 4).coerceAtLeast(0)
            for (i in arr.length() - 1 downTo start) {
                val summary = arr.optJSONObject(i)?.optString("summary", "")?.trim().orEmpty()
                if (summary.isNotBlank()) lines.add("- ${summary.take(360)}")
            }
            if (lines.isEmpty()) "" else "[Saved Past Conversations in Memory]\n" + lines.joinToString("\n")
        } catch (_: Exception) {
            ""
        }
    }

    private fun persistConversation() {
        try {
            val arr = JSONArray()
            for ((role, text) in savedConversation.takeLast(CONV_MAX_MESSAGES)) {
                arr.put(JSONObject().put("role", role).put("text", text))
            }
            getSharedPreferences(CONV_PREFS_NAME, Context.MODE_PRIVATE)
                .edit()
                .putString(CONV_KEY_MESSAGES, arr.toString())
                .apply()
        } catch (_: Exception) {
        }
    }

    private fun recordPersistedMessage(isUser: Boolean, body: String) {
        val cleaned = body.trim()
        if (cleaned.isBlank()) return
        savedConversation.add((if (isUser) "user" else "sirva") to cleaned)
        if (savedConversation.size > CONV_MAX_MESSAGES) {
            savedConversation.subList(0, savedConversation.size - CONV_MAX_MESSAGES).clear()
        }
        persistConversation()
    }

    private fun appendMessage(sender: String, body: String, isUser: Boolean, persist: Boolean = true) {
        val tv = TextView(this).apply {
            text = "$sender: $body"
            setTextColor(if (isUser) Color.parseColor("#00F0FF") else Color.parseColor("#E6FAFF"))
            textSize = 14f
            setPadding(dp(12), dp(9), dp(12), dp(9))
            background = pillDrawable(if (isUser) "#061D36" else "#051428", if (isUser) "#00F0FF" else "#0E4C75", 10)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
        chatColumn.addView(tv)
        chatScroll.post { chatScroll.fullScroll(View.FOCUS_DOWN) }
        if (persist) {
            recordPersistedMessage(isUser, body)
        }
    }

    private fun setBadges(badges: List<String>) {
        badgesRow.removeAllViews()
        for (b in badges) {
            val pill = TextView(this).apply {
                text = b
                textSize = 11.5f
                setTextColor(Color.parseColor("#E0E7FF"))
                background = pillDrawable("#1E294B", "#6366F1", 14)
                setPadding(dp(10), dp(4), dp(10), dp(4))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { rightMargin = dp(6) }
            }
            badgesRow.addView(pill)
        }
    }

    private fun showRichCard(card: RichCardData?) {
        cardSlot.removeAllViews()
        if (card != null) {
            cardSlot.addView(RichCardRenderer.buildCardView(this, card))
            chatScroll.post { chatScroll.fullScroll(View.FOCUS_DOWN) }
        }
    }

    private fun setWaveState(state: WaveState) {
        soundWave.waveState = state
        jarvisCore.waveState = state
        val isCalled = state != WaveState.IDLE
        if (::rootLayout.isInitialized) {
            rootLayout.setBackgroundColor(Color.parseColor(if (isCalled) "#04101E" else "#0A0702"))
        }
        if (::headerTitle.isInitialized) {
            headerTitle.setTextColor(Color.parseColor(if (isCalled) "#38BDF8" else "#FFB81C"))
        }
        if (::statusLabel.isInitialized) {
            statusLabel.setTextColor(Color.parseColor(if (isCalled) "#7DD3FC" else "#FFE066"))
        }
        if (::inputBox.isInitialized) {
            inputBox.background = pillDrawable(
                if (isCalled) "#06182C" else "#140E04",
                if (isCalled) "#38BDF8" else "#FFB81C",
                10
            )
            inputBox.setHintTextColor(Color.parseColor(if (isCalled) "#38BDF8" else "#D97706"))
        }
    }

    private fun speakText(text: String) {
        if (!config.ttsEnabled || text.isBlank()) return
        setWaveState(WaveState.SPEAKING)
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "sirva_utt")
        statusLabel.postDelayed({
            if (soundWave.waveState == WaveState.SPEAKING) {
                setWaveState(WaveState.IDLE)
            }
        }, (text.length * 48L).coerceIn(1200L, 6500L))
    }

    private fun toggleJarvisHud(forceState: Boolean? = null) {
        jarvisModeActive = forceState ?: !jarvisModeActive
        jarvisCore.visibility = if (jarvisModeActive) View.VISIBLE else View.GONE
        soundWave.visibility = if (jarvisModeActive) View.GONE else View.VISIBLE
        if (jarvisModeActive) {
            setBadges(listOf("⚡ JARVIS HUD Online"))
            statusLabel.text = "J.A.R.V.I.S. OS ONLINE — TAP ARC-REACTOR TO SPEAK"
        } else {
            statusLabel.text = "Ready • Say \"Hey Sirva\" anytime"
        }
    }

    private fun submitCommand(rawText: String) {
        val text = rawText.trim()
        if (text.isEmpty()) return
        tts?.stop()
        if (Regex("^(?:please\\s+)?(?:start\\s+(?:a\\s+)?new\\s+(?:conversation|chat)|new\\s+(?:conversation|chat)|clear\\s+(?:this\\s+|the\\s+)?(?:conversation|chat))$", RegexOption.IGNORE_CASE).matches(text)) {
            resetConversation()
            return
        }
        appendMessage("You", text, isUser = true)
        if (Regex("\\b(jarvis|stark\\s+hud|arc\\s+reactor|hud\\s+mode)\\b", RegexOption.IGNORE_CASE).containsMatchIn(text)) {
            val enable = !AdaptiveMemory.isModeDeactivation(text)
            toggleJarvisHud(enable)
            val msg = if (enable) "JARVIS HUD online. All systems nominal — at your service!" else "Disengaging JARVIS HUD."
            gemini.recordTurn(text, msg)
            applyReply(msg, listOf(if (enable) "⚡ JARVIS HUD Online" else "✅ HUD Closed"), null)
            return
        }
        setWaveState(WaveState.THINKING)
        statusLabel.text = "Thinking..."

        scope.launch {
            val acc = AccentNormalizer.normalize(text, includeWake = false)
            // 1. Ultra-fast Local Fast-Path (<25ms)
            val fastRes = withContext(Dispatchers.IO) { localRouter.handle(acc.normalized, fastPath = true) }
            if (fastRes.handled) {
                gemini.recordTurn(acc.normalized, fastRes.text)
                applyReply(fastRes.text, fastRes.badges, fastRes.card)
                return@launch
            }

            // 2. Real-time Streaming Gemini 4 Hydrogen (words type live + speaks sentence-by-sentence!)
            var streamBubble: TextView? = null
            var spokeStreaming = false
            val aiOutcome = withContext(Dispatchers.IO) {
                try {
                    val combinedMemory = listOf(
                        memory.buildPromptContext(),
                        buildArchivedConversationsMemory()
                    ).filter { it.isNotBlank() }.joinToString("\n\n")
                    val reply = gemini.askStreaming(
                        userText = acc.normalized,
                        memoryContext = combinedMemory,
                        accentHint = acc.accentHint,
                        onPartialText = { liveText ->
                            runOnUiThread {
                                if (streamBubble == null) {
                                    streamBubble = TextView(this@MainActivity).apply {
                                        setTextColor(Color.parseColor("#F1F5F9"))
                                        textSize = 14.5f
                                        setPadding(dp(12), dp(9), dp(12), dp(9))
                                        background = pillDrawable("#161E31", "#28354E", 16)
                                        layoutParams = LinearLayout.LayoutParams(
                                            LinearLayout.LayoutParams.MATCH_PARENT,
                                            LinearLayout.LayoutParams.WRAP_CONTENT
                                        ).apply { bottomMargin = dp(8) }
                                    }
                                    chatColumn.addView(streamBubble)
                                }
                                streamBubble?.text = "Sirva: $liveText"
                                chatScroll.post { chatScroll.fullScroll(View.FOCUS_DOWN) }
                            }
                        },
                        onSentence = { sentence ->
                            if (config.ttsEnabled && sentence.isNotBlank()) {
                                val mode = if (!spokeStreaming) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
                                spokeStreaming = true
                                runOnUiThread {
                                    setWaveState(WaveState.SPEAKING)
                                    statusLabel.text = "Speaking..."
                                    tts?.speak(sentence, mode, null, "sirva_s_${System.nanoTime()}")
                                }
                            }
                        }
                    )
                    Triple(reply, listOf("⚡ Live Gemini 4"), null as RichCardData?)
                } catch (_: Exception) {
                    val off = localRouter.handle(acc.normalized, fastPath = false)
                    gemini.recordTurn(acc.normalized, off.text)
                    Triple(off.text, off.badges + "📴 Offline", off.card)
                }
            }

            if (aiOutcome.second.isNotEmpty()) setBadges(aiOutcome.second)
            showRichCard(aiOutcome.third)
            if (streamBubble != null) {
                streamBubble?.text = "Sirva: ${aiOutcome.first}"
                recordPersistedMessage(isUser = false, body = aiOutcome.first)
            } else {
                appendMessage("Sirva", aiOutcome.first, isUser = false)
            }
            statusLabel.text = if (jarvisModeActive) "J.A.R.V.I.S. OS ONLINE — TAP ARC-REACTOR TO SPEAK" else "Ready • Say \"Hey Sirva\" anytime"
            if (!spokeStreaming) {
                setWaveState(WaveState.IDLE)
                speakText(aiOutcome.first)
            } else {
                statusLabel.postDelayed({
                    if (soundWave.waveState == WaveState.SPEAKING) setWaveState(WaveState.IDLE)
                }, 2500L)
            }
        }
    }

    private fun applyReply(text: String, badges: List<String>, card: RichCardData?) {
        if (badges.isNotEmpty()) setBadges(badges)
        showRichCard(card)
        appendMessage("Sirva", text, isUser = false)
        statusLabel.text = if (jarvisModeActive) "J.A.R.V.I.S. OS ONLINE — TAP ARC-REACTOR TO SPEAK" else "Ready • Say \"Hey Sirva\" anytime"
        setWaveState(WaveState.IDLE)
        speakText(text)
    }

    private fun startVoiceCapture() {
        if (!hasMicPermission()) {
            requestRuntimePermissions()
            return
        }
        tts?.stop()
        setWaveState(WaveState.LISTENING)
        statusLabel.text = "Listening..."

        if (speechRecognizer == null) {
            speechRecognizer = SpeechRecognizer.createSpeechRecognizer(this)
        }
        speechRecognizer?.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) { statusLabel.text = "Listening..." }
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {
                val lvl = ((rmsdB + 2f) / 12f).coerceIn(0f, 1f)
                soundWave.audioLevel = lvl
                jarvisCore.audioLevel = lvl
            }
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() { statusLabel.text = "Processing..." }
            override fun onError(error: Int) {
                setWaveState(WaveState.IDLE)
                statusLabel.text = "Didn't catch that — tap Mic or type below"
            }
            override fun onResults(results: Bundle?) {
                val hyps = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION).orEmpty()
                val heard = hyps.firstOrNull().orEmpty()
                setWaveState(WaveState.IDLE)
                if (heard.isNotBlank()) {
                    val (isWake, trailing) = AccentNormalizer.isWakePhrase(heard)
                    if (isWake && trailing.isBlank()) {
                        submitCommand("SIRVA")
                        return
                    }
                    val baseText = if (trailing.isNotBlank()) trailing else heard
                    val normBase = AccentNormalizer.normalize(baseText, includeWake = false).normalized
                    if (normBase.split(Regex("\\s+")).size >= 6) {
                        statusLabel.text = "Refining transcript..."
                        scope.launch {
                            val refined = withContext(Dispatchers.IO) {
                                val candList = if (trailing.isNotBlank()) listOf(normBase) else listOf(normBase) + hyps.drop(1)
                                gemini.refineTranscript(candList)
                            }
                            submitCommand(AccentNormalizer.normalize(refined, includeWake = false).normalized.ifBlank { normBase })
                        }
                    } else {
                        submitCommand(normBase.ifBlank { heard })
                    }
                } else {
                    statusLabel.text = if (jarvisModeActive) "J.A.R.V.I.S. OS ONLINE" else "Ready"
                }
            }
            override fun onPartialResults(partialResults: Bundle?) {
                val p = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
                if (!p.isNullOrBlank()) statusLabel.text = "\"$p\""
            }
            override fun onEvent(eventType: Int, params: Bundle?) {}
        })

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "en-US")
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "en-US")
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 1250L)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 1000L)
        }
        speechRecognizer?.startListening(intent)
    }

    private fun resetConversation() {
        archivePreviousConversationToMemory()
        chatColumn.removeAllViews()
        badgesRow.removeAllViews()
        cardSlot.removeAllViews()
        appendMessage("Sirva", "Saved our previous chat to memory and started a fresh chat! What's on your mind?", isUser = false, persist = false)
    }

    private fun openMemoryDialog() {
        val prefs = memory.listPreferences()
        val routs = memory.listRoutines()
        val notes = memory.listStickyNotes()
        val samples = memory.listTrainingSamples(300)
        val msg = buildString {
            append("Learned ML Samples: ${samples.size} (+ ${AdaptiveMemory.PRETRAINED_INTENTS.size} built-in)\n")
            append("Preferences: ${prefs.size}\n")
            for ((k, v) in prefs.entries.take(6)) append("  • $k = $v\n")
            append("Custom Routines: ${routs.size}\n")
            append("Sticky Notes: ${notes.size}\n")
            for (n in notes.take(5)) append("  • ${n.title}: ${n.content}\n")
        }
        AlertDialog.Builder(this)
            .setTitle("Sirva Memory & Online Learning")
            .setMessage(msg)
            .setPositiveButton("Sync Google Drive") { _, _ -> submitCommand("sync to google drive") }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun openSettingsDialog() {
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(12), dp(18), dp(8))
        }
        val wakeSwitch = Switch(this).apply {
            text = "Background 'Hey Sirva' Neural Wake"
            isChecked = config.wakeWordEnabled
        }
        val ttsSwitch = Switch(this).apply {
            text = "Spoken Voice Replies (TTS)"
            isChecked = config.ttsEnabled
        }
        val apiInput = EditText(this).apply {
            hint = "Optional Gemini API Key (leave blank for Free Cloud)"
            setText(config.geminiApiKey)
        }
        val driveBtn = Button(this).apply {
            text = if (config.cloudSyncUri.isBlank()) "☁️ Connect Google Drive Folder" else "☁️ Change Google Drive Folder (Connected)"
            isAllCaps = false
            setOnClickListener { driveFolderPicker.launch(null) }
        }
        layout.addView(wakeSwitch)
        layout.addView(ttsSwitch)
        layout.addView(apiInput)
        layout.addView(driveBtn)

        AlertDialog.Builder(this)
            .setTitle("Sirva Settings")
            .setView(layout)
            .setPositiveButton("Save") { _, _ ->
                config.wakeWordEnabled = wakeSwitch.isChecked
                config.ttsEnabled = ttsSwitch.isChecked
                config.geminiApiKey = apiInput.text.toString()
                if (config.wakeWordEnabled && hasMicPermission()) {
                    startBackgroundWakeService()
                } else {
                    stopService(Intent(this, SirvaVoiceService::class.java))
                }
                Toast.makeText(this, "Settings saved!", Toast.LENGTH_SHORT).show()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    private fun requestRuntimePermissions() {
        val perms = ArrayList<String>()
        if (!hasMicPermission()) perms.add(Manifest.permission.RECORD_AUDIO)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            perms.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        if (perms.isNotEmpty()) ActivityCompat.requestPermissions(this, perms.toTypedArray(), 201)
    }

    private fun startBackgroundWakeService() {
        val i = Intent(this, SirvaVoiceService::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(i)
        } else {
            startService(i)
        }
    }

    private fun registerVoiceReceiver() {
        val filter = IntentFilter().apply {
            addAction(SirvaVoiceService.ACTION_WAKE_TRIGGERED)
            addAction(SirvaVoiceService.ACTION_AUDIO_TELEMETRY)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(voiceReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("UnspecifiedRegisterReceiverFlag")
            registerReceiver(voiceReceiver, filter)
        }
    }
}
