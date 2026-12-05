package com.tuffy.assistant.ui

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
import com.tuffy.assistant.ai.GeminiClient
import com.tuffy.assistant.ai.LocalIntentRouter
import com.tuffy.assistant.config.TuffyConfig
import com.tuffy.assistant.memory.AdaptiveMemory
import com.tuffy.assistant.memory.CloudSyncManager
import com.tuffy.assistant.tools.AndroidDeviceTools
import com.tuffy.assistant.tools.RichCardData
import com.tuffy.assistant.voice.AccentNormalizer
import com.tuffy.assistant.voice.TuffyVoiceService
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    private lateinit var config: TuffyConfig
    private lateinit var memory: AdaptiveMemory
    private lateinit var cloudSync: CloudSyncManager
    private lateinit var deviceTools: AndroidDeviceTools
    private lateinit var localRouter: LocalIntentRouter
    private lateinit var gemini: GeminiClient

    private var tts: TextToSpeech? = null
    private var speechRecognizer: SpeechRecognizer? = null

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
                TuffyVoiceService.ACTION_AUDIO_TELEMETRY -> {
                    val lvl = intent.getFloatExtra(TuffyVoiceService.EXTRA_LEVEL, 0f)
                    if (soundWave.waveState == WaveState.IDLE) {
                        soundWave.audioLevel = lvl
                        jarvisCore.audioLevel = lvl
                    }
                }
                TuffyVoiceService.ACTION_WAKE_TRIGGERED -> {
                    val phrase = intent.getStringExtra(TuffyVoiceService.EXTRA_WAKE_PHRASE) ?: "Hey Tuffy"
                    val conf = intent.getFloatExtra(TuffyVoiceService.EXTRA_NEURAL_CONF, 0f)
                    statusLabel.text = "Heard \"$phrase\" (${(conf * 100).toInt()}%) — Listening..."
                    startVoiceCapture()
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        config = TuffyConfig(this)
        memory = AdaptiveMemory(this)
        cloudSync = CloudSyncManager(this, memory)
        deviceTools = AndroidDeviceTools(this) { timerLabel ->
            runOnUiThread {
                val msg = "Time's up! Your $timerLabel timer just finished."
                appendMessage("Tuffy", msg, isUser = false)
                speakText(msg)
            }
        }
        localRouter = LocalIntentRouter(deviceTools, memory, cloudSync, config)
        gemini = GeminiClient(config)
        tts = TextToSpeech(this, this)

        setContentView(buildRootLayout())
        appendMessage(
            "Tuffy",
            "Hey! I'm Tuffy for Android (created by ${TuffyConfig.CREATOR_NAME}). Tap Mic, say \"Hey Tuffy\", or use a quick chip below!",
            isUser = false
        )

        requestRuntimePermissions()
        registerVoiceReceiver()
        if (config.wakeWordEnabled && hasMicPermission()) {
            startBackgroundWakeService()
        }
    }

    override fun onDestroy() {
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
            tts?.setSpeechRate(1.06f)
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
            setBackgroundColor(Color.parseColor("#030A16"))
            setPadding(dp(14), dp(16), dp(14), dp(14))
        }

        // Top Iron Man J.A.R.V.I.S. HUD Header Bar
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val title = TextView(this).apply {
            text = "◈ J.A.R.V.I.S. // TUFFY"
            setTextColor(Color.parseColor("#00F0FF"))
            textSize = 15.5f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val hudBtn = makeSmallButton("⚡ HUD") { toggleJarvisHud() }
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

        // 1-Click Stark Tactical Quick-Action Chips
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
                setTextColor(Color.parseColor("#BAE6FD"))
                background = pillDrawable("#061A30", "#00F0FF", 8)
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

        // Centerpiece Holographic J.A.R.V.I.S. Arc-Reactor Core (ACTIVE BY DEFAULT — tap core to speak!)
        jarvisCore = JarvisCoreView(this).apply {
            visibility = if (jarvisModeActive) View.VISIBLE else View.GONE
            layoutParams = LinearLayout.LayoutParams(dp(186), dp(186)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                topMargin = dp(4)
                bottomMargin = dp(4)
            }
            setOnClickListener { startVoiceCapture() }
        }
        root.addView(jarvisCore)

        // 60 FPS Holographic Sound Wave (alternate compact view when HUD toggled off)
        soundWave = SoundWaveView(this).apply {
            visibility = if (jarvisModeActive) View.GONE else View.VISIBLE
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(64))
        }
        root.addView(soundWave)

        statusLabel = TextView(this).apply {
            text = "J.A.R.V.I.S. OS ONLINE — TAP ARC-REACTOR OR SAY \"HEY TUFFY\""
            setTextColor(Color.parseColor("#7DD3FC"))
            textSize = 10.5f
            typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
            gravity = Gravity.CENTER
            setPadding(0, dp(2), 0, dp(8))
        }
        root.addView(statusLabel)

        // Stark Tactical Command Bar + Mic button
        val inputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        inputBox = EditText(this).apply {
            hint = "Issue command to J.A.R.V.I.S. // Tuffy..."
            setHintTextColor(Color.parseColor("#38BDF8"))
            setTextColor(Color.parseColor("#E6FAFF"))
            textSize = 13.5f
            typeface = Typeface.MONOSPACE
            background = pillDrawable("#05162A", "#00F0FF", 10)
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

    private fun appendMessage(sender: String, body: String, isUser: Boolean) {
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
    }

    private fun speakText(text: String) {
        if (!config.ttsEnabled || text.isBlank()) return
        setWaveState(WaveState.SPEAKING)
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "tuffy_utt")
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
            statusLabel.text = "Ready • Say \"Hey Tuffy\" anytime"
        }
    }

    private fun submitCommand(rawText: String) {
        val text = rawText.trim()
        if (text.isEmpty()) return
        tts?.stop()
        appendMessage("You", text, isUser = true)
        if (Regex("\\b(jarvis|stark\\s+hud|arc\\s+reactor|hud\\s+mode)\\b", RegexOption.IGNORE_CASE).containsMatchIn(text)) {
            val enable = !AdaptiveMemory.isModeDeactivation(text)
            toggleJarvisHud(enable)
            val msg = if (enable) "JARVIS HUD online. All systems nominal — at your service!" else "Disengaging JARVIS HUD."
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
                applyReply(fastRes.text, fastRes.badges, fastRes.card)
                return@launch
            }

            // 2. Real-time Streaming Gemini 4 Hydrogen (words type live + speaks sentence-by-sentence!)
            var streamBubble: TextView? = null
            var spokeStreaming = false
            val aiOutcome = withContext(Dispatchers.IO) {
                try {
                    val reply = gemini.askStreaming(
                        userText = acc.normalized,
                        memoryContext = memory.buildPromptContext(),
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
                                streamBubble?.text = "Tuffy: $liveText"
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
                                    tts?.speak(sentence, mode, null, "tuffy_s_${System.nanoTime()}")
                                }
                            }
                        }
                    )
                    Triple(reply, listOf("⚡ Live Gemini 4"), null as RichCardData?)
                } catch (_: Exception) {
                    val off = localRouter.handle(acc.normalized, fastPath = false)
                    Triple(off.text, off.badges + "📴 Offline", off.card)
                }
            }

            if (aiOutcome.second.isNotEmpty()) setBadges(aiOutcome.second)
            showRichCard(aiOutcome.third)
            if (streamBubble != null) {
                streamBubble?.text = "Tuffy: ${aiOutcome.first}"
            } else {
                appendMessage("Tuffy", aiOutcome.first, isUser = false)
            }
            statusLabel.text = if (jarvisModeActive) "J.A.R.V.I.S. OS ONLINE — TAP ARC-REACTOR TO SPEAK" else "Ready • Say \"Hey Tuffy\" anytime"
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
        appendMessage("Tuffy", text, isUser = false)
        statusLabel.text = if (jarvisModeActive) "J.A.R.V.I.S. OS ONLINE — TAP ARC-REACTOR TO SPEAK" else "Ready • Say \"Hey Tuffy\" anytime"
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
                val heard = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()
                setWaveState(WaveState.IDLE)
                if (heard.isNotBlank()) {
                    val (_, trailing) = AccentNormalizer.isWakePhrase(heard)
                    submitCommand(trailing.ifBlank { heard })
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
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 2000L)
        }
        speechRecognizer?.startListening(intent)
    }

    private fun resetConversation() {
        gemini.clearHistory()
        chatColumn.removeAllViews()
        badgesRow.removeAllViews()
        cardSlot.removeAllViews()
        appendMessage("Tuffy", "Started a fresh chat! How can I help?", isUser = false)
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
            .setTitle("Tuffy Memory & Online Learning")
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
            text = "Background 'Hey Tuffy' Neural Wake"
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
            .setTitle("Tuffy Settings")
            .setView(layout)
            .setPositiveButton("Save") { _, _ ->
                config.wakeWordEnabled = wakeSwitch.isChecked
                config.ttsEnabled = ttsSwitch.isChecked
                config.geminiApiKey = apiInput.text.toString()
                if (config.wakeWordEnabled && hasMicPermission()) {
                    startBackgroundWakeService()
                } else {
                    stopService(Intent(this, TuffyVoiceService::class.java))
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
        val i = Intent(this, TuffyVoiceService::class.java)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(i)
        } else {
            startService(i)
        }
    }

    private fun registerVoiceReceiver() {
        val filter = IntentFilter().apply {
            addAction(TuffyVoiceService.ACTION_WAKE_TRIGGERED)
            addAction(TuffyVoiceService.ACTION_AUDIO_TELEMETRY)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(voiceReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("UnspecifiedRegisterReceiverFlag")
            registerReceiver(voiceReceiver, filter)
        }
    }
}
