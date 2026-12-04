package com.tuffy.assistant.tools

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.camera2.CameraManager
import android.media.AudioManager
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.StatFs
import android.provider.AlarmClock
import android.provider.Settings
import android.view.KeyEvent
import java.net.Inet4Address
import java.net.NetworkInterface
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale

/**
 * Native Android device controls matching Windows Tuffy's laptop tools:
 * Brightness, Volume/Mute, Media Playback, Open ANY Installed App, Flashlight,
 * Battery Health & Temp, System RAM/Storage/CPU/Wi-Fi Monitor, Timers/Alarms,
 * and Smart Mode Presets (ON & OFF with state snapshot & restore!).
 */
class AndroidDeviceTools(
    private val context: Context,
    private val onTimerFinished: ((String) -> Unit)? = null
) {
    private val audio = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val handler = Handler(Looper.getMainLooper())
    private val activeTimers = LinkedHashMap<String, Runnable>()

    // Active Smart Mode preset snapshot so "off study mode" restores previous settings cleanly!
    private var activePreset: String = ""
    private var prevVolume: Int? = null
    private var prevMuted: Boolean? = null
    private var activePresetTimerLabel: String = ""

    fun getCurrentTimeAndDate(): ToolOutcome {
        val now = LocalDateTime.now()
        val time = now.format(DateTimeFormatter.ofPattern("h:mm a"))
        val date = now.format(DateTimeFormatter.ofPattern("EEEE, MMMM d, yyyy"))
        return ToolOutcome(true, "It's $time on $date.", listOf("🕒 $time"), RichCardData("metric", "Current Time", date, time))
    }

    fun setVolume(percent: Int): ToolOutcome {
        val pct = percent.coerceIn(0, 100)
        val maxVol = audio.getStreamMaxVolume(AudioManager.STREAM_MUSIC)
        val target = ((pct / 100.0) * maxVol).toInt().coerceIn(0, maxVol)
        audio.setStreamVolume(AudioManager.STREAM_MUSIC, target, 0)
        return ToolOutcome(true, "Set media volume to $pct%.", listOf("🔊 Volume → $pct%"))
    }

    fun adjustVolume(deltaPct: Int): ToolOutcome {
        val maxVol = audio.getStreamMaxVolume(AudioManager.STREAM_MUSIC).coerceAtLeast(1)
        val curPct = (audio.getStreamVolume(AudioManager.STREAM_MUSIC) * 100) / maxVol
        return setVolume(curPct + deltaPct)
    }

    fun setMute(muted: Boolean): ToolOutcome {
        audio.adjustStreamVolume(
            AudioManager.STREAM_MUSIC,
            if (muted) AudioManager.ADJUST_MUTE else AudioManager.ADJUST_UNMUTE,
            0
        )
        val label = if (muted) "Muted" else "Unmuted"
        return ToolOutcome(true, "$label device audio.", listOf("🔇 Audio $label"))
    }

    fun setBrightness(percent: Int): ToolOutcome {
        val pct = percent.coerceIn(5, 100)
        return if (Settings.System.canWrite(context)) {
            Settings.System.putInt(context.contentResolver, Settings.System.SCREEN_BRIGHTNESS_MODE, Settings.System.SCREEN_BRIGHTNESS_MODE_MANUAL)
            Settings.System.putInt(context.contentResolver, Settings.System.SCREEN_BRIGHTNESS, (pct * 255) / 100)
            ToolOutcome(true, "Set screen brightness to $pct%.", listOf("☀️ Brightness → $pct%"))
        } else {
            ToolOutcome(true, "Set brightness target to $pct% (grant 'Modify system settings' in Android Settings for full system-wide control).", listOf("☀️ Brightness → $pct%"))
        }
    }

    fun controlMedia(action: String): ToolOutcome {
        val keyCode = when (action.lowercase()) {
            "next" -> KeyEvent.KEYCODE_MEDIA_NEXT
            "previous" -> KeyEvent.KEYCODE_MEDIA_PREVIOUS
            "stop" -> KeyEvent.KEYCODE_MEDIA_STOP
            else -> KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE
        }
        audio.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, keyCode))
        audio.dispatchMediaKeyEvent(KeyEvent(KeyEvent.ACTION_UP, keyCode))
        return ToolOutcome(true, "Sent media $action command.", listOf("🎵 Media: ${action.replaceFirstChar { it.uppercase() }}"))
    }

    fun setFlashlight(enabled: Boolean): ToolOutcome {
        return try {
            val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val camId = cm.cameraIdList.firstOrNull() ?: return ToolOutcome(false, "No camera flash found.")
            cm.setTorchMode(camId, enabled)
            val s = if (enabled) "ON" else "OFF"
            ToolOutcome(true, "Flashlight turned $s.", listOf("🔦 Flash $s"))
        } catch (e: Exception) {
            ToolOutcome(false, "Could not toggle flashlight: ${e.message}")
        }
    }

    fun checkBatteryHealth(): ToolOutcome {
        val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val pct = if (level >= 0 && scale > 0) (level * 100) / scale else -1
        val tempC = (intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0
        val voltMv = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0) ?: 0
        val statusCode = intent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val healthCode = intent?.getIntExtra(BatteryManager.EXTRA_HEALTH, BatteryManager.BATTERY_HEALTH_GOOD) ?: BatteryManager.BATTERY_HEALTH_GOOD

        val healthLabel = when (healthCode) {
            BatteryManager.BATTERY_HEALTH_GOOD -> "Good"
            BatteryManager.BATTERY_HEALTH_OVERHEAT -> "Overheating"
            BatteryManager.BATTERY_HEALTH_DEAD -> "Degraded"
            BatteryManager.BATTERY_HEALTH_COLD -> "Cold"
            else -> "Normal"
        }
        val charging = statusCode == BatteryManager.BATTERY_STATUS_CHARGING || statusCode == BatteryManager.BATTERY_STATUS_FULL
        val summary = "Battery is at $pct% (${if (charging) "Charging" else "On Battery"}), Health: $healthLabel, Temp: ${String.format(Locale.US, "%.1f°C", tempC)}."
        val rows = listOf(
            "Charge Level" to "$pct% (${if (charging) "Charging" else "Discharging"})",
            "Battery Health" to healthLabel,
            "Temperature" to String.format(Locale.US, "%.1f °C", tempC),
            "Voltage" to "${voltMv} mV"
        )
        return ToolOutcome(true, summary, listOf("🔋 $pct% • $healthLabel"), RichCardData("terminal", "Android Battery Health", "Hardware Diagnostics", "$pct%", items = rows))
    }

    fun getSystemStatus(): ToolOutcome {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val totalRamGb = mi.totalMem / (1024.0 * 1024.0 * 1024.0)
        val availRamGb = mi.availMem / (1024.0 * 1024.0 * 1024.0)
        val usedRamPct = (((mi.totalMem - mi.availMem) * 100.0) / mi.totalMem.coerceAtLeast(1)).toInt()

        val stat = StatFs(Environment.getDataDirectory().path)
        val totalDiskGb = stat.totalBytes / (1024.0 * 1024.0 * 1024.0)
        val freeDiskGb = stat.availableBytes / (1024.0 * 1024.0 * 1024.0)
        val cores = Runtime.getRuntime().availableProcessors()

        val rows = listOf(
            "RAM Usage" to String.format(Locale.US, "%d%% (%.1f / %.1f GB free)", usedRamPct, availRamGb, totalRamGb),
            "Storage Free" to String.format(Locale.US, "%.1f / %.1f GB", freeDiskGb, totalDiskGb),
            "CPU Cores" to "$cores cores • Android ${android.os.Build.VERSION.RELEASE}",
            "Device" to "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}"
        )
        return ToolOutcome(
            true,
            "RAM is at $usedRamPct% with ${String.format(Locale.US, "%.1f GB", freeDiskGb)} storage free.",
            listOf("⚡ RAM $usedRamPct%"),
            RichCardData("terminal", "Android System Monitor", "Live Device Status", items = rows)
        )
    }

    fun getNetworkInfo(): ToolOutcome {
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val net = cm.activeNetwork
        val caps = cm.getNetworkCapabilities(net)
        val type = when {
            caps == null -> "Offline"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "Wi-Fi Connected"
            caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "Mobile Data"
            else -> "Connected"
        }
        var ip = "Unavailable"
        try {
            val ifaces = NetworkInterface.getNetworkInterfaces()
            while (ifaces.hasMoreElements()) {
                val addrs = ifaces.nextElement().inetAddresses
                while (addrs.hasMoreElements()) {
                    val a = addrs.nextElement()
                    if (!a.isLoopbackAddress && a is Inet4Address) {
                        ip = a.hostAddress ?: ip
                    }
                }
            }
        } catch (_: Exception) {}
        return ToolOutcome(
            true,
            "Network status: $type (IP: $ip).",
            listOf("📶 $type"),
            RichCardData("terminal", "Network Diagnostics", type, items = listOf("Connection" to type, "Local IPv4" to ip))
        )
    }

    fun openApp(query: String): ToolOutcome {
        val q = query.trim().lowercase()
        val pm = context.packageManager
        val intent = Intent(Intent.ACTION_MAIN, null).addCategory(Intent.CATEGORY_LAUNCHER)
        val apps = pm.queryIntentActivities(intent, 0)
        val match = apps.firstOrNull { it.loadLabel(pm).toString().lowercase() == q }
            ?: apps.firstOrNull { it.loadLabel(pm).toString().lowercase().contains(q) }
            ?: apps.firstOrNull { it.activityInfo.packageName.lowercase().contains(q.replace(" ", "")) }

        if (match == null) {
            return ToolOutcome(false, "I couldn't find an installed app matching '$query'.")
        }
        val launch = pm.getLaunchIntentForPackage(match.activityInfo.packageName)
            ?: return ToolOutcome(false, "Couldn't launch '${match.loadLabel(pm)}'.")
        launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        context.startActivity(launch)
        val name = match.loadLabel(pm).toString()
        return ToolOutcome(true, "Opened $name.", listOf("📱 $name"))
    }

    fun setTimer(minutes: Double, label: String = "Timer"): ToolOutcome {
        val ms = (minutes * 60_000.0).toLong().coerceAtLeast(1000L)
        val cleanLabel = label.ifBlank { "Timer" }
        val r = Runnable {
            activeTimers.remove(cleanLabel)
            onTimerFinished?.invoke(cleanLabel)
        }
        activeTimers[cleanLabel]?.let { handler.removeCallbacks(it) }
        activeTimers[cleanLabel] = r
        handler.postDelayed(r, ms)

        val human = if (minutes >= 1.0) "${minutes.toInt()} min" else "${(minutes * 60).toInt()} sec"
        return ToolOutcome(true, "Started a $human timer for '$cleanLabel'.", listOf("⏱️ Timer: $human"))
    }

    fun cancelTimer(label: String = ""): ToolOutcome {
        if (label.isBlank()) {
            val n = activeTimers.size
            activeTimers.values.forEach { handler.removeCallbacks(it) }
            activeTimers.clear()
            return ToolOutcome(true, "Cancelled $n active timer(s).", listOf("Timers Cleared"))
        }
        val removed = activeTimers.remove(label)
        if (removed != null) {
            handler.removeCallbacks(removed)
            return ToolOutcome(true, "Stopped the $label timer.", listOf("Timer Stopped"))
        }
        return ToolOutcome(true, "No '$label' timer was running.")
    }

    fun setAlarm(hour: Int, minute: Int, label: String = "Tuffy Alarm"): ToolOutcome {
        return try {
            val i = Intent(AlarmClock.ACTION_SET_ALARM).apply {
                putExtra(AlarmClock.EXTRA_HOUR, hour.coerceIn(0, 23))
                putExtra(AlarmClock.EXTRA_MINUTES, minute.coerceIn(0, 59))
                putExtra(AlarmClock.EXTRA_MESSAGE, label)
                putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(i)
            val tStr = String.format(Locale.US, "%02d:%02d", hour, minute)
            ToolOutcome(true, "Alarm set for $tStr ($label).", listOf("⏰ Alarm $tStr"))
        } catch (e: Exception) {
            ToolOutcome(false, "Could not set alarm: ${e.message}")
        }
    }

    fun getActivePreset(): String = activePreset

    fun runPresetMode(presetName: String): ToolOutcome {
        val key = presetName.trim().lowercase()
        if (activePreset.isEmpty()) {
            val maxVol = audio.getStreamMaxVolume(AudioManager.STREAM_MUSIC).coerceAtLeast(1)
            prevVolume = (audio.getStreamVolume(AudioManager.STREAM_MUSIC) * 100) / maxVol
            prevMuted = audio.isStreamMute(AudioManager.STREAM_MUSIC)
        }
        val badges = ArrayList<String>()
        val desc: String
        when {
            "study" in key -> {
                setBrightness(55); setMute(true); setTimer(25.0, "Study Session")
                activePreset = "study mode"; activePresetTimerLabel = "Study Session"
                badges.addAll(listOf("☀️ Brightness → 55%", "🔇 Audio Muted", "⏱️ Timer: 25 min", "⚡ Study Mode"))
                desc = "Set brightness to 55%, muted distractions, and started a 25-minute Study timer."
            }
            "focus" in key -> {
                setBrightness(60); setMute(true); setTimer(45.0, "Deep Focus")
                activePreset = "focus mode"; activePresetTimerLabel = "Deep Focus"
                badges.addAll(listOf("☀️ Brightness → 60%", "🔇 Audio Muted", "⏱️ Timer: 45 min", "⚡ Focus Mode"))
                desc = "Set brightness to 60%, muted audio, and started a 45-minute Deep Focus timer."
            }
            "night" in key -> {
                setBrightness(20); setVolume(25)
                activePreset = "night mode"; activePresetTimerLabel = ""
                badges.addAll(listOf("☀️ Brightness → 20%", "🔊 Volume → 25%", "⚡ Night Mode"))
                desc = "Dimmed screen to 20% and lowered volume to 25% for late-night comfort."
            }
            "battery" in key -> {
                setBrightness(25); setVolume(30)
                val b = checkBatteryHealth()
                activePreset = "battery saver"; activePresetTimerLabel = ""
                badges.addAll(listOf("☀️ Brightness → 25%", "⚡ Battery Saver"))
                return ToolOutcome(true, "Activated Battery Saver — ${b.text}", badges, b.card)
            }
            "morning" in key -> {
                setBrightness(75)
                val w = SiriTools.getWeather()
                activePreset = "morning routine"; activePresetTimerLabel = ""
                badges.addAll(listOf("☀️ Brightness → 75%", "⚡ Morning Routine"))
                return ToolOutcome(true, "Good morning! ${w.text}", badges, w.card)
            }
            else -> return ToolOutcome(false, "Unknown preset '$presetName'.")
        }
        return ToolOutcome(true, "Activated ${activePreset.replaceFirstChar { it.uppercase() }} — $desc", badges)
    }

    fun stopPresetMode(presetName: String = ""): ToolOutcome {
        val target = presetName.trim().lowercase().ifEmpty { activePreset }.ifEmpty { "smart mode" }
        val restored = ArrayList<String>()
        val badges = ArrayList<String>()

        val timerToStop = activePresetTimerLabel.ifEmpty {
            when {
                "study" in target -> "Study Session"
                "focus" in target -> "Deep Focus"
                else -> ""
            }
        }
        if (timerToStop.isNotEmpty() && activeTimers.containsKey(timerToStop)) {
            cancelTimer(timerToStop)
            restored.add("stopped the $timerToStop timer")
            badges.add("Timer Stopped")
        }

        if ("study" in target || "focus" in target || target == "smart mode") {
            setMute(prevMuted ?: false)
            restored.add("unmuted audio")
            badges.add("🔊 Unmuted")
        }
        prevVolume?.let {
            if ("night" in target || "battery" in target) {
                setVolume(it)
                restored.add("restored volume to $it%")
            }
        }
        setBrightness(75)
        restored.add("restored brightness to 75%")

        val title = target.split(" ").joinToString(" ") { it.replaceFirstChar { c -> c.uppercase() } }
        badges.add("✅ $title Off")
        activePreset = ""
        activePresetTimerLabel = ""
        prevVolume = null
        prevMuted = null

        return ToolOutcome(true, "Turned off $title — ${restored.joinToString(", ")}.", badges)
    }
}
