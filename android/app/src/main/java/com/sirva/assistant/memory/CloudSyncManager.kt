package com.sirva.assistant.memory

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder

data class CloudSyncResult(
    val ok: Boolean,
    val badge: String,
    val message: String,
    val itemsMerged: Int = 0
)

/**
 * Two-way Cloud Sync on Android:
 * 1. Vercel Cloud KV (`/api/sync`) — instant cross-device sync with Windows `SIRVA.exe` once Upstash Redis is connected.
 * 2. Google Drive / Cloud Folder (`SirvaData/sirva_cloud_sync.json`) via Storage Access Framework (SAF).
 */
class CloudSyncManager(
    private val context: Context,
    private val memory: AdaptiveMemory
) {
    companion object {
        private const val CONV_PREFS_NAME = "sirva_active_conversation"
        private const val ARCHIVED_KEY = "archived_conversations"
        private const val DEFAULT_CLIENT_KEY = "tuffy-cloud-client"
    }

    private fun readArchivedConversations(): JSONArray {
        return try {
            val prefs = context.getSharedPreferences(CONV_PREFS_NAME, Context.MODE_PRIVATE)
            JSONArray(prefs.getString(ARCHIVED_KEY, "[]") ?: "[]")
        } catch (_: Exception) {
            JSONArray()
        }
    }

    private fun mergeArchivedConversations(remoteArr: JSONArray?): Int {
        if (remoteArr == null || remoteArr.length() == 0) return 0
        val prefs = context.getSharedPreferences(CONV_PREFS_NAME, Context.MODE_PRIVATE)
        val localArr = readArchivedConversations()
        val seenIds = HashSet<String>()
        val seenSummaries = HashSet<String>()
        val combined = ArrayList<JSONObject>()

        for (i in 0 until localArr.length()) {
            val obj = localArr.optJSONObject(i) ?: continue
            combined.add(obj)
            val sid = obj.optString("session_id", "").trim()
            if (sid.isNotEmpty()) seenIds.add(sid)
            val sum = obj.optString("summary", "").trim().lowercase()
            if (sum.isNotEmpty()) seenSummaries.add(sum)
        }

        var added = 0
        for (i in 0 until remoteArr.length()) {
            val obj = remoteArr.optJSONObject(i) ?: continue
            val sid = obj.optString("session_id", "").trim()
            val summary = obj.optString("summary", "").trim()
            val title = obj.optString("title", "").trim()
            if (summary.isEmpty() && title.isEmpty()) continue
            if ((sid.isNotEmpty() && sid in seenIds) || (summary.isNotEmpty() && summary.lowercase() in seenSummaries)) {
                continue
            }
            val normalized = JSONObject()
                .put("session_id", sid.ifEmpty { "sync_${System.currentTimeMillis()}_$i" })
                .put("archived_at", obj.opt("archived_at") ?: System.currentTimeMillis())
                .put("title", title.ifEmpty { summary.take(72) })
                .put("summary", summary.ifEmpty { title })
            combined.add(normalized)
            if (sid.isNotEmpty()) seenIds.add(sid)
            if (summary.isNotEmpty()) seenSummaries.add(summary.lowercase())
            added += 1
        }

        if (added > 0) {
            val trimmed = combined.takeLast(40)
            val outArr = JSONArray()
            for (item in trimmed) outArr.put(item)
            prefs.edit().putString(ARCHIVED_KEY, outArr.toString()).apply()
        }
        return added
    }

    private fun buildSyncPayload(): JSONObject {
        val out = memory.exportSyncJson()
        out.put("version", 2)
        out.put("archived_conversations", readArchivedConversations())
        return out
    }

    /** Two-way lossless sync with `<backendUrl>/api/sync` (Vercel Fluid Compute + Upstash Redis). */
    fun syncWithBackend(backendUrl: String, userId: String = "default"): CloudSyncResult {
        val base = backendUrl.trim().trimEnd('/')
        if (!base.startsWith("http://") && !base.startsWith("https://")) {
            return CloudSyncResult(false, "☁️ No Server", "No Cloud Backend URL configured.")
        }
        val encodedUser = URLEncoder.encode(userId.ifBlank { "default" }, "UTF-8")
        val endpoint = "$base/api/sync?user=$encodedUser"

        var merged = 0
        // 1. GET existing snapshot from Vercel KV
        var getConn: HttpURLConnection? = null
        try {
            getConn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 6000
                readTimeout = 6000
                setRequestProperty("Accept", "application/json")
                setRequestProperty("x-sirva-client-key", DEFAULT_CLIENT_KEY)
            }
            val code = getConn.responseCode
            if (code == 404 || code == 405 || code == 501) {
                return CloudSyncResult(
                    ok = false,
                    badge = "☁️ Redis Needed",
                    message = "Vercel Cloud Sync isn't connected yet. In Vercel, open Storage → Create Database → Upstash Redis and redeploy."
                )
            }
            if (code in 200..299) {
                val text = getConn.inputStream.bufferedReader().use { it.readText() }
                if (text.isNotBlank()) {
                    val parsed = JSONObject(text)
                    val snap = parsed.optJSONObject("snapshot")
                    if (snap != null) {
                        merged += memory.importSyncJson(snap)
                        merged += mergeArchivedConversations(snap.optJSONArray("archived_conversations"))
                    }
                }
            } else {
                return CloudSyncResult(false, "☁️ Sync Error", "Vercel /api/sync GET failed (HTTP $code).")
            }
        } catch (e: Exception) {
            return CloudSyncResult(false, "☁️ Sync Error", "Could not reach Vercel /api/sync: ${e.message}")
        } finally {
            getConn?.disconnect()
        }

        // 2. POST combined snapshot back to Vercel KV
        var postConn: HttpURLConnection? = null
        return try {
            val payloadBytes = buildSyncPayload().toString().toByteArray(Charsets.UTF_8)
            postConn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 6000
                readTimeout = 8000
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("x-sirva-client-key", DEFAULT_CLIENT_KEY)
            }
            postConn.outputStream.use { it.write(payloadBytes) }
            val code = postConn.responseCode
            if (code in 200..299) {
                CloudSyncResult(
                    ok = true,
                    badge = "☁️ Vercel Synced",
                    message = "Two-way synced memory & saved chats with Vercel Cloud ($base/api/sync) — merged $merged cross-device item(s).",
                    itemsMerged = merged
                )
            } else {
                CloudSyncResult(false, "☁️ Sync Error", "Vercel /api/sync POST failed (HTTP $code).")
            }
        } catch (e: Exception) {
            CloudSyncResult(false, "☁️ Sync Error", "Could not push to Vercel /api/sync: ${e.message}")
        } finally {
            postConn?.disconnect()
        }
    }

    fun syncWithFolderUri(folderUriStr: String): CloudSyncResult {
        if (folderUriStr.isBlank()) {
            return CloudSyncResult(
                ok = false,
                badge = "☁️ Pick Drive Folder",
                message = "Tap ⚙ Settings → Pick Google Drive Folder to connect Sirva Android with your Google Drive (and Windows Sirva.exe!)."
            )
        }
        return try {
            val rootUri = Uri.parse(folderUriStr)
            val rootDoc = DocumentFile.fromTreeUri(context, rootUri)
                ?: return CloudSyncResult(false, "☁️ Sync Error", "Could not access selected Google Drive folder. Re-pick it in Settings.")

            val dataDir = if (rootDoc.name.equals("SirvaData", ignoreCase = true)) {
                rootDoc
            } else {
                rootDoc.findFile("SirvaData") ?: rootDoc.createDirectory("SirvaData") ?: rootDoc
            }

            var merged = 0
            val existing = dataDir.findFile("sirva_cloud_sync.json")
            if (existing != null) {
                context.contentResolver.openInputStream(existing.uri)?.bufferedReader()?.use { reader ->
                    val text = reader.readText()
                    if (text.isNotBlank()) {
                        val remoteObj = JSONObject(text)
                        merged += memory.importSyncJson(remoteObj)
                        merged += mergeArchivedConversations(remoteObj.optJSONArray("archived_conversations"))
                    }
                }
            }

            val outJson = buildSyncPayload().toString(2)
            val target = existing ?: dataDir.createFile("application/json", "sirva_cloud_sync.json")
                ?: return CloudSyncResult(false, "☁️ Sync Error", "Could not create sirva_cloud_sync.json in selected folder.")

            context.contentResolver.openOutputStream(target.uri, "wt")?.bufferedWriter()?.use { writer ->
                writer.write(outJson)
            }

            CloudSyncResult(
                ok = true,
                badge = "☁️ Drive Synced",
                message = "Two-way synced with Google Drive (${dataDir.name}/sirva_cloud_sync.json) — merged $merged cross-device item(s).",
                itemsMerged = merged
            )
        } catch (e: Exception) {
            CloudSyncResult(false, "☁️ Sync Error", "Google Drive sync failed: ${e.message}")
        }
    }

    /** Sync with Vercel Cloud KV (/api/sync) AND Google Drive folder (if selected). */
    fun syncAll(folderUriStr: String, backendUrl: String): CloudSyncResult {
        val remoteRes = if (backendUrl.isNotBlank()) syncWithBackend(backendUrl) else CloudSyncResult(false, "", "")
        val driveRes = if (folderUriStr.isNotBlank()) syncWithFolderUri(folderUriStr) else CloudSyncResult(false, "", "")

        if (remoteRes.ok && driveRes.ok) {
            val total = remoteRes.itemsMerged + driveRes.itemsMerged
            return CloudSyncResult(
                ok = true,
                badge = "☁️ Vercel + Drive Synced",
                message = "Two-way synced with both Vercel Cloud & Google Drive — merged $total cross-device item(s).",
                itemsMerged = total
            )
        }
        if (remoteRes.ok) return remoteRes
        if (driveRes.ok) return driveRes
        if (folderUriStr.isNotBlank()) return driveRes
        if (backendUrl.isNotBlank()) return remoteRes
        return CloudSyncResult(
            ok = false,
            badge = "☁️ Sync Setup",
            message = "Connect Upstash Redis on your Vercel server OR pick a Google Drive folder in ⚙ Settings to enable cross-device sync."
        )
    }
}
