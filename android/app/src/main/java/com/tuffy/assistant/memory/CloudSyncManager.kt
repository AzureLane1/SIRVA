package com.tuffy.assistant.memory

import android.content.Context
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import org.json.JSONObject

data class CloudSyncResult(
    val ok: Boolean,
    val badge: String,
    val message: String,
    val itemsMerged: Int = 0
)

/**
 * Two-way Google Drive / Cloud Folder sync on Android using Storage Access Framework (SAF).
 * Reads & writes `TuffyData/tuffy_cloud_sync.json` — the EXACT SAME file synced by Windows Tuffy.exe!
 */
class CloudSyncManager(
    private val context: Context,
    private val memory: AdaptiveMemory
) {
    fun syncWithFolderUri(folderUriStr: String): CloudSyncResult {
        if (folderUriStr.isBlank()) {
            return CloudSyncResult(
                ok = false,
                badge = "☁️ Pick Drive Folder",
                message = "Tap ⚙ Settings → Pick Google Drive Folder to connect Tuffy Android with your Google Drive (and Windows Tuffy.exe!)."
            )
        }
        return try {
            val rootUri = Uri.parse(folderUriStr)
            val rootDoc = DocumentFile.fromTreeUri(context, rootUri)
                ?: return CloudSyncResult(false, "☁️ Sync Error", "Could not access selected Google Drive folder. Re-pick it in Settings.")

            val dataDir = if (rootDoc.name.equals("TuffyData", ignoreCase = true)) {
                rootDoc
            } else {
                rootDoc.findFile("TuffyData") ?: rootDoc.createDirectory("TuffyData") ?: rootDoc
            }

            var merged = 0
            val existing = dataDir.findFile("tuffy_cloud_sync.json")
            if (existing != null) {
                context.contentResolver.openInputStream(existing.uri)?.bufferedReader()?.use { reader ->
                    val text = reader.readText()
                    if (text.isNotBlank()) {
                        merged = memory.importSyncJson(JSONObject(text))
                    }
                }
            }

            val outJson = memory.exportSyncJson().toString(2)
            val target = existing ?: dataDir.createFile("application/json", "tuffy_cloud_sync.json")
                ?: return CloudSyncResult(false, "☁️ Sync Error", "Could not create tuffy_cloud_sync.json in selected folder.")

            context.contentResolver.openOutputStream(target.uri, "wt")?.bufferedWriter()?.use { writer ->
                writer.write(outJson)
            }

            CloudSyncResult(
                ok = true,
                badge = "☁️ Drive Synced",
                message = "Two-way synced with Google Drive (${dataDir.name}/tuffy_cloud_sync.json) — merged $merged cross-device item(s).",
                itemsMerged = merged
            )
        } catch (e: Exception) {
            CloudSyncResult(false, "☁️ Sync Error", "Google Drive sync failed: ${e.message}")
        }
    }
}
