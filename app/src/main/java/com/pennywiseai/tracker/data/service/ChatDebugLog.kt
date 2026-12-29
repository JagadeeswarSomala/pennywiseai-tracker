package com.pennywiseai.tracker.data.service

import java.time.LocalTime
import java.time.format.DateTimeFormatter
import java.util.ArrayDeque

/**
 * In-memory ring buffer recording behind-the-scenes Gemini Nano routing traces
 * so the user can view and copy-paste them straight from the Chat menu.
 */
object ChatDebugLog {
    private const val MAX_ENTRIES = 50
    private val TIME_FMT = DateTimeFormatter.ofPattern("HH:mm:ss")
    private val entries = ArrayDeque<String>()

    @Synchronized
    fun record(
        stage: String,
        userMessage: String? = null,
        latencyMs: Long? = null,
        rawOutput: String? = null,
        parsedTool: String? = null,
        rawArgs: Map<String, Any?>? = null,
        normalizedArgs: Map<String, Any?>? = null,
        note: String? = null
    ) {
        val sb = StringBuilder()
        sb.append("[").append(LocalTime.now().format(TIME_FMT)).append("] ").append(stage)
        if (latencyMs != null) sb.append(" (").append(latencyMs).append("ms)")
        if (!userMessage.isNullOrBlank()) sb.append("\n  user: ").append(userMessage)
        if (!rawOutput.isNullOrBlank()) sb.append("\n  raw: ").append(rawOutput.replace("\n", " ").take(600))
        if (!parsedTool.isNullOrBlank()) sb.append("\n  tool: ").append(parsedTool)
        if (rawArgs != null) sb.append("\n  rawArgs: ").append(rawArgs)
        if (normalizedArgs != null && normalizedArgs != rawArgs) sb.append("\n  normArgs: ").append(normalizedArgs)
        if (!note.isNullOrBlank()) sb.append("\n  note: ").append(note)

        entries.addLast(sb.toString())
        while (entries.size > MAX_ENTRIES) entries.removeFirst()
    }

    @Synchronized
    fun dump(): String = if (entries.isEmpty()) {
        "No AI debug logs recorded yet. Send a chat message first."
    } else {
        entries.joinToString("\n\n---\n\n")
    }

    @Synchronized
    fun clear() {
        entries.clear()
    }
}
