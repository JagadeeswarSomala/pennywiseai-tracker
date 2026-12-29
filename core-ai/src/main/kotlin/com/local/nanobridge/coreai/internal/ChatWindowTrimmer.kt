package com.local.nanobridge.coreai.internal

import com.local.nanobridge.coreai.model.ChatMessage
import com.local.nanobridge.coreai.model.ChatRole

/**
 * Pure-Kotlin helper that trims old conversation turns so prompts stay safely inside
 * Gemini Nano's ~4,000-token context window.
 *
 * Uses a conservative estimate (~4 characters per token, plus a per-image soft-token budget)
 * so callers can trim offline without extra IPC round-trips.
 */
object ChatWindowTrimmer {
    const val DEFAULT_MAX_INPUT_TOKENS = 3_200
    const val ESTIMATED_CHARS_PER_TOKEN = 4
    const val ESTIMATED_TOKENS_PER_IMAGE = 260

    fun estimateTokens(text: String, imageCount: Int = 0): Int {
        val textTokens = if (text.isEmpty()) 0 else (text.length + ESTIMATED_CHARS_PER_TOKEN - 1) / ESTIMATED_CHARS_PER_TOKEN
        return textTokens + (imageCount * ESTIMATED_TOKENS_PER_IMAGE)
    }

    fun estimateTokens(message: ChatMessage): Int =
        estimateTokens(message.text, message.images.size) + 4 // role framing overhead

    fun trimToFit(
        messages: List<ChatMessage>,
        systemInstruction: String? = null,
        maxInputTokens: Int = DEFAULT_MAX_INPUT_TOKENS
    ): List<ChatMessage> {
        if (messages.isEmpty()) return emptyList()

        val systemCost = systemInstruction?.let { estimateTokens(it) + 8 } ?: 0
        val budget = (maxInputTokens - systemCost).coerceAtLeast(128)

        val kept = ArrayDeque<ChatMessage>()
        var used = 0

        for (i in messages.lastIndex downTo 0) {
            val msg = messages[i]
            val cost = estimateTokens(msg)
            // Always preserve the latest message even if it alone is close to budget.
            if (kept.isNotEmpty() && used + cost > budget) break
            kept.addFirst(msg)
            used += cost
        }

        // Ensure conversation history begins on a USER turn when possible.
        while (kept.size > 1 && kept.first().role != ChatRole.USER) {
            kept.removeFirst()
        }

        return kept.toList()
    }
}
