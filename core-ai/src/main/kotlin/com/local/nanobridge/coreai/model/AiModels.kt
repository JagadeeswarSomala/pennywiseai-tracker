package com.local.nanobridge.coreai.model

/**
 * Availability of the on-device Gemini Nano model managed by Android AICore.
 */
enum class AiStatus {
    AVAILABLE,
    DOWNLOADABLE,
    DOWNLOADING,
    UNAVAILABLE
}

/**
 * Progress events emitted when downloading Gemini Nano or a task adapter via AICore.
 */
sealed interface ModelDownloadState {
    data class Started(val bytesToDownload: Long) : ModelDownloadState
    data class Progress(val bytesDownloaded: Long) : ModelDownloadState
    data object Completed : ModelDownloadState
    data class Failed(val error: AiError) : ModelDownloadState
}

/**
 * Runtime capabilities of the active Gemini Nano model on this device.
 */
data class AiCapabilities(
    val status: AiStatus,
    val baseModelName: String? = null,
    val tokenLimit: Int? = null,
    val supportsSystemInstructions: Boolean = false,
    val supportsStructuredOutput: Boolean = false,
    val supportsCaching: Boolean = false,
    val supportsThinkingMode: Boolean = false,
    val maxImagesPerRequest: Int = 10
)

/**
 * Role for a single turn in a multi-turn conversation.
 */
enum class ChatRole {
    USER,
    MODEL
}

/**
 * Image attached to a prompt (up to 10 images per request on Gemini Nano).
 * Either [bitmap] or [uri] or [bytes] should be supplied.
 */
sealed interface AiImage {
    data class BitmapImage(val bitmap: android.graphics.Bitmap) : AiImage
    data class UriImage(val uri: android.net.Uri) : AiImage
    data class ByteArrayImage(val bytes: ByteArray) : AiImage {
        override fun equals(other: Any?): Boolean =
            other is ByteArrayImage && bytes.contentEquals(other.bytes)

        override fun hashCode(): Int = bytes.contentHashCode()
    }
}

/**
 * One message turn in a conversation.
 */
data class ChatMessage(
    val role: ChatRole,
    val text: String,
    val images: List<AiImage> = emptyList()
)

/**
 * Sampling controls for custom generation requests.
 */
data class GenerationOptions(
    val temperature: Float? = null,
    val topK: Int? = null,
    val topP: Float? = null,
    val seed: Int? = null,
    val maxOutputTokens: Int? = null,
    val candidateCount: Int? = null
)

/**
 * Complete request for custom text/multimodal or multi-turn generation.
 */
data class GenerationRequest(
    val messages: List<ChatMessage>,
    val systemInstruction: String? = null,
    val options: GenerationOptions = GenerationOptions(),
    val enableThinking: Boolean = false,
    val sessionId: String? = null
) {
    companion object {
        fun single(
            prompt: String,
            images: List<AiImage> = emptyList(),
            systemInstruction: String? = null,
            options: GenerationOptions = GenerationOptions()
        ): GenerationRequest = GenerationRequest(
            messages = listOf(ChatMessage(ChatRole.USER, prompt, images)),
            systemInstruction = systemInstruction,
            options = options
        )
    }
}

/**
 * Token accounting reported for a completed generation call.
 */
data class TokenUsage(
    val promptTokens: Int,
    val outputTokens: Int,
    val totalTokens: Int
)

/**
 * Reason generation stopped, mapped from ML Kit Candidate.FinishReason.
 */
enum class FinishReason {
    STOP,
    MAX_TOKENS,
    OTHER,
    UNKNOWN
}

/**
 * Completed response from custom generation.
 */
data class GenerationResponse(
    val text: String,
    val thoughtProcess: String? = null,
    val usage: TokenUsage? = null,
    val latencyMs: Long = 0L,
    val finishReason: FinishReason = FinishReason.UNKNOWN
)

/**
 * Incremental events emitted while streaming a response.
 */
sealed interface StreamEvent {
    data class Delta(val text: String) : StreamEvent
    data class Thought(val text: String) : StreamEvent
    data class Completed(val response: GenerationResponse) : StreamEvent
    data class Failed(val error: AiError) : StreamEvent
}
