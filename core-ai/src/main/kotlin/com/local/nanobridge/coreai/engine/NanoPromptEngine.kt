package com.local.nanobridge.coreai.engine

import android.os.SystemClock
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.ExperimentalGenAiApi
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.prompt.Candidate
import com.google.mlkit.genai.prompt.Content
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.GenerativeModel
import com.google.mlkit.genai.prompt.ImagePart
import com.google.mlkit.genai.prompt.SystemInstruction
import com.google.mlkit.genai.prompt.TextPart
import com.local.nanobridge.coreai.internal.AiErrorMapper
import com.local.nanobridge.coreai.internal.ChatWindowTrimmer
import com.local.nanobridge.coreai.internal.RetryExecutor
import com.local.nanobridge.coreai.model.AiCapabilities
import com.local.nanobridge.coreai.model.AiError
import com.local.nanobridge.coreai.model.AiErrorCode
import com.local.nanobridge.coreai.model.AiImage
import com.local.nanobridge.coreai.model.AiResult
import com.local.nanobridge.coreai.model.AiStatus
import com.local.nanobridge.coreai.model.ChatMessage
import com.local.nanobridge.coreai.model.ChatRole
import com.local.nanobridge.coreai.model.FinishReason
import com.local.nanobridge.coreai.model.GenerationRequest
import com.local.nanobridge.coreai.model.GenerationResponse
import com.local.nanobridge.coreai.model.ModelDownloadState
import com.local.nanobridge.coreai.model.StreamEvent
import com.local.nanobridge.coreai.model.TokenUsage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.map
import java.io.Closeable

/**
 * Direct wrapper over ML Kit `genai-prompt` ([GenerativeModel]) for custom text,
 * multimodal (up to 10 images), system instructions, and multi-turn conversations.
 */
@OptIn(ExperimentalGenAiApi::class)
internal class NanoPromptEngine(
    private val executor: RetryExecutor,
    private val modelProvider: () -> GenerativeModel = { Generation.getClient() }
) : Closeable {

    private var cachedModel: GenerativeModel? = null
    private var cachedSystemPromptSupport: Boolean? = null
    private var cachedTokenLimit: Int? = null

    private fun model(): GenerativeModel {
        return cachedModel ?: modelProvider().also { cachedModel = it }
    }

    suspend fun getStatus(): AiStatus = try {
        when (model().checkStatus()) {
            FeatureStatus.AVAILABLE -> AiStatus.AVAILABLE
            FeatureStatus.DOWNLOADABLE -> AiStatus.DOWNLOADABLE
            FeatureStatus.DOWNLOADING -> AiStatus.DOWNLOADING
            else -> AiStatus.UNAVAILABLE
        }
    } catch (_: Throwable) {
        AiStatus.UNAVAILABLE
    }

    fun downloadModel(): Flow<ModelDownloadState> = model()
        .download()
        .map { status ->
            when (status) {
                is DownloadStatus.DownloadStarted -> ModelDownloadState.Started(status.bytesToDownload)
                is DownloadStatus.DownloadProgress -> ModelDownloadState.Progress(status.totalBytesDownloaded)
                DownloadStatus.DownloadCompleted -> ModelDownloadState.Completed
                is DownloadStatus.DownloadFailed -> ModelDownloadState.Failed(AiErrorMapper.map(status.e))
                else -> ModelDownloadState.Progress(0L)
            }
        }
        .catch { throwable ->
            emit(ModelDownloadState.Failed(AiErrorMapper.map(throwable)))
        }

    suspend fun warmup(): AiResult<Unit> = executor.execute("warmup") {
        model().warmup()
    }

    suspend fun getCapabilities(): AiCapabilities {
        val status = getStatus()
        if (status == AiStatus.UNAVAILABLE) {
            return AiCapabilities(status = status)
        }

        val m = model()
        val baseModelName = runCatching { m.getBaseModelName() }.getOrNull()
        val tokenLimit = runCatching { m.getTokenLimit() }.getOrNull()?.takeIf { it > 0 }
        cachedTokenLimit = tokenLimit
        val systemPrompt = runCatching { m.isSystemPromptAvailable() }.getOrNull() ?: false
        val structured = runCatching { m.isStructuredOutputFeatureAvailable() }.getOrNull() ?: false
        val caching = runCatching { m.isCachingFeatureAvailable() }.getOrNull() ?: false
        val thinking = runCatching { m.isThinkingModeAvailable() }.getOrNull() ?: false
        cachedSystemPromptSupport = systemPrompt

        return AiCapabilities(
            status = status,
            baseModelName = baseModelName,
            tokenLimit = tokenLimit,
            supportsSystemInstructions = systemPrompt,
            supportsStructuredOutput = structured,
            supportsCaching = caching,
            supportsThinkingMode = thinking,
            maxImagesPerRequest = MAX_IMAGES_PER_REQUEST
        )
    }

    suspend fun countTokens(request: GenerationRequest): AiResult<Int> =
        executor.execute("countTokens", requiresForeground = false) {
            val built = buildSdkRequest(request)
            model().countTokens(built).totalTokens
        }

    suspend fun generate(request: GenerationRequest): AiResult<GenerationResponse> =
        executor.execute("generate") {
            val startedAt = SystemClock.elapsedRealtime()
            val built = buildSdkRequest(request)
            val response = model().generateContent(built)
            val candidate = response.candidates.firstOrNull()
            val text = candidate?.text.orEmpty()
            val thought = response.thoughtProcess
                .mapNotNull { it.text }
                .joinToString("")
                .takeIf { it.isNotEmpty() }
            val usage = response.usageMetadata?.let {
                TokenUsage(
                    promptTokens = it.promptTokenCount,
                    outputTokens = it.candidatesTokenCount,
                    totalTokens = it.totalTokenCount
                )
            }
            GenerationResponse(
                text = text,
                thoughtProcess = thought,
                usage = usage,
                latencyMs = SystemClock.elapsedRealtime() - startedAt,
                finishReason = mapFinishReason(candidate?.finishReason)
            )
        }

    fun generateStream(request: GenerationRequest): Flow<StreamEvent> = flow {
        val startedAt = SystemClock.elapsedRealtime()
        val fullText = StringBuilder()
        val fullThought = StringBuilder()
        var lastUsage: TokenUsage? = null
        var lastFinishReason = FinishReason.UNKNOWN

        val result = executor.execute("generateStream") {
            val built = buildSdkRequest(request)
            model().generateContentStream(built).collect { chunk ->
                val thoughtChunk = chunk.thoughtProcess.joinToString("") { it.text.orEmpty() }
                if (thoughtChunk.isNotEmpty()) {
                    fullThought.append(thoughtChunk)
                    emit(StreamEvent.Thought(thoughtChunk))
                }
                val candidate = chunk.candidates.firstOrNull()
                val textChunk = candidate?.text.orEmpty()
                if (textChunk.isNotEmpty()) {
                    fullText.append(textChunk)
                    emit(StreamEvent.Delta(textChunk))
                }
                candidate?.finishReason?.let { lastFinishReason = mapFinishReason(it) }
                chunk.usageMetadata?.let {
                    lastUsage = TokenUsage(
                        promptTokens = it.promptTokenCount,
                        outputTokens = it.candidatesTokenCount,
                        totalTokens = it.totalTokenCount
                    )
                }
            }
        }

        when (result) {
            is AiResult.Success -> emit(
                StreamEvent.Completed(
                    GenerationResponse(
                        text = fullText.toString(),
                        thoughtProcess = fullThought.toString().takeIf { it.isNotEmpty() },
                        usage = lastUsage,
                        latencyMs = SystemClock.elapsedRealtime() - startedAt,
                        finishReason = lastFinishReason
                    )
                )
            )

            is AiResult.Failure -> emit(StreamEvent.Failed(result.error))
        }
    }.catch { throwable ->
        if (throwable is CancellationException) throw throwable
        emit(StreamEvent.Failed(AiErrorMapper.map(throwable)))
    }

    private suspend fun buildSdkRequest(request: GenerationRequest): GenerateContentRequest {
        val totalImages = request.messages.sumOf { it.images.size }
        if (totalImages > MAX_IMAGES_PER_REQUEST) {
            throw IllegalArgumentException("At most $MAX_IMAGES_PER_REQUEST images are supported per request (got $totalImages).")
        }
        if (request.messages.isEmpty()) {
            throw IllegalArgumentException("GenerationRequest must include at least one message.")
        }

        val supportsSystemPrompt = cachedSystemPromptSupport
            ?: runCatching { model().isSystemPromptAvailable() }.getOrNull()
                ?.also { cachedSystemPromptSupport = it }
            ?: false

        val requestedMaxOutput = request.options.maxOutputTokens ?: DEFAULT_MAX_OUTPUT_TOKENS
        val outputReserve = maxOf(DEFAULT_OUTPUT_RESERVE, requestedMaxOutput)
        val tokenBudget = (
            cachedTokenLimit
                ?: runCatching { model().getTokenLimit() }.getOrNull()?.takeIf { it > 0 }
                    ?.also { cachedTokenLimit = it }
                ?: 4_000
            ).let { (it - outputReserve).coerceAtLeast(512) }

        val trimmed = ChatWindowTrimmer.trimToFit(
            messages = request.messages,
            systemInstruction = request.systemInstruction,
            maxInputTokens = tokenBudget
        )

        val effectiveMessages = if (!request.systemInstruction.isNullOrBlank() && !supportsSystemPrompt) {
            // Fallback for older Nano 2 devices that don't support native system instructions.
            prependInstructionToFirstUserTurn(trimmed, request.systemInstruction)
        } else {
            trimmed
        }

        val contents = effectiveMessages.map { message ->
            Content.Builder().apply {
                role(if (message.role == ChatRole.USER) Content.Role.USER else Content.Role.MODEL)
                message.images.forEach { addPart(it.toImagePart()) }
                if (message.text.isNotEmpty()) {
                    addPart(TextPart(message.text))
                }
            }.build()
        }

        return GenerateContentRequest.Builder(contents).apply {
            if (!request.systemInstruction.isNullOrBlank() && supportsSystemPrompt) {
                systemInstruction = SystemInstruction(request.systemInstruction)
            }
            request.options.temperature?.let { temperature = it }
            request.options.topK?.let { topK = it }
            request.options.topP?.let { topP = it }
            request.options.seed?.let { seed = it }
            // Explicitly set maxOutputTokens: leaving it unset causes Nano v3 to stop around ~40 tokens.
            maxOutputTokens = request.options.maxOutputTokens ?: DEFAULT_MAX_OUTPUT_TOKENS
            request.options.candidateCount?.let { candidateCount = it }
            if (request.enableThinking) {
                enableThinking = true
            }
            request.sessionId?.takeIf { it.isNotBlank() }?.let {
                sessionId = it
                enableSessionCacheWrite = true
            }
        }.build()
    }

    private fun mapFinishReason(raw: Int?): FinishReason = when (raw) {
        Candidate.FinishReason.STOP -> FinishReason.STOP
        Candidate.FinishReason.MAX_TOKENS -> FinishReason.MAX_TOKENS
        Candidate.FinishReason.OTHER -> FinishReason.OTHER
        else -> FinishReason.UNKNOWN
    }

    private fun prependInstructionToFirstUserTurn(
        messages: List<ChatMessage>,
        instruction: String
    ): List<ChatMessage> {
        val index = messages.indexOfFirst { it.role == ChatRole.USER }
        if (index == -1) return messages
        val updated = messages.toMutableList()
        val original = updated[index]
        updated[index] = original.copy(text = "Instructions: $instruction\n\n${original.text}")
        return updated
    }

    private fun AiImage.toImagePart(): ImagePart = when (this) {
        is AiImage.BitmapImage -> ImagePart(bitmap)
        is AiImage.UriImage -> {
            // AICore runs in a separate process and cannot open app-private file:// URIs.
            val file = uri.takeIf { it.scheme == "file" }?.path?.let { java.io.File(it) }
            if (file != null && file.exists()) {
                val bitmap = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.P) {
                    val source = android.graphics.ImageDecoder.createSource(file)
                    android.graphics.ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                        decoder.allocator = android.graphics.ImageDecoder.ALLOCATOR_SOFTWARE
                        decoder.isMutableRequired = false
                    }
                } else {
                    android.graphics.BitmapFactory.decodeFile(file.absolutePath)
                }
                if (bitmap != null) ImagePart(bitmap) else ImagePart(uri)
            } else {
                ImagePart(uri)
            }
        }
        is AiImage.ByteArrayImage -> ImagePart(bytes)
    }

    override fun close() {
        cachedModel?.close()
        cachedModel = null
        cachedSystemPromptSupport = null
        cachedTokenLimit = null
    }

    companion object {
        const val MAX_IMAGES_PER_REQUEST = 10
        const val DEFAULT_MAX_OUTPUT_TOKENS = 256
        private const val DEFAULT_OUTPUT_RESERVE = 700
    }
}
