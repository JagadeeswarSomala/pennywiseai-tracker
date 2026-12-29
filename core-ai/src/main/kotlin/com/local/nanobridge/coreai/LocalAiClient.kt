package com.local.nanobridge.coreai

import com.local.nanobridge.coreai.model.AiCapabilities
import com.local.nanobridge.coreai.model.AiImage
import com.local.nanobridge.coreai.model.AiResult
import com.local.nanobridge.coreai.model.AiStatus
import com.local.nanobridge.coreai.model.GenerationRequest
import com.local.nanobridge.coreai.model.GenerationResponse
import com.local.nanobridge.coreai.model.ModelDownloadState
import com.local.nanobridge.coreai.model.OcrLayoutMode
import com.local.nanobridge.coreai.model.OcrResult
import com.local.nanobridge.coreai.model.OcrScript
import com.local.nanobridge.coreai.model.ProofreadInputType
import com.local.nanobridge.coreai.model.RewriteTone
import com.local.nanobridge.coreai.model.StreamEvent
import com.local.nanobridge.coreai.model.SummaryInputType
import com.local.nanobridge.coreai.model.SummaryLanguage
import com.local.nanobridge.coreai.model.SummaryLength
import com.local.nanobridge.coreai.model.TextLanguage
import kotlinx.coroutines.flow.Flow
import java.io.Closeable

/**
 * Reusable stateless facade over Android AICore / Gemini Nano and companion ML Kit APIs.
 *
 * Designed to be embedded directly inside Android apps OR wrapped by a local HTTP server.
 * Persistent vector search / RAG lives in a separate `:core-rag` module.
 */
interface LocalAiClient : Closeable {
    // Lifecycle & capabilities
    suspend fun getStatus(): AiStatus
    fun downloadModel(): Flow<ModelDownloadState>
    suspend fun warmup(): AiResult<Unit>
    suspend fun getCapabilities(): AiCapabilities
    suspend fun countTokens(request: GenerationRequest): AiResult<Int>

    // Custom generation & multi-turn chat
    suspend fun generate(request: GenerationRequest): AiResult<GenerationResponse>
    fun generateStream(request: GenerationRequest): Flow<StreamEvent>

    // Dynamic structured extraction (ideal for expenses, events, links, and HTTP /v1/extract)
    suspend fun extractJson(
        input: String,
        jsonSchema: String,
        extraInstructions: String? = null,
        images: List<AiImage> = emptyList()
    ): AiResult<String>

    // Turnkey task-specific LoRA APIs
    suspend fun summarize(
        text: String,
        inputType: SummaryInputType = SummaryInputType.ARTICLE,
        length: SummaryLength = SummaryLength.THREE_BULLETS,
        language: SummaryLanguage = SummaryLanguage.ENGLISH,
        autoTruncate: Boolean = true
    ): AiResult<String>

    suspend fun proofread(
        text: String,
        inputType: ProofreadInputType = ProofreadInputType.KEYBOARD,
        language: TextLanguage = TextLanguage.ENGLISH
    ): AiResult<String>

    suspend fun rewrite(
        text: String,
        tone: RewriteTone = RewriteTone.FRIENDLY,
        language: TextLanguage = TextLanguage.ENGLISH
    ): AiResult<String>

    suspend fun describeImage(image: AiImage): AiResult<String>

    // Companion on-device OCR (runs outside AICore quota)
    suspend fun recognizeText(
        image: AiImage,
        script: OcrScript = OcrScript.LATIN,
        layoutMode: OcrLayoutMode = OcrLayoutMode.COMPACT_PIPE
    ): AiResult<OcrResult>

    // Convenience helper: scan text from a receipt/screenshot, then extract structured JSON
    suspend fun ocrAndExtractJson(
        image: AiImage,
        jsonSchema: String,
        extraInstructions: String? = null
    ): AiResult<String>

    override fun close()
}
