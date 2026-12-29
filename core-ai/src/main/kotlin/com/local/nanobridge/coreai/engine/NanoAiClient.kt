package com.local.nanobridge.coreai.engine

import android.content.Context
import com.local.nanobridge.coreai.ExecutionInterceptor
import com.local.nanobridge.coreai.LocalAiClient
import com.local.nanobridge.coreai.internal.JsonExtractor
import com.local.nanobridge.coreai.internal.RetryExecutor
import com.local.nanobridge.coreai.model.AiCapabilities
import com.local.nanobridge.coreai.model.AiError
import com.local.nanobridge.coreai.model.AiErrorCode
import com.local.nanobridge.coreai.model.AiImage
import com.local.nanobridge.coreai.model.AiResult
import com.local.nanobridge.coreai.model.AiStatus
import com.local.nanobridge.coreai.model.GenerationOptions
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

/**
 * Default [LocalAiClient] implementation backed by Android AICore (Gemini Nano) and ML Kit.
 *
 * Pass an [ExecutionInterceptor] when embedding inside a local HTTP gateway app so
 * AICore requests can briefly present a foreground overlay before running inference.
 */
class NanoAiClient(
    context: Context,
    interceptor: ExecutionInterceptor = ExecutionInterceptor.NoOp,
    maxBusyRetries: Int = 5
) : LocalAiClient {

    private val appContext = context.applicationContext
    private val executor = RetryExecutor(
        interceptor = interceptor,
        maxBusyRetries = maxBusyRetries
    )
    private val promptEngine = NanoPromptEngine(executor)
    private val taskEngine = NanoTaskEngine(appContext, executor)
    private val ocrEngine = OcrEngine(appContext)

    override suspend fun getStatus(): AiStatus = promptEngine.getStatus()

    override fun downloadModel(): Flow<ModelDownloadState> = promptEngine.downloadModel()

    override suspend fun warmup(): AiResult<Unit> = promptEngine.warmup()

    override suspend fun getCapabilities(): AiCapabilities = promptEngine.getCapabilities()

    override suspend fun countTokens(request: GenerationRequest): AiResult<Int> =
        promptEngine.countTokens(request)

    override suspend fun generate(request: GenerationRequest): AiResult<GenerationResponse> =
        promptEngine.generate(request)

    override fun generateStream(request: GenerationRequest): Flow<StreamEvent> =
        promptEngine.generateStream(request)

    override suspend fun extractJson(
        input: String,
        jsonSchema: String,
        extraInstructions: String?,
        images: List<AiImage>
    ): AiResult<String> {
        val systemPrompt = buildString {
            appendLine("You are a strict data extraction engine.")
            appendLine("Return ONLY valid JSON matching the requested schema.")
            appendLine("Do not include explanations or markdown fences.")
            if (!extraInstructions.isNullOrBlank()) {
                appendLine(extraInstructions.trim())
            }
        }
        val prompt = buildString {
            appendLine("JSON Schema:")
            appendLine(jsonSchema.trim())
            appendLine()
            appendLine("Input:")
            appendLine(input.trim())
        }

        val request = GenerationRequest.single(
            prompt = prompt,
            images = images,
            systemInstruction = systemPrompt,
            options = GenerationOptions(temperature = 0.0f)
        )

        return when (val result = generate(request)) {
            is AiResult.Success -> {
                val cleaned = JsonExtractor.extractJson(result.data.text)
                if (cleaned != null) {
                    AiResult.Success(cleaned)
                } else {
                    AiResult.Failure(
                        AiError(
                            code = AiErrorCode.INVALID_OUTPUT,
                            message = "Model did not return valid JSON. Raw output:\n${result.data.text.take(600)}"
                        )
                    )
                }
            }

            is AiResult.Failure -> result
        }
    }

    override suspend fun summarize(
        text: String,
        inputType: SummaryInputType,
        length: SummaryLength,
        language: SummaryLanguage,
        autoTruncate: Boolean
    ): AiResult<String> = taskEngine.summarize(text, inputType, length, language, autoTruncate)

    override suspend fun proofread(
        text: String,
        inputType: ProofreadInputType,
        language: TextLanguage
    ): AiResult<String> = taskEngine.proofread(text, inputType, language)

    override suspend fun rewrite(
        text: String,
        tone: RewriteTone,
        language: TextLanguage
    ): AiResult<String> = taskEngine.rewrite(text, tone, language)

    override suspend fun describeImage(image: AiImage): AiResult<String> =
        taskEngine.describeImage(image)

    override suspend fun recognizeText(
        image: AiImage,
        script: OcrScript,
        layoutMode: OcrLayoutMode
    ): AiResult<OcrResult> = ocrEngine.recognizeText(image, script, layoutMode)

    override suspend fun ocrAndExtractJson(
        image: AiImage,
        jsonSchema: String,
        extraInstructions: String?
    ): AiResult<String> {
        val ocrText = when (val ocr = ocrEngine.recognizeText(image)) {
            is AiResult.Success -> ocr.data.fullText
            is AiResult.Failure -> return ocr
        }
        val input = if (ocrText.isBlank()) {
            "No OCR text detected. Extract information directly from the attached image."
        } else {
            "OCR text extracted from the attached image:\n$ocrText"
        }
        return extractJson(
            input = input,
            jsonSchema = jsonSchema,
            extraInstructions = extraInstructions,
            images = listOf(image)
        )
    }

    override fun close() {
        promptEngine.close()
        ocrEngine.close()
    }
}
